"""task02 「망설임」 오프라인 진단 -- 시작 3 s 에서 청크 간 방향 반전·관절 왕복·그리퍼 명령을 시연과 비교 (multi_server_setup 10-07 저녁 지시 D).

실기(lerobot_trossen 10/07 ⑤): M1 이 task02 시작 장면에서 다가갔다 물러났다를 반복(관절당 방향 반전 1.6/s, L3·R3 ≈2 Hz),
그리퍼 명령 최대 0.011~0.019(시연 0.041). 여기서는 홀드아웃 task02 각 ep 의 **시연 프레임**(개루프)을 틱 0·30·60 에서 넣어
청크 3개를 받고, 시연 자신의 action 과 같은 방식으로 잰다. 실기 왕복이 여기서도 보이면 모델(청크 간 불일치) 쪽, 안 보이면 실기 관측 쪽 근거.

  chunk_rev  : 연속 청크(t, t+30)의 관절별 변위(chunk[-1] − state_t) 부호가 바뀐 비율 -- |변위| 둘 다 ≥ DEAD 인 관절만 센다.
               시연은 같은 정의로 A[t+29] − S[t].
  rev_per_s  : 실행되는 앞 EXEC 틱을 이어 붙인 명령열(3×30 = 90 틱)의 관절별 속도 부호 반전 수 / 초 (21 Hz, |Δ| < DEAD_V 무시).
               시연은 A[0:90]. L3·R3 은 따로 적는다(실기 2 Hz 관절).
  grip_max   : 실행 명령열의 그리퍼(action[6]·[13]) 최대값. 시연은 같은 90 틱 + ep 전체 최대값.

사용: HF_HUB_OFFLINE=1 python scripts/task02_hesitation_check.py --checkpoint <pretrained_model> --data-root <DR> [--device cpu] [--out x.json]
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, torch

warnings.filterwarnings("ignore")
_here = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("stage_start_check", _here / "stage_start_check.py")
ssc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ssc)
_eo, tm = ssc._eo, ssc.tm
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

STAGE = 1                       # task02 (0-based)
TICKS = (0, 30, 60)             # 3 s ≈ 63 틱 @21 Hz → 청크 3개
EXEC = 30
HZ = 21.0
ARM = ssc.ARM                   # 12 관절 (그리퍼 6·13 제외)
GRIP = [6, 13]
J3 = {"L3": 3, "R3": 10}        # 실기 2 Hz 관절 (0-based: 왼팔 joint_3 = 3, 오른팔 = 7+3)
DEAD = 0.01                     # rad -- 청크 변위가 이보다 작으면 부호 비교에서 뺀다
DEAD_V = 0.002                  # rad/틱 -- 속도 부호 반전 데드밴드


def chunk_rev(disps):
    """disps: [(12,), ...] 연속 청크 변위. 바뀐 관절 수 / 비교한 관절 수."""
    n = c = 0
    for a, b in zip(disps[:-1], disps[1:]):
        m = (np.abs(a) >= DEAD) & (np.abs(b) >= DEAD)
        n += int(m.sum()); c += int((np.sign(a[m]) != np.sign(b[m])).sum())
    return c, n


def rev_per_s(seq):
    """seq: (T, D) 명령열 → 관절별 속도 부호 반전 / s."""
    v = np.diff(seq, axis=0)
    s = np.sign(np.where(np.abs(v) < DEAD_V, 0.0, v))
    out = []
    for j in range(seq.shape[1]):
        nz = s[:, j][s[:, j] != 0]
        out.append(float((nz[1:] != nz[:-1]).sum()) / (len(seq) / HZ))
    return np.array(out)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest-dir", default="configs/datasets")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint); K = ssc._trained_K(ckpt)
    if args.device == "cpu":
        # 저장된 device_processor 가 cuda 라 GPU 없는 판에선 덮어쓴다 (eval_offline.load_policy 는 그대로 둔다)
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        cfg = PreTrainedConfig.from_pretrained(str(ckpt)); cfg.device = "cpu"
        tm.checkpoint_action_space(ckpt, cfg)  # rel_eef·state_free 체크포인트는 여기서 멈춘다
        policy = get_policy_class(cfg.type).from_pretrained(str(ckpt), config=cfg).to("cpu").eval()
        ov = {"device_processor": {"device": "cpu"}}
        pre, post = make_pre_post_processors(cfg, pretrained_path=str(ckpt), preprocessor_overrides=ov, postprocessor_overrides=ov)
    else:
        cfg, policy, pre, post = _eo.load_policy(str(ckpt), args.device)
    dev = torch.device(args.device)
    lang_key = _eo.policy_has_lang(cfg, pre)
    if lang_key is not None:
        raise SystemExit("언어 조건 모델은 이 도구 범위 밖이다 (ACT 원핫 전용)")
    env_k = tm.policy_has_env_token(cfg)
    CH = cfg.chunk_size
    assert CH >= EXEC, f"chunk {CH} < exec {EXEC}"

    e = json.loads((Path(args.manifest_dir) / f"all11_task{STAGE + 1:02d}_ho_hot.json").read_text())[0]
    if args.data_root:
        e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
    arrs = ssc.episode_arrays(e["root"])
    ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
    spans = _eo.episode_spans(ds, e.get("episodes"))
    print(f"체크포인트 {ckpt}  K={K}  env={env_k}  chunk {CH}  task02 홀드아웃 {len(spans)} ep  틱 {TICKS}")

    rows = []
    for ep, (lo, hi) in spans.items():
        S, A = arrs[ep]
        T = TICKS[-1] + EXEC
        if len(S) < T:
            continue
        preds = [ssc.predict_first(policy, pre, post, ds[lo + t], K, STAGE, dev, env_k) for t in TICKS]
        p_disp = [p[-1, ARM] - S[t, ARM] for p, t in zip(preds, TICKS)]
        g_disp = [A[min(t + CH - 1, len(A) - 1), ARM] - S[t, ARM] for t in TICKS]
        p_seq = np.concatenate([p[:EXEC] for p in preds]); g_seq = A[:T]
        pr, gr = rev_per_s(p_seq[:, ARM]), rev_per_s(g_seq[:, ARM])
        rows.append(dict(
            ep=int(ep),
            pred_chunk_rev=chunk_rev(p_disp), demo_chunk_rev=chunk_rev(g_disp),
            pred_rev_per_s=float(pr.mean()), demo_rev_per_s=float(gr.mean()),
            pred_rev_L3R3=[float(pr[ARM.index(j)]) for j in J3.values()],
            demo_rev_L3R3=[float(gr[ARM.index(j)]) for j in J3.values()],
            pred_grip_max=float(p_seq[:, GRIP].max()), demo_grip_max_3s=float(g_seq[:, GRIP].max()),
            demo_grip_max_ep=float(A[:, GRIP].max()),
        ))

    def ratio(key):
        c = sum(r[key][0] for r in rows); n = sum(r[key][1] for r in rows)
        return c / max(n, 1), n

    pcr, pn = ratio("pred_chunk_rev"); gcr, gn = ratio("demo_chunk_rev")
    med = lambda k: float(np.median([r[k] for r in rows]))
    medj = lambda k, i: float(np.median([r[k][i] for r in rows]))
    summ = dict(
        n_ep=len(rows),
        chunk_rev=dict(pred=pcr, pred_n=pn, demo=gcr, demo_n=gn),
        rev_per_s_median=dict(pred=med("pred_rev_per_s"), demo=med("demo_rev_per_s")),
        rev_L3_median=dict(pred=medj("pred_rev_L3R3", 0), demo=medj("demo_rev_L3R3", 0)),
        rev_R3_median=dict(pred=medj("pred_rev_L3R3", 1), demo=medj("demo_rev_L3R3", 1)),
        grip_max_median=dict(pred=med("pred_grip_max"), demo_3s=med("demo_grip_max_3s"), demo_ep=med("demo_grip_max_ep")),
        grip_open_ep_frac=dict(pred=float(np.mean([r["pred_grip_max"] >= 0.03 for r in rows])),
                               demo_3s=float(np.mean([r["demo_grip_max_3s"] >= 0.03 for r in rows]))),
    )
    print(f"ep {len(rows)}")
    print(f"청크 간 반전율        예측 {pcr:.2f} (n={pn})   시연 {gcr:.2f} (n={gn})")
    print(f"관절 반전/s 중앙      예측 {summ['rev_per_s_median']['pred']:.2f}   시연 {summ['rev_per_s_median']['demo']:.2f}   (실기 1.6)")
    print(f"L3 / R3 반전/s 중앙   예측 {summ['rev_L3_median']['pred']:.2f} / {summ['rev_R3_median']['pred']:.2f}   "
          f"시연 {summ['rev_L3_median']['demo']:.2f} / {summ['rev_R3_median']['demo']:.2f}")
    print(f"그리퍼 최대 중앙      예측 {summ['grip_max_median']['pred']:.3f}   시연 3s {summ['grip_max_median']['demo_3s']:.3f}   "
          f"시연 ep 전체 {summ['grip_max_median']['demo_ep']:.3f}   (실기 0.011~0.019)")
    print(f"그리퍼 ≥0.03 ep 비율   예측 {summ['grip_open_ep_frac']['pred']:.2f}   시연 3s {summ['grip_open_ep_frac']['demo_3s']:.2f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(checkpoint=str(ckpt), ticks=TICKS, exec=EXEC, summary=summ, episodes=rows), indent=1))
        print(f"→ {args.out}")


if __name__ == "__main__":
    main()
