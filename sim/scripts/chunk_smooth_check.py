"""예측 청크 잔떨림 · 저역 통과 오프라인 분석 (1호기 → 2호기 10-08 지시 「그리퍼 런 60K 뒤」 2번).

§94.32: 단계별 전문가(청크 100)의 예측 청크는 관절 방향 바뀜이 시연의 2~5배다(t04 336 vs 60 /100틱). 실기 떨림 4.6배와
배수가 같아 떨림의 출처가 **예측 청크 자체**일 수 있다. 러너에서 청크를 실행 전에 다듬는 안을 정하려고, 청크 P 에
**중심 이동 평균** 창 w 를 걸었을 때 무엇을 잃고 얻는지 잰다.

  프레임   홀드아웃 `all11_task{NN}_ho_hot.json` 앞 N_EP(12) ep × 동작 구간 25·50·75% 지점
           (`train_multi.motion_bounds` 의 t_on·t_last 사이). 프레임마다 item 의 episode_index·frame_index 를 assert.
  청크 P   teacher-forced 첫 청크(전처리기 `pre()` 통과). 원핫 모델은 그 단계 원핫, 단일 단계 전문가는 원핫 없음.
           전문가 state 차원이 14 면 앞 14칸(팔 7+7)만 넣는다(task08 전문가), 16 이면 베이스 칸 0(`apply_base_state zero`).
  다듬기   팔 12관절만, 창 w 중심 이동 평균 — 가장자리는 창을 줄인다, **P[0] 은 그대로**. 그리퍼(6·13)·베이스는 손대지 않는다.
  지표     dirchg   방향 바뀜 / 100틱, 12관절 합 (틱 간 Δ 의 부호가 바뀐 수, |Δ| < 1e-4 는 0 으로 보고 건너뜀)
           maxdiff  max |P_w − P| (팔 12, rad) — 다듬기가 바꾼 최대 양
           l1_demo  시연 미래 action(같은 길이) 대비 팔 12 L1 평균 (rad) — 다듬기가 정확도를 잃는가
           enddiff  |P_w[-1] − P[-1]| 팔 12 L2 (rad) — 청크 끝 자세가 바뀌는가 (목표 < 0.02)
           시연 자신의 dirchg 를 같은 길이 창에서 같이 낸다(기준선).

사용: HF_HUB_OFFLINE=1 python scripts/chunk_smooth_check.py --checkpoint <pretrained_model> --stage 4 --data-root <DR>/kiroaiseoul [--out x.json]
  lerobot 0.4.1 에서 허브 전문가는 config.json 의 `use_peft` 한 칸을 뺀 사본으로 읽는다.
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, torch

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("stage_start_check", Path(__file__).with_name("stage_start_check.py"))
ssc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ssc)
_eo, tm = ssc._eo, ssc.tm
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ARM = ssc.ARM
WINDOWS = (1, 3, 5, 9)
POINTS = (0.25, 0.50, 0.75)
N_EP = 12
EPS_D = 1e-4


def smooth(P, w, fix_end=False):
    """팔 12관절만 중심 이동 평균. 가장자리는 창을 줄이고 P[0] 은 그대로(``fix_end`` 면 P[-1] 도)."""
    if w <= 1:
        return P.copy()
    Q = P.copy(); h = w // 2; T = len(P)
    for t in range(1, T - 1 if fix_end else T):
        lo, hi = max(0, t - h), min(T, t + h + 1)
        Q[t, ARM] = P[lo:hi, ARM].mean(0)
    return Q


def dirchg(X):
    """방향 바뀜 / 100틱 (팔 12 합)."""
    d = np.diff(X[:, ARM], axis=0)
    d = np.where(np.abs(d) < EPS_D, 0.0, d)
    n = 0
    for j in range(d.shape[1]):
        s = np.sign(d[:, j]); s = s[s != 0]
        n += int((s[1:] != s[:-1]).sum())
    return n * 100.0 / max(len(X) - 1, 1)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stage", type=int, required=True, help="1-based 단계")
    ap.add_argument("--manifest-dir", default="configs/datasets")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fix-ends", action="store_true", help="P[0] 과 함께 P[-1] 도 고정 (러너 구현안, 1호기 10-08)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint); K = ssc._trained_K(ckpt)
    cfg, policy, pre, post = _eo.load_policy(str(ckpt), args.device); dev = torch.device(args.device)
    env_k = tm.policy_has_env_token(cfg)
    sdim = int(cfg.input_features["observation.state"].shape[0]); CH = cfg.chunk_size
    k = args.stage - 1
    e = json.loads((Path(args.manifest_dir) / f"all11_task{args.stage:02d}_ho_hot.json").read_text())[0]
    if args.data_root:
        e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
    arrs = ssc.episode_arrays(e["root"])
    ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
    spans = _eo.episode_spans(ds, e.get("episodes"))
    print(f"체크포인트 {ckpt}  K={K}  state {sdim}D  chunk {CH}  단계 t{args.stage:02d}  ep {min(N_EP, len(spans))}  양 끝 고정 {args.fix_ends}")

    def chunk(item):
        st = item["observation.state"]
        if K is not None or env_k is not None or sdim >= 16:
            st = tm.apply_base_state(st.clone(), "zero")
            if K is not None:
                st = tm.apply_task_onehot(st, (k, K))
        else:
            st = st[:sdim].clone()   # 14D 전문가: 팔 7+7
        assert st.shape[0] == sdim, f"state {st.shape[0]} ≠ 모델 {sdim}"
        b = {c: item[c].unsqueeze(0).to(dev) for c in item if c.startswith("observation.images")}
        b["observation.state"] = st.unsqueeze(0).to(dev)
        tm.apply_env_stage_token(b, k, env_k)
        return post(_eo.chunk_with_noise(policy, pre(b), None))[0].float().cpu().numpy()

    rows = {w: [] for w in WINDOWS}; demo_dc = []
    for ep in list(spans)[:N_EP]:
        lo, hi = spans[ep]; S, A = arrs[ep]
        t_on, t_last = tm.motion_bounds(S, A)
        if t_last <= t_on:
            continue
        for q in POINTS:
            t = int(t_on + q * (t_last - t_on))
            item = ds[lo + t]
            assert int(item["episode_index"]) == int(ep) and int(item["frame_index"]) == t, \
                f"전역 인덱스 함정: ep {ep} t {t} → item ep {int(item['episode_index'])} frame {int(item['frame_index'])}"
            P = chunk(item)
            L = min(CH, len(A) - t)
            G = A[t:t + L]
            demo_dc.append(dirchg(G))
            for w in WINDOWS:
                Q = smooth(P, w, args.fix_ends)
                rows[w].append(dict(ep=int(ep), t=t, q=q, dirchg=dirchg(Q),
                                    maxdiff=float(np.abs(Q[:, ARM] - P[:, ARM]).max()),
                                    l1_demo=float(np.abs(Q[:L, ARM] - G[:, ARM]).mean()),
                                    enddiff=float(np.linalg.norm(Q[-1, ARM] - P[-1, ARM]))))
    summ = {}
    print(f"시연 dirchg 중앙 {np.median(demo_dc):.0f} /100틱 (n={len(demo_dc)})")
    print("w | dirchg 중앙 | maxdiff 중앙 / p90 | l1_demo 중앙 | enddiff 중앙 / p90")
    for w in WINDOWS:
        r = rows[w]; g = lambda key: np.array([x[key] for x in r])
        summ[w] = dict(n=len(r), dirchg=float(np.median(g("dirchg"))), maxdiff=float(np.median(g("maxdiff"))),
                       maxdiff_p90=float(np.percentile(g("maxdiff"), 90)), l1_demo=float(np.median(g("l1_demo"))),
                       enddiff=float(np.median(g("enddiff"))), enddiff_p90=float(np.percentile(g("enddiff"), 90)))
        s = summ[w]
        print(f"{w} | {s['dirchg']:.0f} | {s['maxdiff']:.4f} / {s['maxdiff_p90']:.4f} | {s['l1_demo']:.4f} | {s['enddiff']:.4f} / {s['enddiff_p90']:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(checkpoint=str(ckpt), stage=args.stage, chunk=int(CH), state_dim=sdim, fix_ends=args.fix_ends,
                                                  demo_dirchg_median=float(np.median(demo_dc)), windows=summ,
                                                  rows={str(w): v for w, v in rows.items()}), indent=1))
        print(f"→ {args.out}")


if __name__ == "__main__":
    main()
