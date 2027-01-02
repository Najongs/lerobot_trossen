"""출발 지도 -- 홀드아웃 에피소드의 **첫 프레임**에서 모델이 시연의 출발 동작을 내는가 (P2 오프라인 채점 v0).

실기(lerobot_trossen exp/09_eval_najy_20261006)에서 모델은 시작 관측이 조금 어긋나면 출발하지 않았다. 여기서는 시연 분포 안의 시작 관측
(홀드아웃 첫 프레임)마다 첫 청크가 시연이 결국 가는 방향으로 움직이는지를 잰다. 시연은 시작 뒤 1.8~2.7초 정지하므로(§91) 정답은
「첫 프레임의 정답 청크」가 아니라 **출발 시점 이후의 변위**다: gt_disp = state[t_on+chunk] − state[0]. 예측은 chunk[-1] − state[0].

  arm: cos(pred, gt) 와 |pred|/|gt| -- 조작 단계 · base: 출발 구간 평균 명령의 부호 일치와 크기 비 -- 이동 단계
  「정지 예측」 = |pred_arm| < 0.05 rad 이고 |pred_base| < 0.05

언어 조건 모델(SmolVLA 등, `eval_offline.policy_has_lang`)은 원핫 대신 **지시문**을 받는다 -- state 는 16D 그대로 두고
배치에 학습에 쓴 지시문(체크포인트 옆 `multi_manifest.json` 의 `task`)을 넣는다. flow matching 초기 noise 는
(단계, ep) 로 시드를 고정한다(`--seed`). 「정지 예측」 문턱은 그대로지만 chunk 가 다르면(`a[-1]` 시점) 비교 때 감안해야 한다.

--reset-poses <json> (reset_designate.py 출력) 를 주면 지정 리셋 자세에서 가장 가까운 홀드아웃 시작 5개의 출발 성적을 같이 낸다.
사용: CUDA_VISIBLE_DEVICES=<uuid> HF_HUB_OFFLINE=1 uv run --no-sync python scripts/stage_start_check.py --checkpoint <pretrained_model> [--reset-poses configs/reset_poses_candidate.json]
"""
import argparse, glob, importlib.util, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("eval_offline", Path(__file__).with_name("eval_offline.py"))
_eo = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_eo); tm = _eo.tm
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
BASE = [14, 15]
MOVE_THR = BASE_THR = tm.MOVE_THR   # 학습과 같은 문턱 하나 (train_multi.MOVE_THR = 0.05)
MOVE_STAGES = {0, 2, 5, 9}  # t01 t03 t06 t10 (0-based)


def _trained_K(ckpt: Path):
    for d in (ckpt, *ckpt.resolve().parents[:4]):
        p = d / "multi_manifest.json"
        if p.exists():
            hot = json.loads(p.read_text())[0].get("task_onehot")
            return int(hot[1]) if hot else None
    return None


def episode_arrays(root):
    fs = sorted(glob.glob(str(Path(root) / "data" / "*" / "*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"]) for f in fs])
    d = d.sort_values(["episode_index", "frame_index"])
    out = {}
    for e, g in d.groupby("episode_index"):
        out[int(e)] = (np.stack(g["observation.state"].values).astype(np.float32), np.stack(g["action"].values).astype(np.float32))
    return out


def onset(S, A):
    """(팔 출발, 베이스 출발). 라벨 정의는 **학습과 같은 함수** ``train_multi.motion_onsets`` 하나다.

    ``motion_bounds`` 의 ``t_on`` 은 이 둘의 min 인데, 여기서는 팔 기준 gt 와 베이스 기준 gt 를
    따로 잡으므로 둘을 그대로 받는다. 홀드아웃 356 ep 에서 기존 구현과 **완전히 동일**함을
    확인했다 (min 하나로 합치면 350/356 ep 에서 라벨이 바뀐다 -- 그래서 합치지 않는다).
    """
    return tm.motion_onsets(S, A, MOVE_THR)


@torch.no_grad()
def predict_first(policy, pre, post, item, K, k, device, env_k=None, lang_key=None, tasks=None, noise=None):
    # 학습과 같은 함수로 베이스 칸을 0 으로 둔다 -- 14D 로 녹화된 데이터셋(새 task06)은
    # 여기서 16D 로 0 패딩된다. 16D 입력에서는 기존 동작(clone 후 BASE=0)과 완전히 같다.
    st = tm.apply_base_state(item["observation.state"], "zero")
    if K is not None:
        st = tm.apply_task_onehot(st, (k, K))
    b = {c: item[c].unsqueeze(0).to(device) for c in item if c.startswith("observation.images")}
    b["observation.state"] = st.unsqueeze(0).to(device)
    # 2라운드 ENV 단계 토큰 (§94.7). ``env_k`` 가 None 이면 아무것도 하지 않는다 --
    # ENV 없는 체크포인트(M1·TPH)에서는 이 줄 전후가 완전히 같다.
    tm.apply_env_stage_token(b, k, env_k)
    if lang_key is not None:
        # 언어 조건 모델: 단계는 **학습에 쓴 지시문**으로 준다 (데이터셋 item 의 task 가 아니다)
        b[lang_key] = [tasks[k]]
    return post(_eo.chunk_with_noise(policy, pre(b), noise))[0].float().cpu().numpy()  # (chunk, 16)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest-dir", default="configs/datasets")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--reset-poses", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0, help="언어(flow matching) 모델의 초기 noise 시드 -- (단계, ep) 로 고정한다")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ckpt = Path(args.checkpoint); K = _trained_K(ckpt)
    cfg, policy, pre, post = _eo.load_policy(str(ckpt), args.device); dev = torch.device(args.device)
    # 언어 조건 모델이면 원핫 대신 지시문으로 단계를 준다
    lang_key = _eo.policy_has_lang(cfg, pre); tasks = None
    if lang_key is not None and K is not None:
        raise SystemExit(f"언어 조건 모델인데 학습 매니페스트에 task_onehot(K={K}) 이 있다 -- 이 도구는 둘을 같이 쓰지 않는다")
    # ENV 단계 토큰 여부는 **정책 설정**으로 판정한다 (홀드아웃 매니페스트엔 플래그가 없다).
    env_k = tm.policy_has_env_token(cfg)
    if env_k is not None and K is not None and env_k != K:
        raise SystemExit(f"체크포인트 ENV 토큰 {env_k}D ≠ 학습 원핫 K={K} -- 다른 런의 매니페스트 사본이다")
    if env_k:
        print(f"env_stage_token 학습 모델: {tm.ENV_STATE_KEY} {env_k}D 를 같이 넣는다")
    CH = cfg.chunk_size
    reset = json.loads(Path(args.reset_poses).read_text()) if args.reset_poses else {}

    entries = {}
    for p in sorted(Path(args.manifest_dir).glob("all11_task*_ho_hot.json")):
        e = json.loads(p.read_text())[0]
        if args.data_root: e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
        entries[int(e["task_onehot"][0])] = e
    if lang_key is not None:
        # 지시문 정본·별칭 없음·매니페스트 순서 = 단계 순서를 여기서 검증한다
        tasks = _eo.lang_tasks(ckpt, {k: e["repo_id"] for k, e in entries.items()})
    print(f"체크포인트 {ckpt}  K={K}  chunk {CH}"
          + (f"  lang=instruction (키 {lang_key!r})  noise seed {args.seed}" if lang_key else ""))
    if tasks is not None:
        for i, t in enumerate(tasks):
            print(f"  지시문 {i + 1:2d} {t!r}" + ("   ⚠️ 홀드아웃 task 와 다름: " + repr(entries[i].get("task"))
                                                 if i in entries and entries[i].get("task") != t else ""))
    print("단계 | 홀드아웃 ep | 정지 예측 | arm cos 중앙 (≥0.5 비율) | |pred|/|gt| 중앙 | base 부호 일치 θ / x | 지정 리셋 자세 → 가장 가까운 홀드아웃 시작 5개: 거리 중앙, 그 5개의 출발(arm cos≥0.5 또는 base 부호 일치) 비율")
    results = {}
    for k in sorted(entries):
        e = entries[k]; arrs = episode_arrays(e["root"])
        ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
        spans = _eo.episode_spans(ds, e.get("episodes"))
        rows = []
        for ep, (lo, hi) in spans.items():
            S, A = arrs[ep]; t_arm, t_base = onset(S, A)
            # flow matching 초기 noise 를 (단계, ep) 로 고정 -- 체크포인트끼리 같은 noise 로 비교된다
            nz = _eo.fixed_noise(cfg, 1, args.seed + 1000 * (k + 1) + int(ep), dev) if lang_key else None
            item = ds[lo]
            pred = predict_first(policy, pre, post, item, K, k, dev, env_k, lang_key=lang_key, tasks=tasks, noise=nz)
            s0 = S[0]
            pred_arm = pred[-1, ARM] - s0[ARM]
            t_end = min(t_arm + CH, len(S) - 1); gt_arm = S[t_end, ARM] - s0[ARM]
            cos = float(pred_arm @ gt_arm / (np.linalg.norm(pred_arm) * np.linalg.norm(gt_arm) + 1e-9))
            ratio = float(np.linalg.norm(pred_arm) / (np.linalg.norm(gt_arm) + 1e-9))
            pb = pred[:, BASE].mean(0)
            gb = A[t_base:min(t_base + CH, len(A)), BASE].mean(0) if t_base < len(A) else np.zeros(2)
            sign_th = bool(np.sign(pb[1]) == np.sign(gb[1]) and abs(gb[1]) > 0.02 and abs(pb[1]) > 0.02)
            sign_x = bool(np.sign(pb[0]) == np.sign(gb[0]) and abs(gb[0]) > 0.02 and abs(pb[0]) > 0.02)
            idle = bool(np.linalg.norm(pred_arm) < MOVE_THR and np.abs(pb).max() < BASE_THR)
            rows.append(dict(ep=int(ep), start=s0[ARM].tolist(), cos=cos, ratio=ratio, sign_th=sign_th, sign_x=sign_x, idle=idle,
                             gt_base=gb.tolist(), pred_base=pb.tolist(), t_arm=t_arm, t_base=t_base))
        cosv = np.array([r["cos"] for r in rows]); rat = np.array([r["ratio"] for r in rows])
        is_move = k in MOVE_STAGES
        base_str = f"{np.mean([r['sign_th'] for r in rows])*100:3.0f}% / {np.mean([r['sign_x'] for r in rows])*100:3.0f}%" if is_move else "   -   "
        rs = ""
        key = f"t{k+1:02d}"
        if key in reset:
            tgt = np.array(reset[key]["pose_rad_arm12"])
            dists = np.array([np.linalg.norm(np.array(r["start"]) - tgt) for r in rows])
            near = np.argsort(dists)[:5]
            ok = [(rows[i]["sign_th"] if is_move else rows[i]["cos"] >= 0.5) for i in near]
            rs = f"{np.median(dists[near]):.3f}, {np.mean(ok)*100:.0f}%"
        print(f"{key} {'이동' if is_move else '조작'} | {len(rows):3d} | {np.mean([r['idle'] for r in rows])*100:3.0f}% | {np.median(cosv):+.2f} ({np.mean(cosv>=0.5)*100:3.0f}%) | {np.median(rat):.2f} | {base_str} | {rs}")
        results[key] = rows
    if args.out:
        doc = {"checkpoint": str(ckpt)}
        if lang_key is not None:   # ACT 출력은 바이트까지 그대로 둔다 -- 새 키는 언어 모델에서만
            doc |= {"lang_key": lang_key, "tasks": tasks, "chunk": int(CH), "seed": args.seed}
        doc["stages"] = results
        Path(args.out).write_text(json.dumps(doc, indent=1))
        print(f"→ {args.out}")


if __name__ == "__main__":
    main()
