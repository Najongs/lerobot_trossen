"""그리퍼 「state 복사」 직접 확인 (D2 보조) -- 예측 그리퍼가 **지금 state** 를 따르나, **앞으로 열 값(gt)** 을 내다보나.

`gripper_open_check.py` 의 교환 재현율(swap_recall)이 ≈1 이면 「state 칸을 바꾸면 열린다」 까지는 알지만, 평소에도 출력이
state 를 그대로 따라가는지는 따로 봐야 한다. 개방 구간 [t_open − 21, t_open + 30) 의 시연 프레임(3틱 간격)을 teacher-forced 로 넣고:
  corr(pred_max, state_now)       예측 청크 그리퍼 최대 vs 지금 state 그리퍼
  corr(pred_max, gt_future_max)   예측 청크 그리퍼 최대 vs 앞으로 chunk 틱 gt 그리퍼 최대
  median(pred_max − state_now)    예측이 지금보다 더 열자고 하는 양 (0 이면 복사)
  median(gt_future_max − state_now) 시연이 실제로 더 연 양
t_open 은 `gripper_open_check --thr rel` 과 같은 정의(팔·ep gt 최대 × 0.5, 최대 ≥ 0.01).

사용: HF_HUB_OFFLINE=1 python scripts/gripper_copy_check.py --checkpoint <pretrained_model> --data-root <DR>/kiroaiseoul [--stages 2 8] [--max-ep 12]
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, torch

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("gripper_open_check", Path(__file__).with_name("gripper_open_check.py"))
goc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(goc)
ssc, _eo, tm = goc.ssc, goc._eo, goc.tm
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest-dir", default="configs/datasets")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--stages", type=int, nargs="*", default=[2, 8], help="1-based 단계")
    ap.add_argument("--max-ep", type=int, default=12)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ckpt = Path(args.checkpoint); K = ssc._trained_K(ckpt)
    cfg, policy, pre, post = goc.load_cpu(ckpt) if args.device == "cpu" else _eo.load_policy(str(ckpt), args.device)
    dev = torch.device(args.device); env_k = tm.policy_has_env_token(cfg); CH = cfg.chunk_size
    out = {}
    for s1 in args.stages:
        k = s1 - 1
        e = json.loads((Path(args.manifest_dir) / f"all11_task{s1:02d}_ho_hot.json").read_text())[0]
        if args.data_root:
            e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
        arrs = ssc.episode_arrays(e["root"])
        eps = list(e.get("episodes") or arrs)
        if k in goc.TI0_ONLY:
            ti = goc.episode_task_index(e["root"]); eps = [ep for ep in eps if ti.get(int(ep)) == [0]]
        ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
        spans = _eo.episode_spans(ds, e.get("episodes"))
        P, S0, G = [], [], []
        for ep in [int(x) for x in eps if int(x) in spans][: args.max_ep]:
            S, A = arrs[ep]
            for g in goc.GRIP.values():
                gm = A[:, g].max()
                if gm < goc.MIN_OPEN:
                    continue
                t_open = int(np.flatnonzero(A[:, g] >= goc.REL * gm)[0])
                for t in range(max(0, t_open - goc.WIN), min(len(S), t_open + CH), args.stride):
                    p = ssc.predict_first(policy, pre, post, ds[spans[ep][0] + t], K, k, dev, env_k)
                    P.append(float(p[:, g].max())); S0.append(float(S[t, g])); G.append(float(A[t:t + CH, g].max()))
        P, S0, G = map(np.array, (P, S0, G))
        r = dict(n=len(P), corr_state=float(np.corrcoef(P, S0)[0, 1]), corr_future=float(np.corrcoef(P, G)[0, 1]),
                 pred_minus_state=float(np.median(P - S0)), gt_minus_state=float(np.median(G - S0)))
        out[f"t{s1:02d}"] = r
        print(f"t{s1:02d} n={r['n']}  corr(pred, state_now) {r['corr_state']:.2f}  corr(pred, gt_future) {r['corr_future']:.2f}  "
              f"median(pred−state) {r['pred_minus_state']:+.4f}  median(gt_future−state) {r['gt_minus_state']:+.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps(dict(checkpoint=str(ckpt), stages=out), indent=1)); print(f"→ {args.out}")


if __name__ == "__main__":
    main()
