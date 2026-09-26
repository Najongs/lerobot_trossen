#!/usr/bin/env python
"""정책이 베이스 속도를 낼 때 ``observation.state`` 의 베이스 칸을 실제로 보는가.

베이스 각속도는 적분돼 각도가 되므로, "지금 얼마나 빨리 돌고 있나" 를 알면
그 속도를 이어가는 것만으로 회전량이 맞는다 -- 에코 정책이 7.7% 인 이유다.
그 정보는 ``observation.state[15]`` 에 이미 들어 있다. 정책이 안 쓰고 있다면
관측을 바꾸는 실험(2호기)이 효과가 있을 리 없고, 쓰고 있다면 다른 곳이 문제다.

두 가지를 잰다:

1. **상관** -- 정책 출력과 state 의 베이스 칸이 프레임마다 같이 움직이는가
2. **개입** -- state 의 베이스 칸만 0 으로 덮으면 출력이 바뀌는가 (안 바뀌면 안 본다)

개입이 상관보다 강한 증거다. 상관은 영상과 state 가 둘 다 같은 것을 담고 있어
생길 수 있지만, 개입은 인과를 직접 끊는다.
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, torch

warnings.filterwarnings("ignore")
_s = importlib.util.spec_from_file_location("er", Path(__file__).with_name("eval_rollout.py"))
_er = importlib.util.module_from_spec(_s); _s.loader.exec_module(_er)
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

FPS, BASE_X, BASE_TH = 30.0, 14, 15


@torch.no_grad()
def probe(entry, cfg, policy, pre, post, device, n_eps, exec_steps):
    meta = LeRobotDatasetMetadata(entry["repo_id"], entry.get("root"))
    ds = LeRobotDataset(entry["repo_id"], root=entry.get("root"),
                        delta_timestamps=resolve_delta_timestamps(cfg, meta))
    spans = _er._eo.episode_spans(ds, entry.get("episodes"))
    keys = sorted(spans)
    chosen = [keys[i] for i in np.unique(np.linspace(0, len(keys)-1, min(n_eps, len(keys))).astype(int))]

    out = {k: [] for k in ("state_th", "pred_th", "true_th", "pred_th_zeroed", "pred_th_flipped")}
    for ep in chosen:
        lo, hi = spans[ep]
        t = lo
        while t < hi:
            item = ds[t]
            batch = {k: (v.unsqueeze(0).to(device) if isinstance(v, torch.Tensor) else [v])
                     for k, v in item.items() if isinstance(v, (torch.Tensor, str))}
            batch.pop("action", None)
            st = batch["observation.state"].clone()

            def run(b):
                return post(policy.predict_action_chunk(pre(b)))[0].float().cpu().numpy()

            base = run({**batch, "observation.state": st})
            zero = st.clone(); zero[..., BASE_X:] = 0.0                    # 베이스 칸만 0
            flip = st.clone(); flip[..., BASE_TH] = -st[..., BASE_TH]      # 부호만 뒤집기
            pz, pf = run({**batch, "observation.state": zero}), run({**batch, "observation.state": flip})

            take = min(exec_steps, base.shape[0], hi - t)
            out["state_th"].append(np.repeat(st[0, BASE_TH].item(), take))
            out["pred_th"].append(base[:take, BASE_TH])
            out["pred_th_zeroed"].append(pz[:take, BASE_TH])
            out["pred_th_flipped"].append(pf[:take, BASE_TH])
            out["true_th"].append(item["action"][:take, BASE_TH].numpy())
            t += take
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--exec", type=int, default=30, dest="exec_steps")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    cfg, policy, pre, post = _er.load(a.checkpoint, a.device) if hasattr(_er, "load") \
        else _er.load_policy(a.checkpoint, a.device)
    entry = json.loads(Path(a.manifest).read_text())[0]
    d = probe(entry, cfg, policy, pre, post, a.device, a.episodes, a.exec_steps)

    s, p, tr = d["state_th"], d["pred_th"], d["true_th"]
    print(f"프레임 {len(p):,}개  (chunk={cfg.chunk_size}, exec={a.exec_steps})\n")
    print("1) 상관 -- 정책의 베이스 출력이 무엇과 같이 움직이나")
    print(f"   출력 vs state[15](측정 각속도)   {np.corrcoef(p, s)[0,1]:+.3f}")
    print(f"   출력 vs 정답 action[15]          {np.corrcoef(p, tr)[0,1]:+.3f}")
    print(f"   state[15] vs 정답 action[15]     {np.corrcoef(s, tr)[0,1]:+.3f}  <- 상한")
    print("\n2) 개입 -- state 의 베이스 칸을 건드리면 출력이 바뀌나")
    for lab, q in (("0 으로 덮기", d["pred_th_zeroed"]), ("부호 뒤집기", d["pred_th_flipped"])):
        rel = np.abs(q - p).mean() / (np.abs(p).mean() + 1e-12)
        print(f"   {lab:<12} 출력 변화 {np.abs(q-p).mean():.5f} rad/s "
              f"= 원 출력의 {rel*100:5.1f}%   상관 {np.corrcoef(q,p)[0,1]:+.3f}")
    print(f"\n   참고: 출력 평균 |각속도| {np.abs(p).mean():.5f}, "
          f"state 평균 |각속도| {np.abs(s).mean():.5f}")


if __name__ == "__main__":
    main()
