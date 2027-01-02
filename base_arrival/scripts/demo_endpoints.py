#!/usr/bin/env python
"""시연 에피소드마다 베이스 끝점(순회전·전진)을 명령 적분으로 — odom 도착 판정의 「언저리」(평균 ± 폭)를 정한다.

시연 녹화는 표기 fps(30)가 아니라 실제 ≈21 Hz 로 돌았다(lerobot_trossen exp/09_eval_najy_20261006/RESULT.md) → --hz 21.
명령 적분이라 실측과 다르다: 같은 명령을 재생하면 실측/명령 = 회전 0.96 · 전진 0.99 (PC1 재생 1142: +79.5/+82.6° · 1.626/1.645 m,
lerobot_trossen exp/18_eval_najy_20261020/RESULT.md) → --ratio-theta·--ratio-x 로 실측 환산(*_meas)을 같이 낸다. 도착 판정은 *_meas 를 쓴다.

  ./run.sh scripts/demo_endpoints.py kiroaiseoul/task01_move_to_tube_rack
"""

import argparse
import json

import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--hz", type=float, default=21.0)
    ap.add_argument("--ratio-theta", type=float, default=0.96)
    ap.add_argument("--ratio-x", type=float, default=0.99)
    ap.add_argument("--json", default="", help="결과를 쓸 파일")
    args = ap.parse_args()
    root = snapshot_download(args.repo, repo_type="dataset", allow_patterns=["data/*", "meta/*"])
    df = pd.concat([pd.read_parquet(p) for p in sorted(__import__("pathlib").Path(root, "data").rglob("*.parquet"))])
    names = json.load(open(f"{root}/meta/info.json"))["features"]["action"]["names"]
    ix, it = names.index("x.vel"), names.index("theta.vel")
    rows = []
    for ep, g in df.groupby("episode_index"):
        a = np.stack(g.sort_values("frame_index")["action"].to_numpy())
        dt = 1.0 / args.hz
        th = np.cumsum(a[:, it]) * dt  # rad
        rows.append({"ep": int(ep), "theta_deg": float(np.degrees(th[-1])), "x_m": float(a[:, ix].sum() * dt),
                     "theta_max_deg": float(np.degrees(th.max())), "frames": len(a)})
    t = pd.DataFrame(rows)
    out = {}
    for k, ratio in (("theta_deg", args.ratio_theta), ("x_m", args.ratio_x)):
        v = t[k].to_numpy()
        out[k] = {"mean": v.mean(), "std": v.std(ddof=1), "p10": np.percentile(v, 10), "p50": np.median(v),
                  "p90": np.percentile(v, 90), "min": v.min(), "max": v.max()}
        out[k + "_meas"] = {s: x * ratio for s, x in out[k].items()}
    print(f"{args.repo} · {len(t)} ep · {args.hz} Hz 명령 적분 (실측 환산 ×{args.ratio_theta} 회전 · ×{args.ratio_x} 전진)")
    for k in ("theta_deg", "x_m", "theta_deg_meas", "x_m_meas"):
        s = out[k]
        print(f"  {k:15s} 평균 {s['mean']:7.3f} ± {s['std']:.3f} · p10 {s['p10']:7.3f} · 중앙 {s['p50']:7.3f} · p90 {s['p90']:7.3f} · 범위 {s['min']:.3f}~{s['max']:.3f}")
    print(f"  상관(θ, x) {np.corrcoef(t.theta_deg, t.x_m)[0, 1]:+.2f} · 끝 뒤 되돌림(θ_max − θ_end) 중앙 {np.median(t.theta_max_deg - t.theta_deg):.2f}°")
    if args.json:
        json.dump({"repo": args.repo, "hz": args.hz, "ratio_theta": args.ratio_theta, "ratio_x": args.ratio_x, "stats": out, "episodes": rows},
                  open(args.json, "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
