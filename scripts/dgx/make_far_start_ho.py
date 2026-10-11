"""「흔들린 시작」 오프라인 프록시용 홀드아웃 — 시작 자세가 그 태스크 메도이드에서 먼 상위 25% 에피소드만 (보드 「탐색 지도」 P1, 10/11).

입력  configs/datasets/all11_task{NN}_ho_hot.json (우리 홀드아웃 11개) + /raid/kiro-ai/eval/DQ/DQ_all.csv (data_quality_audit.py 의
      start_pose_dist = 에피소드 첫 프레임 팔 12관절과 그룹(repo, task_index) 메도이드 첫 프레임의 L2, rad)
출력  configs/datasets/far_start_ho/all11_task{NN}_ho_hot.json — 같은 구조, episodes 만 줄임 (항목마다 최소 5개)
사용  python3 scripts/dgx/make_far_start_ho.py [--q 0.75] [--dq /raid/kiro-ai/eval/DQ/DQ_all.csv]
      그 뒤 start_chunk_check.py --manifest-dir configs/datasets/far_start_ho --data-root <2호기 루트>
"""
import argparse, csv, json, shutil
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--q", type=float, default=0.75)
ap.add_argument("--dq", default="/raid/kiro-ai/eval/DQ/DQ_all.csv"); ap.add_argument("--min", type=int, default=5)
a = ap.parse_args()
root = Path(__file__).resolve().parents[2] / "configs/datasets"; out = root / "far_start_ho"; out.mkdir(exist_ok=True)
rows = list(csv.DictReader(open(a.dq)))
dist = {}
for r in rows:
    dist[(r["repo"], int(r["episode_index"]))] = float(r["start_pose_dist"])
print(f"DQ 행 {len(rows)} · repo {len({r['repo'] for r in rows})}")
print("태스크 | 항목 repo | ho ep | 문턱(rad, q=%.2f) | far ep | far 중앙 / ho 중앙" % a.q)
total_ho = total_far = 0
for nn in range(1, 12):
    src = root / f"all11_task{nn:02d}_ho_hot.json"; m = json.load(open(src))
    entries = m["entries"] if isinstance(m, dict) and "entries" in m else m
    assert isinstance(entries, list), src
    for e in entries:
        eps = e["episodes"]; repo = e["repo_id"].split("/")[-1]
        d = np.array([dist.get((repo, i), np.nan) for i in eps])
        if np.isnan(d).all():
            d = np.array([dist.get((e["repo_id"], i), np.nan) for i in eps])
        assert not np.isnan(d).any(), f"{src.name} {repo}: DQ 에 없는 ep {[i for i,x in zip(eps,d) if np.isnan(x)][:5]}"
        thr = float(np.quantile(d, a.q)); far = [i for i, x in zip(eps, d) if x >= thr]
        if len(far) < a.min:
            far = [i for i, _ in sorted(zip(eps, d), key=lambda t: -t[1])[: a.min]]
        print(f"t{nn:02d} | {repo[:38]:38s} | {len(eps):3d} | {thr:.3f} | {len(far):2d} | {np.median([dist[(repo,i)] if (repo,i) in dist else dist[(e['repo_id'],i)] for i in far]):.3f} / {np.median(d):.3f}")
        e["episodes"] = far; total_ho += len(eps); total_far += len(far)
    json.dump(m, open(out / src.name, "w"), indent=1, ensure_ascii=False)
print(f"합계 ho {total_ho} → far {total_far}  → {out}")
