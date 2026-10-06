"""11단계 채점 JSON 집계 -- eval_rollout 결과를 모델별 표로, 문턱과 함께 (계획 §2·§4.1).

`judge_mae.py` 는 문턱 0.007 고정·매니페스트 첫 항목만 읽어 11단계·팔 MAE 에 못 쓴다. 이 스크립트는 판정 규칙만 적용한다:
  이동 4단계(task01·03·06·10) 주 지표 base_step_mae, 문턱 0.0101(§73.2) · 조작 7단계 주 지표 arm_mae, 문턱 ≈0.007(S2-26; 2시드 폭이 있으면 그걸로)
  같은 exec 끼리만 비교한다 — 파일명 태그로 구분(기존 A11_* 는 exec 5, 새 채점은 *_e30).

사용: uv run --no-sync python scripts/judge_all11.py --ref "A11_s1000_{task}_120k.json" --new "TPH_s1000_{task}_120k_e30.json" [--ref2 ... --new2 ...] [--dir /raid/kiro-ai/eval]
  {task} 자리에 task01..task11 이 들어간다. 없는 파일은 「—」 로 두고 빼먹었다고 표시한다.
"""
import argparse, json
from pathlib import Path
import numpy as np

TASKS = [f"task{i:02d}" for i in range(1, 12)]
MOVE = {"task01", "task03", "task06", "task10"}
THR_BASE, THR_ARM = 0.0101, 0.007


def load(pattern, d):
    out = {}
    for t in TASKS:
        p = Path(d) / pattern.format(task=t)
        if not p.exists():
            out[t] = None; continue
        j = json.loads(p.read_text())
        # eval_rollout 산출: per_dataset = {repo_id: [에피소드별 행(arm_mae, base_step_mae, ...)]} -- 에피소드 평균을 쓴다
        rows = next(iter((j.get("per_dataset") or {}).values()), [])
        if not rows:
            out[t] = None; continue
        out[t] = {"base": float(np.mean([r["base_step_mae"] for r in rows])), "arm": float(np.mean([r["arm_mae"] for r in rows])),
                  "exec": j.get("exec_steps"), "n": len(rows)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="/raid/kiro-ai/eval")
    ap.add_argument("--ref", required=True); ap.add_argument("--ref2", default=None)
    ap.add_argument("--new", required=True); ap.add_argument("--new2", default=None)
    ap.add_argument("--label-ref", default="M1"); ap.add_argument("--label-new", default="new")
    args = ap.parse_args()
    R = [load(args.ref, args.dir)] + ([load(args.ref2, args.dir)] if args.ref2 else [])
    N = [load(args.new, args.dir)] + ([load(args.new2, args.dir)] if args.new2 else [])
    missing = [t for t in TASKS if any(x[t] is None for x in R + N)]
    print(f"{'태스크':8s} | 지표 | {args.label_ref:>14s} | {args.label_new:>14s} | 차(new−ref) | 문턱 | 판정")
    worse = []
    for t in TASKS:
        key = "base" if t in MOVE else "arm"; thr = THR_BASE if t in MOVE else THR_ARM
        rv = [x[t][key] for x in R if x[t] and x[t][key] is not None]; nv = [x[t][key] for x in N if x[t] and x[t][key] is not None]
        if not rv or not nv:
            print(f"{t:8s} | {key:4s} | {'—':>14s} | {'—':>14s} | — | {thr} | 파일 없음"); continue
        r, n = float(np.mean(rv)), float(np.mean(nv)); d = n - r
        if len(rv) == 2: thr = max(thr, abs(rv[0] - rv[1]))  # 2시드 폭이 있으면 그걸로 (§73.2 규칙)
        verdict = "나빠짐" if d > thr else ("나아짐" if d < -thr else "동률")
        if verdict == "나빠짐": worse.append(t)
        rs = f"{r:.4f}" + (f" ({rv[0]:.4f}/{rv[1]:.4f})" if len(rv) == 2 else ""); ns = f"{n:.4f}" + (f" ({nv[0]:.4f}/{nv[1]:.4f})" if len(nv) == 2 else "")
        ex = {x[t]["exec"] for x in R + N if x[t]}
        print(f"{t:8s} | {key:4s} | {rs:>14s} | {ns:>14s} | {d:+.4f} | {thr:.4f} | {verdict}" + (f"  ⚠️ exec 혼재 {sorted(ex)}" if len(ex) > 1 else ""))
    print(f"\n나빠진 태스크: {worse or '없음'} | 파일 없는 태스크: {missing or '없음'}")


if __name__ == "__main__":
    main()
