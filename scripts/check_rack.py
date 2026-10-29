#!/usr/bin/env python
"""랙 잔차(--by rack) 실기 검산 한 번에 — 🚨 베이스가 움직인다 (확인 없이 연달아).

목표 자리(teach 한 곳) 근처에 세운 뒤: 오른 5° → 왼 5° → 뒤 0.1 m → 앞 0.1 m (상대 이동이라 끝나면 제자리).
동작마다 base_turn/base_drive 가 남긴 전·후 프레임을 기준과 비교해, 잔차 변화량을 네 가지로 대조한다:
  rack(rack_pose) · orb(arrive.residual, 인라이어 30 미만이면 *) · 그 동작 도구의 VO(처음→끝) · 바퀴 오도(직진만)
잔차 = 「현재 → 기준으로 가려면」 이라 동작과 부호가 반대다: 왼쪽 a° 돌면 yaw 잔차 Δ ≈ −a, 뒤로 m 가면 앞 잔차 Δ ≈ +m.

  ./run.sh scripts/check_rack.py --name t01 --dry-run                         # 베이스 가짜 — 배관만
  ./run.sh scripts/check_rack.py --name t01                                   # 🚨 돌리고 표까지
  ./run.sh scripts/check_rack.py --name t01 --only outputs/base_turn/<런> …   # 이미 있는 런만 표로 (베이스 안 움직임)
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arrive import _ref_dir, residual  # noqa: E402
from rack_pose import rack_pose, rack_residual  # noqa: E402

STEPS = [("base_turn", ["--deg", "-5", "--stop-by", "odom", "--creep", "8", "--min-move", "6"]),  # README 0번과 같은 회전 설정
         ("base_turn", ["--deg", "5", "--stop-by", "odom", "--creep", "8", "--min-move", "6"]),
         ("base_drive", ["--m", "-0.1"]),
         ("base_drive", ["--m", "0.1"])]


def run_step(tool: str, args: list[str], dry: bool) -> Path:
    root = Path("outputs") / tool
    before = set(root.glob("*")) if root.is_dir() else set()
    print(f"\n=== {tool} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, f"scripts/{tool}.py", *args, "--yes", *(["--dry-run"] if dry else [])], check=True)
    new = sorted(set(root.glob("*")) - before)
    if len(new) != 1:
        raise SystemExit(f"{root} 에 새 런이 {len(new)} 개 — 어느 것인지 모른다")
    return new[0]


def both(run: Path, stem: str, ref) -> tuple[dict, dict]:
    g = cv2.imread(str(run / f"{stem}_color.png"), cv2.IMREAD_GRAYSCALE)
    d = np.load(run / f"{stem}_depth_m.npy")
    ref_g, ref_d, K, rack_ref = ref
    return residual(g, d, ref_g, ref_d, K), rack_residual(rack_pose(g, d, K, rack_ref["up"]), rack_ref)


def table(runs: list[Path], name: str):
    ref_dir = _ref_dir(name)
    ref_g = cv2.imread(str(ref_dir / "ref_gray.png"), cv2.IMREAD_GRAYSCALE)
    ref_d = np.load(ref_dir / "ref_depth_m.npy")
    K = tuple(json.loads((ref_dir / "meta.json").read_text())["K"])
    ref = (ref_g, ref_d, K, rack_pose(ref_g, ref_d, K))
    print(f"\n{'동작':>16} | {'축':>4} | {'rack Δ':>8} | {'orb Δ':>9} | {'도구 VO':>8} | {'바퀴':>7} | rack−orb")
    for run in runs:
        rep = json.loads((run / "report.json").read_text())
        turn = "base_turn" in str(run)
        last = "turn0" if turn else "drive0"
        o0, r0 = both(run, "first", ref)
        o1, r1 = both(run, last, ref)
        key, unit = ("yaw_deg", "°") if turn else ("fwd_m", "m")
        res = rep["results"][0]
        tool = -res["final_yaw"] if turn else -res["final_m"]  # 도구는 움직인 양 → 잔차 부호로
        odo = "" if turn else f"{-res['odom_fwd_m']:+.3f}"
        dr = r1[key] - r0[key] if r0["ok"] and r1["ok"] else None
        do = o1.get(key, np.nan) - o0.get(key, np.nan) if o0.get(key) is not None and o1.get(key) is not None else None
        weak = "" if o0["ok"] and o1["ok"] else "*"
        fmt = (lambda v: f"{v:+.2f}") if turn else (lambda v: f"{v:+.3f}")
        print(f"{run.name:>16} | {('yaw' if turn else '앞'):>4} | {fmt(dr) if dr is not None else '실패':>8} | "
              f"{(fmt(do) + weak) if do is not None else '실패':>9} | {fmt(tool):>8} | {odo:>7} | "
              f"{fmt(dr - do) if dr is not None and do is not None else '':>6} {unit}"
              + ("" if r0["ok"] and r1["ok"] else f"  rack: {r0.get('why') or r1.get('why')}"))
        print(f"{'':>16} |  전→후 기준 대비: rack yaw {r0.get('yaw_deg', np.nan):+.2f}→{r1.get('yaw_deg', np.nan):+.2f}° 앞 {r0.get('fwd_m', np.nan):+.3f}→{r1.get('fwd_m', np.nan):+.3f} m"
              f" · orb 인라이어 {o0['inliers']}→{o1['inliers']}")
    print("* orb 인라이어 30 미만 (참고값). 잔차는 동작과 부호가 반대 — 도구 VO·바퀴 열은 이미 뒤집어 놓았다")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="기준 이름 (outputs/refs/<name>/)")
    ap.add_argument("--only", nargs="+", type=Path, help="이 런들만 표로 — 베이스를 움직이지 않는다")
    ap.add_argument("--dry-run", action="store_true", help="베이스 가짜 — 배관만 본다")
    args = ap.parse_args()
    runs = args.only or [run_step(t, a, args.dry_run) for t, a in STEPS]
    table(runs, args.name)


if __name__ == "__main__":
    main()
