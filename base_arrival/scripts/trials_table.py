#!/usr/bin/env python
"""회차 로그(~/eval_logs/<회차>.log + .arrive.csv) → 표 (markdown + csv) · 비교 사진 모음 한 장. 로봇 무접촉.

수치 출처: 정책 끝·보정 끝 yaw 는 보정기의 랙 측정(cam_high RGB-D, rack_pose) — 보정에 쓴 센서와 같다(독립 측정 아님).
오도 θ·x 는 바퀴 실측 적분(arrive.csv). 회전 수·시간은 보정기 로그.

  ./run.sh scripts/trials_table.py 1029_1711 1029_1713 …   → outputs/trials/table.md · table.csv · grid.png (compare_frames.py 결과를 모음)
"""

import csv
import re
import sys
from pathlib import Path

import cv2
import numpy as np

LOGS = Path.home() / "eval_logs"


def parse(run: str) -> dict:
    log = (LOGS / f"{run}.log").read_text()
    rows = list(csv.DictReader((LOGS / f"{run}.arrive.csv").open()))
    yaws = [float(v) for v in re.findall(r"보정 측정 \d+: yaw ([+-]\d+\.\d+)", log)]
    fwds = [float(v) for v in re.findall(r"보정 측정 \d+: yaw [^ ]+ 앞 ([+-]\d+\.\d+)", log)]
    m = re.search(r"보정 (\w+) · 동작 (\d+)", log)
    fire = next((i for i, r in enumerate(rows) if r["fired"]), None)
    t_fire = float(rows[fire]["t_s"]) if fire is not None else None
    return {"run": run[5:9], "gate": rows[fire]["fired"].replace("odom:", "") if fire is not None else "", "t_fire_s": t_fire,
            "odom_theta_deg": float(rows[fire]["meas_theta_deg"]) if fire is not None else None,
            "odom_x_m": float(rows[fire]["meas_x_m"]) if fire is not None else None,
            "policy_yaw_deg": yaws[0] if yaws else None, "final_yaw_deg": yaws[-1] if yaws else None,
            "policy_fwd_m": fwds[0] if fwds else None, "final_fwd_m": fwds[-1] if fwds else None,
            "status": m.group(1) if m else "", "moves": int(m.group(2)) if m else None,
            "correct_s": round(float(rows[-1]["t_s"]) - t_fire, 1) if t_fire is not None else None,
            "path": " → ".join(f"{y:+.2f}" for y in yaws)}


def main():
    rs = [parse(r) for r in sys.argv[1:]]
    out = Path("outputs/trials")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "table.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, rs[0].keys())
        w.writeheader()
        w.writerows(rs)
    ok = [r for r in rs if r["status"] == "converged"]
    p = np.array([r["policy_yaw_deg"] for r in rs if r["policy_yaw_deg"] is not None])
    fn = np.array([r["final_yaw_deg"] for r in rs if r["final_yaw_deg"] is not None])
    mv = np.array([r["moves"] for r in rs if r["moves"] is not None])
    md = ["| 회차 | 판정 | 판정 시각 s | 오도 θ° / x m | 정책 끝 yaw° | 보정 끝 yaw° | 앞 m (끝) | 상태 | 회전 | 보정 s | 경로 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, spec: "" if v is None else format(v, spec)  # noqa: E731  로그가 덮인 회차(같은 분에 두 번 실행)는 빈칸
    for r in rs:
        md.append(f"| {r['run']} | {r['gate']} | {f(r['t_fire_s'], '.1f')} | {f(r['odom_theta_deg'], '+.1f')} / {f(r['odom_x_m'], '.3f')} | {f(r['policy_yaw_deg'], '+.2f')} | "
                  f"{f(r['final_yaw_deg'], '+.2f')} | {f(r['final_fwd_m'], '+.3f')} | {r['status']} | {f(r['moves'], 'd')} | {f(r['correct_s'], '.1f')} | {r['path']} |")
    md += ["", f"- 회차 {len(rs)} · 수렴 {len(ok)} ({100 * len(ok) / len(rs):.0f} %) · 수렴 아님 {[r['run'] + ' ' + (r['status'] or '로그 유실') for r in rs if r['status'] != 'converged'] or '없음'}",
           f"- 정책 끝 |yaw| 평균 {np.abs(p).mean():.2f}° (범위 {p.min():+.2f} ~ {p.max():+.2f}°) · 1° 안 {int((np.abs(p) <= 1).sum())}/{len(p)}",
           f"- 보정 끝 |yaw| 평균 {np.abs(fn).mean():.2f}° (범위 {fn.min():+.2f} ~ {fn.max():+.2f}°) · 1° 안 {int((np.abs(fn) <= 1).sum())}/{len(fn)}",
           f"- 회전 수 중앙 {np.median(mv):.0f} (범위 {mv.min()}~{mv.max()}) · 보정 시간 중앙 {np.median([r['correct_s'] for r in rs if r['correct_s'] is not None]):.1f} s",
           "- 출처: yaw·앞 = 보정기의 랙 측정(cam_high RGB-D, 보정에 쓴 센서) · 오도 = 바퀴 실측 적분 · 독립 측정(테이프·손) 아님"]
    (out / "table.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    tiles = [cv2.imread(str(Path("outputs/compare") / f"{r}.png")) for r in sys.argv[1:]]
    tiles = [cv2.resize(t, (960, 240)) for t in tiles if t is not None]
    cv2.imwrite(str(out / "grid.png"), np.vstack(tiles))
    print(f"→ {out / 'table.md'} · {out / 'table.csv'} · {out / 'grid.png'} ({len(tiles)} 장)")


if __name__ == "__main__":
    main()
