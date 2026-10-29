#!/usr/bin/env python
"""논문 실기 한 회차 — 🚨 정책·보정이 베이스를 움직인다. 평가는 손 측정(바닥 표시 + 줄자·각도기), 카메라 값은 기록만.

  A   정책 단독 — ARRIVE_GATE=time ARRIVE_TIME_S=12 (고정 시간)
  BC  odom 판정으로 끊고(B) → 손 측정 → arrive.py correct --by rack (C) → 손 측정

  ./run.sh scripts/trial.py A  --name t01      # 회차마다 한 번. 조건은 번갈아 (A, BC, A, BC …)
  ./run.sh scripts/trial.py BC --name t01
  ./run.sh scripts/trial.py BC --name t01 --dry-run   # 정책은 명령만, 보정은 가짜 베이스

손 측정 부호(목표 표시 대비 로봇 자세): yaw + = 왼쪽으로 더 돌았다 · 앞 + = 목표를 지나쳤다 · 옆 + = 목표보다 왼쪽. 못 재면 빈칸.
카메라 잔차는 반대 약속(「현재 → 기준으로 가려면」)이라 손 yaw ≈ −카메라 yaw 다.
결과: outputs/trials/<name>.csv 한 줄 — git SHA·정책 로그 이름·판정·손 측정 전/후·보정 상태·반복 수·시간·카메라 전/후(rack·orb).
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = "kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000"  # README 정책 #76
GATE = {"A": {"ARRIVE_GATE": "time", "ARRIVE_TIME_S": "12"},
        "BC": {"ARRIVE_GATE": "odom", "ARRIVE_STATS": "configs/t01_demo_endpoints.json"}}
COLS = ["time", "sha", "cond", "run", "fired", "odom_theta_deg", "odom_x_m", "hand_yaw_deg", "hand_fwd_m", "hand_left_m",
        "correct_status", "correct_moves", "correct_s", "after_hand_yaw_deg", "after_hand_fwd_m", "after_hand_left_m",
        "cam_before_rack_yaw", "cam_before_rack_fwd", "cam_before_orb_yaw", "cam_before_orb_fwd", "cam_before_orb_inliers",
        "cam_after_rack_yaw", "cam_after_rack_fwd", "cam_after_orb_yaw", "cam_after_orb_fwd", "note"]


def hand(tag: str) -> dict:
    print(f"\n  [{tag}] 손 측정 — 목표 표시 대비 (yaw + 왼쪽으로 더 돔 · 앞 + 지나침 · 옆 + 왼쪽, 못 재면 Enter)")
    out = {}
    for k, label in (("yaw_deg", "yaw °"), ("fwd_m", "앞 m"), ("left_m", "옆 m")):
        while True:
            v = input(f"    {label}: ").strip()
            try:
                out[k] = float(v) if v else ""
                break
            except ValueError:
                print("    숫자로 (예: -2.5, 0.03)")
    return out


def cam(log_entry: dict) -> dict:
    """arrive report 의 한 측정 → rack·orb 값 (--by rack 이므로 본값 = rack, alt = orb)."""
    o = log_entry.get("alt", {})
    g = lambda d, k: round(d[k], 4) if d.get("ok") and d.get(k) is not None else ""  # noqa: E731
    return {"rack_yaw": g(log_entry, "yaw_deg"), "rack_fwd": g(log_entry, "fwd_m"),
            "orb_yaw": g(o, "yaw_deg"), "orb_fwd": g(o, "fwd_m"), "orb_inliers": o.get("inliers", "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cond", choices=list(GATE))
    ap.add_argument("--name", required=True, help="기준 이름 (outputs/refs/<name>/)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "scripts"]).returncode:
        sha += "+dirty"  # 커밋 안 된 코드로 돈 회차는 표시한다
    row = {c: "" for c in COLS} | {"time": datetime.now().isoformat(timespec="seconds"), "sha": sha, "cond": args.cond}

    input(f"\n== {args.cond} · {sha} — 출발 표시에 맞추고 주변 비었으면 Enter: ")
    logs = Path.home() / "eval_logs"
    before = set(logs.glob("*.arrive.csv"))
    env = {**os.environ, **GATE[args.cond], "DRY_RUN": "1" if args.dry_run else "0"}
    rc = subprocess.run(["scripts/run_policy.sh", REPO, "1", "100", "1"], env=env).returncode
    if rc:
        row["note"] = f"run_policy rc={rc}"
    new = sorted(set(logs.glob("*.arrive.csv")) - before)
    if new:
        row["run"] = new[-1].name.removesuffix(".arrive.csv")
        last = list(csv.DictReader(new[-1].open()))[-1]
        row.update(fired=last["fired"] or "(없음)", odom_theta_deg=last["meas_theta_deg"], odom_x_m=last["meas_x_m"])
    h = hand("정책 뒤")
    row.update(hand_yaw_deg=h["yaw_deg"], hand_fwd_m=h["fwd_m"], hand_left_m=h["left_m"])

    if args.cond == "BC":
        root = Path("outputs/arrive")
        seen = set(root.glob("*")) if root.is_dir() else set()
        t0 = time.monotonic()
        subprocess.run([sys.executable, "scripts/arrive.py", "correct", "--name", args.name, "--by", "rack", "--yes",
                        *(["--dry-run"] if args.dry_run else [])])
        row["correct_s"] = round(time.monotonic() - t0, 1)
        new = sorted(set(root.glob("*")) - seen)
        if new and (new[-1] / "report.json").exists():
            rep = json.loads((new[-1] / "report.json").read_text())
            log = rep["log"]
            row.update(correct_status=rep["status"], correct_moves=sum("action" in x for x in log))
            row.update({f"cam_before_{k}": v for k, v in cam(log[0]).items()})
            row.update({f"cam_after_{k}": v for k, v in cam(log[-1]).items() if k != "orb_inliers"})
        else:
            row["correct_status"] = "report 없음"
        h = hand("보정 뒤")
        row.update(after_hand_yaw_deg=h["yaw_deg"], after_hand_fwd_m=h["fwd_m"], after_hand_left_m=h["left_m"])

    note = input("\n  메모 (없으면 Enter): ").strip()
    row["note"] = "; ".join(x for x in (row["note"], note) if x)
    out = Path("outputs/trials") / f"{args.name}{'_dry' if args.dry_run else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out.exists()
    with out.open("a", newline="") as f:
        w = csv.DictWriter(f, COLS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    print(f"\n  기록: {out}\n  " + " · ".join(f"{k}={row[k]}" for k in ("cond", "fired", "hand_yaw_deg", "hand_fwd_m", "correct_status",
                                                                         "correct_moves", "after_hand_yaw_deg", "after_hand_fwd_m")))


if __name__ == "__main__":
    main()
