#!/usr/bin/env python
"""단계 종료 도달 보정 — 정책(ACT)이 멈춘 자리에서 목표 자세까지 남은 방향·거리를 cam_high RGB-D 로 재서 닫는다.

  teach    로봇을 목표 자세에 세우고 기준 프레임(RGB-D 한 장, 15 프레임 중앙값)을 저장한다 — 베이스 안 움직임
  measure  지금 자세 → 기준 자세 잔차만 잰다 — 베이스 안 움직임 (정책 단독 평가용)
  correct  잔차를 「회전 → 재측정 → 직진 → 재측정 …」 으로 닫는다 — 🚨 베이스가 움직인다

잔차 = depth_yaw.motion(현재, 기준): 현재 → 기준으로 가려면 돌 yaw(+ 왼쪽)·앞·옆 이동 (바닥 평면 기준).
역방향 motion(기준, 현재) 의 yaw 와 합이 --max-yaw-mismatch 를 넘으면 측정 실패로 본다.
--by rack: 특징점 대신 랙 자체를 depth 로 찾아(rack_pose.py) 기준 대비 랙 자세 차로 잰다 — 흰 책상 장면에서 ORB 인라이어가 모자랄 때.
측정마다 두 방식을 다 기록한다(report.json 의 alt). 동작은 --by 쪽으로만 한다.
카메라는 회전 중심에서 떨어져 있어 돌면 카메라 위치도 움직인다 → 동작 하나마다 다시 재고, 회전을 먼저 한다.
회전 = CameraTurner(바퀴 회전량으로 정지 + 정지 VO 보정, 10/28 PC2), 직진 = CameraDriver(같은 회전기 공유).

  ./run.sh scripts/arrive.py teach --name t01                 # 목표 자세에 세운 뒤
  ./run.sh scripts/arrive.py measure --name t01               # 정책이 멈춘 뒤 (보정 전)
  ./run.sh scripts/arrive.py correct --name t01 --dry-run     # 베이스 가짜 — 첫 계획만 출력
  ./run.sh scripts/arrive.py correct --name t01               # 🚨 동작마다 Enter 확인
  ./run.sh scripts/arrive.py correct --name t01 --by rack     # 🚨 랙 기준으로

정책 eval 이 끝나 로봇·카메라를 놓은 뒤에 실행한다 — 같은 cam_high·베이스 시리얼을 동시에 열지 않는다.
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from base_drive import DEPTH_SCALE, DEPTH_SCALE_FIX  # noqa: E402  (TROSSEN_PC 로 고른다)
from depth_yaw import motion  # noqa: E402
from rack_pose import rack_pose, rack_residual  # noqa: E402


def residual(g, d, ref_g, ref_d, K, min_inliers=30, max_mismatch=1.0) -> dict:
    """현재 (g, d) → 기준 (ref_g, ref_d) 로 가는 yaw·앞·옆. ok=False 면 쓰지 않는다."""
    r = motion(g, d, ref_g, ref_d, K)
    rv = motion(ref_g, ref_d, g, d, K)
    out = {"inliers": r["inliers"], "inliers_rev": rv["inliers"], "ok": False}
    if r["yaw_deg"] is None or rv["yaw_deg"] is None:
        return out
    out.update(yaw_deg=r["yaw_deg"], yaw_rev_deg=-rv["yaw_deg"],
               fwd_m=r["fwd_m"] * DEPTH_SCALE_FIX, left_m=r["left_m"] * DEPTH_SCALE_FIX)
    out["ok"] = min(r["inliers"], rv["inliers"]) >= min_inliers and abs(r["yaw_deg"] + rv["yaw_deg"]) <= max_mismatch
    return out


def marker_residual(g, d, ref_marker, up, Kc) -> dict:
    """평가용 독립 측정 — 눕힌 마커 방위 변화로 본 현재 → 기준 회전 (+ 왼쪽). 마커가 없으면 빈 dict."""
    import marker_yaw as mk
    cur = mk.measure(g, d, up, Kc)
    return {k.split(":")[-1]: -mk.wrap(ref_marker[k]["az_deg"] - cur[k]["az_deg"], 360)
            for k in ref_marker if k in cur and ":flat" in k}


def _ref_dir(name: str) -> Path:
    return Path("outputs/refs") / name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["teach", "measure", "correct"])
    ap.add_argument("--name", required=True, help="기준 이름 (outputs/refs/<name>/)")
    ap.add_argument("--pc", default=os.environ.get("TROSSEN_PC", "pc1"))
    ap.add_argument("--tol-deg", type=float, default=1.0)
    ap.add_argument("--tol-m", type=float, default=0.02)
    ap.add_argument("--max-deg", type=float, default=45.0, help="한 번에 돌 회전 상한 — 넘으면 측정을 의심하고 멈춘다")
    ap.add_argument("--max-m", type=float, default=0.2, help="한 번에 갈 거리 상한 (10/28 사용자 지정 0.2)")
    ap.add_argument("--max-iters", type=int, default=5)
    ap.add_argument("--min-inliers", type=int, default=30)
    ap.add_argument("--max-yaw-mismatch", type=float, default=1.0, help="정·역방향 yaw 차 상한 °")
    ap.add_argument("--by", choices=["orb", "rack"], default="orb", help="동작에 쓸 잔차 — orb(장면 특징점) · rack(랙 depth)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    from depth_approach import capture, open_cam
    from depth_probe import SERIALS
    if args.pc not in SERIALS:
        raise SystemExit(f"--pc 는 {list(SERIALS)} 중 하나")
    ref = _ref_dir(args.name)
    out = Path("outputs/arrive") / (datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{args.cmd}_{args.name}" + ("_dry" if args.dry_run else ""))
    if os.environ.get("TROSSEN_PC", "pc1") != args.pc:
        raise SystemExit(f"TROSSEN_PC={os.environ.get('TROSSEN_PC')} 와 --pc {args.pc} 가 다르다 — depth 배율이 TROSSEN_PC 로 정해진다")
    if args.pc not in DEPTH_SCALE:
        print(f"⚠ {args.pc} 의 depth 거리 배율 미측정 — 1.0 으로 쓴다 (거리 잔차가 수 % 틀릴 수 있다)")
    cam, scale, K = open_cam(args.pc, 640, 480, 30)
    import pyrealsense2 as rs
    ci = cam.rs_profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    Kc = (ci.fx, ci.fy, ci.ppx, ci.ppy)  # 마커 모서리는 color 에서 잡는다 — 이 PC 카메라 값

    def frame():
        color, depth = capture(cam, 15, scale)
        return cv2.cvtColor(color, cv2.COLOR_RGB2GRAY), depth

    if args.cmd == "teach":
        try:
            g, d = frame()
        finally:
            cam.disconnect()
        import marker_yaw as mk
        up = mk.floor_up(d, K)
        ref.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ref / "ref_gray.png"), g)
        np.save(ref / "ref_depth_m.npy", d)
        meta = {"time": datetime.now().isoformat(timespec="seconds"), "pc": args.pc, "K": list(K), "K_color": list(Kc),
                "up": up.tolist(), "marker": mk.measure(g, d, up, Kc)}
        (ref / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=float))
        print(f"기준 저장: {ref} (마커 {[k for k in meta['marker'] if ':flat' in k] or '없음'})")
        return

    ref_g = cv2.imread(str(ref / "ref_gray.png"), cv2.IMREAD_GRAYSCALE)
    if ref_g is None:
        raise SystemExit(f"기준이 없다: {ref} — 먼저 teach")
    ref_d = np.load(ref / "ref_depth_m.npy")
    meta = json.loads((ref / "meta.json").read_text())
    if meta["pc"] != args.pc:
        raise SystemExit(f"기준은 {meta['pc']} 에서 찍었다 — 이 PC({args.pc})에서 teach 를 다시 한다")
    up = np.array(meta["up"])
    rack_ref = rack_pose(ref_g, ref_d, K)
    if args.by == "rack" and not rack_ref["ok"]:
        raise SystemExit(f"기준 프레임에서 랙을 못 찾았다: {rack_ref.get('why')}")
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def measure(tag):
        g, d = frame()
        ro = residual(g, d, ref_g, ref_d, K, args.min_inliers, args.max_yaw_mismatch)
        rr = rack_residual(rack_pose(g, d, K, rack_ref.get("up")), rack_ref)  # 바닥 법선은 기준 것 — 프레임마다 다시 맞추면 yaw 가 흔들린다
        if rr["ok"]:
            rr["fwd_m"] *= DEPTH_SCALE_FIX
            rr["left_m"] *= DEPTH_SCALE_FIX
        if ro["ok"]:
            print(f"  [{tag}] orb  yaw {ro['yaw_deg']:+.2f}° (역 {ro['yaw_rev_deg']:+.2f}) · 앞 {ro['fwd_m']:+.3f} m · "
                  f"옆 {ro['left_m']:+.3f} m · 인라이어 {ro['inliers']}/{ro['inliers_rev']}")
        else:
            print(f"  [{tag}] orb  측정 실패 — 인라이어 {ro['inliers']}/{ro['inliers_rev']}, yaw {ro.get('yaw_deg')} / 역 {ro.get('yaw_rev_deg')}")
        if rr["ok"]:
            print(f"  [{tag}] rack yaw {rr['yaw_deg']:+.2f}° · 앞 {rr['fwd_m']:+.3f} m · 옆 {rr['left_m']:+.3f} m · 윗면 {rr['n']}/{rr['n_ref']} 점")
        else:
            print(f"  [{tag}] rack 측정 실패 — {rr.get('why')}")
        r, alt = (ro, rr) if args.by == "orb" else (rr, ro)
        r["alt"] = alt
        r["marker_deg"] = marker_residual(g, d, meta["marker"], up, Kc)
        r["tag"] = tag
        print(f"  [{tag}] → {args.by} 로 판단 · 마커 {r['marker_deg'] or '없음'}")
        cv2.imwrite(str(out / f"{len(log):02d}_{tag}.png"), g)
        log.append(r)
        return r

    status = "measured"
    try:
        if args.cmd == "measure":
            measure("before")
            return
        from base_drive import CameraDriver
        from base_turn import CameraTurner
        from measure_base import _check_alive, _connect
        base, cleanup = _connect(args.dry_run)
        try:
            if not args.dry_run:
                _check_alive(base, 1, probe=0.15)
            turner = CameraTurner(base, cam, scale, K, creep_deg=8.0, stop_by="odom", min_move_deg=6.0)
            drv = CameraDriver(base, cam, scale, K)
            drv.turner = turner  # 도착 뒤 방향 되돌리기도 같은 회전기(odom 정지·비 학습)를 쓴다
            status = "max_iters"
            for it in range(args.max_iters):
                r = measure("before" if it == 0 else f"it{it}")
                if not r["ok"]:
                    status = "measure_failed"
                    break
                if abs(r["yaw_deg"]) <= args.tol_deg and abs(r["fwd_m"]) <= args.tol_m:
                    status = "converged"
                    break
                # shortcut: 옆(left_m) 오차는 기록만 한다 — 차동구동으로 닫으려면 돌고-가고-돌기가 필요, 옆 오차가 결과를 가르면 그때
                kind, amt = ("turn", r["yaw_deg"]) if abs(r["yaw_deg"]) > args.tol_deg else ("drive", r["fwd_m"])
                if (kind == "turn" and abs(amt) > args.max_deg) or (kind == "drive" and abs(amt) > args.max_m):
                    print(f"  {kind} {amt:+.3f} 가 상한 밖 — 측정을 의심하고 멈춘다")
                    status = "over_limit"
                    break
                if args.dry_run:
                    print(f"  (dry-run) 다음 동작: {kind} {amt:+.3f}")
                    status = "dry_run"
                    break
                if not args.yes:
                    input(f"  [{it + 1}] {kind} {amt:+.3f}{'°' if kind == 'turn' else ' m'} — 주변 비었으면 Enter: ")
                res = turner.turn(amt) if kind == "turn" else drv.drive(amt)
                res.pop("last_frame", None)
                log[-1]["action"] = {"kind": kind, "amount": amt, "result": res}
            else:
                measure(f"it{args.max_iters}")
        finally:
            cleanup()
    finally:
        cam.disconnect()
        (out / "report.json").write_text(json.dumps({"args": vars(args), "ref_meta_time": meta["time"], "status": status, "log": log},
                                                    indent=2, ensure_ascii=False, default=float))
        print(f"{status} · 저장: {out}")


if __name__ == "__main__":
    main()
