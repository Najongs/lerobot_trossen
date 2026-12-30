"""rack_pose 검산 — 책상 + 검은 상자 장면을 아는 카메라 자세로 레이캐스팅해 잔차 부호·크기를 맞춘다 (실기 프레임 불필요).

  ./run.sh tests/test_rack.py
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from rack_pose import rack_pose, rack_residual  # noqa: E402

K = (388.65, 388.65, 322.43, 237.48)  # PC1 cam_high depth (10/29 teach)
H, PITCH = 0.37, math.radians(37.0)  # 책상 위 카메라 높이 · 숙임 (10/29 기준 프레임 실측 근처)
BOX = dict(x=0.42, y=0.03, yaw=math.radians(5.0), half=(0.045, 0.062, 0.0325))  # 랙 ≈ 9×12.4×6.5 cm


def render(cam_x=0.0, cam_y=0.0, heading_deg=0.0, box=True):
    """세계: X 앞 · Y 왼 · Z 위, 책상 Z=0. 카메라(x 오른 · y 아래 · z 앞)가 (cam_x, cam_y, H) 에서 heading 만큼 왼쪽으로 돈 자세."""
    th = math.radians(heading_deg)
    rot = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    cz = rot @ [math.cos(PITCH), 0, -math.sin(PITCH)]
    cxv = rot @ [0, -1, 0]
    cyv = np.cross(cz, cxv)
    Rwc = np.stack([cxv, cyv, cz], 1)
    fx, fy, cx, cy = K
    v, u = np.mgrid[0:480, 0:640]
    d = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(u, float)], -1) @ Rwc.T  # 카메라 z=1 당 세계 방향 → t = depth
    o = np.array([cam_x, cam_y, H])
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[..., 2] < 0, -H / d[..., 2], np.inf)
        gray = np.full(t.shape, 140, np.uint8)
        if box:
            c, s = math.cos(-BOX["yaw"]), math.sin(-BOX["yaw"])
            ob = np.array([c * (o[0] - BOX["x"]) - s * (o[1] - BOX["y"]), s * (o[0] - BOX["x"]) + c * (o[1] - BOX["y"]), o[2] - BOX["half"][2]])
            db = np.stack([c * d[..., 0] - s * d[..., 1], s * d[..., 0] + c * d[..., 1], d[..., 2]], -1)
            lo = (-np.array(BOX["half"]) - ob) / db
            hi = (np.array(BOX["half"]) - ob) / db
            tn, tf = np.minimum(lo, hi).max(-1), np.maximum(lo, hi).min(-1)
            hit = (tn < tf) & (tf > 0) & (tn < t)
            t = np.where(hit, tn, t)
            gray[hit] = 10
    depth = np.where(np.isfinite(t) & (t < 3.0), t, 0.0).astype(np.float32)
    gray[depth == 0] = 90
    return gray, depth


def expected(cam_x, cam_y, heading_deg):
    """현재(cam, heading) → 기준(원점, 0°): 돌 yaw = −heading, 기준 원점의 현재 좌표 = R(−heading)·(−cam)."""
    a = math.radians(-heading_deg)
    return -heading_deg, math.cos(a) * -cam_x - math.sin(a) * -cam_y, math.sin(a) * -cam_x + math.cos(a) * -cam_y


def test_pose():
    p = rack_pose(*render(), K)
    assert p["ok"], p
    assert abs(p["f_m"] - BOX["x"]) < 0.005 and abs(p["l_m"] - BOX["y"]) < 0.005, p  # 윗면 중심 = 상자 중심
    assert abs(((p["psi_deg"] - 95.0) + 90) % 180 - 90) < 1.0, p  # 긴 축(Y 쪽 0.062) = 5° + 90°


def test_residual():
    ref = rack_pose(*render(), K)
    for cam in ((0.0, 0.0, 0.0), (-0.10, 0.03, 8.0), (0.05, -0.04, -12.0), (-0.15, 0.0, 20.0)):
        r = rack_residual(rack_pose(*render(*cam), K), ref)
        yaw, fwd, left = expected(*cam)
        print(f"  카메라 {cam}: yaw {r['yaw_deg']:+.2f}° (정답 {yaw:+.2f}) · 앞 {r['fwd_m']:+.4f} ({fwd:+.4f}) · 옆 {r['left_m']:+.4f} ({left:+.4f}) m · 윗면 {r['n']}")
        assert r["ok"] and abs(r["yaw_deg"] - yaw) < 0.5 and abs(r["fwd_m"] - fwd) < 0.005 and abs(r["left_m"] - left) < 0.005, (cam, r)


def test_axis_aligned():
    """10/29 기준 프레임처럼 랙이 축과 나란해도 각이 계단에 붙지 않는다."""
    yaw0 = BOX["yaw"]
    BOX["yaw"] = 0.0
    try:
        ref = rack_pose(*render(), K)
        r = rack_residual(rack_pose(*render(0.0, 0.0, 1.5), K), ref)
    finally:
        BOX["yaw"] = yaw0
    assert r["ok"] and abs(r["yaw_deg"] + 1.5) < 0.3, r


def test_missing():
    r = rack_residual(rack_pose(*render(box=False), K), rack_pose(*render(), K))
    assert not r["ok"] and r["why"], r


if __name__ == "__main__":
    for t in (test_pose, test_residual, test_axis_aligned, test_missing):
        t()
        print(f"{t.__name__} 통과")
