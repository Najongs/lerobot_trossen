#!/usr/bin/env python
"""cam_high RGB-D 한 장에서 랙(검은 튜브 랙) 자세 — 특징점 대신 depth·밝기로 물체를 찾는다.

ORB 대응은 흰 책상·민무늬 벽에서 랙 위 점만 남아 정책이 멈춘 자리(목표에서 ~10°·수십 cm)에서 인라이어 9~16 개였다
(PC1 10/29 회차 3개, 기준 30). 랙은 흰 책상 위에 솟은 유일한 검은 물체라 depth·밝기로 바로 잘린다.

  1. 책상 평면 = 바닥 법선 방향 높이의 최빈값. 법선은 기준 프레임 것을 넘겨 고정한다 — 카메라는 로봇에 붙어 있고 바닥은 평평한데,
     프레임마다 RANSAC(depth_yaw.floor_normal) 하면 0.5° 가까이 흔들려 그대로 yaw 에 얹힌다(10/29 정지 3 장)
  2. 랙 = 책상 위 MIN_H~MAX_H 이고 gray < DARK 인 픽셀의 가장 큰 덩어리
  3. 위치 = 윗면(높이 상위 TOP_BAND) 점을 바닥 평면(앞·왼)에 내린 최소 외접 사각형의 중심 — 정지 3 장 ±2 mm
  4. 방향 = 영상에서 랙 아래 모서리(검정 → 흰 책상, 열마다)의 광선을 책상 평면에 맞힌 점들의 직선 → ψ (180° 모호 → 잔차는 ±90° 로 접는다).
     검은 무광 면의 depth 를 쓰는 방법은 다 흔들렸다(같은 자리·같은 장면, 10/29 기준 1 장 + 정지 3 장):
       윗면 발자국 사각형 65~94° (먼 모서리가 뭉개진 둥근 덩어리) · 앞면 점 직선 기준 대비 −2.4~−3.8° (앞면 depth 가 ±5 mm 물결).
     영상 모서리는 그 장들끼리 기울기 1.03~1.07° 로 같았다 — 책상 평면(흰 면 depth)과 픽셀 위치만 쓴다

잔차는 depth_yaw.motion 과 같은 약속: 현재 → 기준으로 가려면 돌 yaw(+ 왼쪽)·앞·옆 (현재 카메라의 바닥 평면 좌표).
  rack_pose(gray, depth, K[, up]) → {"ok", "f_m", "l_m", "psi_deg", "edge_m", "up", ...}      rack_residual(cur, ref) → {"ok", "yaw_deg", "fwd_m", "left_m", ...}
"""

import math

import cv2
import numpy as np

from depth_yaw import floor_normal, level_basis, points

DARK, MIN_H, MAX_H, TOP_BAND = 70, 0.01, 0.25, 0.012  # gray · 책상 위 높이 m · 윗면 두께 m (10/29 PC1 기준 프레임: 랙 윗면 ≈ 6.5 cm, gray ≈ 9)
EDGE_TRIM, LINE_TRIM = 0.12, 0.01  # 모서리 양 끝(옆면·모퉁이)에서 뺄 열 비율 · 첫 직선에서 이만큼 먼 점은 빼고 다시 맞춘다 m
MIN_TOP, MIN_EDGE, MAX_EDGE_DIFF = 300, 30, 0.25  # 윗면 점 수 · 모서리 열 수 · 모서리 길이가 기준과 이만큼(비) 넘게 다르면 옆면을 잡은 것으로 본다


def _line(F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2D 점 → (단위 방향, 쓴 점 마스크). 전체 최소제곱(주성분) → LINE_TRIM 밖 점을 빼고 한 번 더."""
    keep = np.ones(len(F), bool)
    for _ in range(2):
        c = F[keep].mean(0)
        d = np.linalg.svd(F[keep] - c)[2][0]
        keep = np.abs((F - c) @ np.array([-d[1], d[0]])) < LINE_TRIM
    return d, keep


def rack_pose(gray: np.ndarray, depth: np.ndarray, K, up: np.ndarray | None = None) -> dict:
    P = points(depth, K, 1)
    if up is None:
        up = floor_normal(points(depth, K))
    up = np.asarray(up, float)
    f, l = level_basis(up)
    h = P @ up
    ok = np.isfinite(h)
    if ok.sum() < 1000:
        return {"ok": False, "why": "depth 부족"}
    hist, e = np.histogram(h[ok], bins=200)
    i = hist.argmax()
    h_tab = (e[i] + e[i + 1]) / 2
    rel = np.where(ok, h - h_tab, np.nan)
    with np.errstate(invalid="ignore"):
        mask = ((rel > MIN_H) & (rel < MAX_H) & (gray < DARK)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))  # 벽 이음새 같은 1~2 px 선을 지운다
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return {"ok": False, "why": "랙 덩어리 없음"}
    k = 1 + st[1:, cv2.CC_STAT_AREA].argmax()
    comp = lab == k
    with np.errstate(invalid="ignore"):
        top = comp & (rel > np.percentile(rel[comp], 95) - TOP_BAND)
    out = {"up": up.tolist(), "n": int(top.sum()), "bbox": [int(v) for v in st[k, :4]]}
    if out["n"] < MIN_TOP:
        return {**out, "ok": False, "why": f"윗면 {out['n']} 점"}
    T = P[top]
    (cf, cl), _, _ = cv2.minAreaRect(np.c_[T @ f, T @ l].astype(np.float32))
    # 아래 모서리: 열마다 덩어리 맨 아래에서 어두운 픽셀을 따라 내려가 책상(밝음)과 만나는 곳 — 덩어리는 책상 위 1 cm 부터라 닿는 선까지 더 간다
    x0, w = st[k, cv2.CC_STAT_LEFT], st[k, cv2.CC_STAT_WIDTH]
    fx, fy, cx, cy = K
    E = []
    for u in range(int(x0 + EDGE_TRIM * w), int(x0 + (1 - EDGE_TRIM) * w)):
        col = np.nonzero(comp[:, u])[0]
        if not len(col):
            continue
        v = col.max()
        while v + 1 < gray.shape[0] and gray[v + 1, u] < DARK:
            v += 1
        ray = np.array([(u - cx) / fx, (v + 0.5 - cy) / fy, 1.0])  # 어두운 픽셀과 밝은 픽셀의 경계
        X = ray * (h_tab / (ray @ up))
        E.append((X @ f, X @ l))
    if len(E) < MIN_EDGE:
        return {**out, "ok": False, "why": f"아래 모서리 {len(E)} 열"}
    E = np.array(E)
    d, keep = _line(E)
    pr = E[keep] @ d
    out.update(f_m=float(cf), l_m=float(cl), psi_deg=float(np.degrees(np.arctan2(d[1], d[0]))), n_edge=int(keep.sum()),
               edge_m=float(pr.max() - pr.min()))
    out["ok"] = out["n_edge"] >= MIN_EDGE
    if not out["ok"]:
        out["why"] = f"아래 모서리 직선 {out['n_edge']} 열"
    return out


def _wrap180(a: float) -> float:
    return (a + 90.0) % 180.0 - 90.0  # 모서리 선은 방향이 없다 → (−90, 90]


def rack_residual(cur: dict, ref: dict) -> dict:
    """현재 랙 자세 → 기준 랙 자세로 만들려면 베이스가 돌(+ 왼)·갈 양. 랙이 움직이지 않았다고 본다."""
    out = {"ok": bool(cur.get("ok") and ref.get("ok")), "n": cur.get("n"), "n_ref": ref.get("n")}
    if not out["ok"]:
        out["why"] = cur.get("why") or ref.get("why")
        return out
    if abs(cur["edge_m"] / ref["edge_m"] - 1) > MAX_EDGE_DIFF:
        return {**out, "ok": False, "why": f"아래 모서리 {cur['edge_m']:.3f} m ≠ 기준 {ref['edge_m']:.3f} m — 옆면을 잡았을 수 있다"}
    yaw = _wrap180(cur["psi_deg"] - ref["psi_deg"])  # 베이스가 왼쪽으로 a 돌면 랙은 화면에서 −a 돈다
    a = math.radians(yaw)
    pf, pl = ref["f_m"], ref["l_m"]
    # 기준 카메라 원점의 현재 좌표 = p_cur − R(yaw)·p_ref
    out.update(yaw_deg=yaw, fwd_m=cur["f_m"] - (math.cos(a) * pf - math.sin(a) * pl),
               left_m=cur["l_m"] - (math.sin(a) * pf + math.cos(a) * pl))
    return out
