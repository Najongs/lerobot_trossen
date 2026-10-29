"""정책 루프 안에서 도는 랙 기준 도달 보정 — 틱마다 베이스 속도 하나를 돌려주는 상태기계 (별도 프로세스·입력 없음).

arrival_gate 가 도착을 판정한 틱부터 베이스 명령을 정책 출력 대신 이것으로 바꿔 낀다(팔은 정책 그대로). 순서:
  settle(0.8 s 정지) → measure(depth N 장 중앙값 → rack_pose 잔차) → 허용치 안이면 끝, 아니면 turn 또는 drive 를 바퀴 오도로
  목표 − 리드에서 멈춤 → settle → … 최대 max_iters 회. 한 번 움직였는데 같은 축 오차가 커지면 멈춘다(diverged) — 10/29 PC1 에서
  base_turn 의 「물러났다 다가가기」가 +4.6° 를 −5.8° 로 만든 왕복을 막는다.
잔차 약속은 rack_pose.rack_residual: yaw + = 왼쪽으로 돌아야 · fwd + = 앞으로 가야 (= 베이스 theta.vel·x.vel 의 + 방향).
yaw_only: 회전만 닫는다(앞뒤는 기록만) — 10/29 사용자 결정, 정책의 앞뒤는 그대로 두고 랙이 기준처럼 화면에 수평이 되게만.
"""

import json
import logging
import math
from pathlib import Path

import numpy as np

from rack_pose import rack_pose, rack_residual

logger = logging.getLogger("arrival_gate")

SETTLE_S, N_FRAMES = 0.8, 8
SPEED_DEG, SPEED_M, LEAD_DEG, LEAD_M = 8.0, 0.08, 1.2, 0.01  # 회전·직진 속도 · 명령 지연(≈0.15~0.19 s)만큼 먼저 멈추는 양
DIVERGE_DEG, DIVERGE_M = 0.5, 0.01


class RackCorrector:
    def __init__(self, ref_dir: Path, tol_deg: float, tol_m: float, max_iters: int, max_deg: float = 45.0, max_m: float = 0.2,
                 depth_scale: float = 1.0, estimator=None, yaw_only: bool = False):
        self.tol_deg, self.tol_m, self.max_iters, self.max_deg, self.max_m = tol_deg, tol_m, max_iters, max_deg, max_m
        self.yaw_only = yaw_only
        self.depth_scale = depth_scale  # PC 별 depth 거리 배율 (base_drive.DEPTH_SCALE)
        if estimator is None:
            import cv2
            ref_g = cv2.imread(str(ref_dir / "ref_gray.png"), cv2.IMREAD_GRAYSCALE)
            if ref_g is None:
                raise FileNotFoundError(f"기준이 없다: {ref_dir} — arrive.py teach 먼저")
            K = tuple(json.loads((ref_dir / "meta.json").read_text())["K"])
            ref = rack_pose(ref_g, np.load(ref_dir / "ref_depth_m.npy"), K)
            if not ref["ok"]:
                raise RuntimeError(f"기준 프레임에서 랙을 못 찾았다: {ref.get('why')}")
            estimator = lambda g, d: rack_residual(rack_pose(g, d, K, ref["up"]), ref)  # noqa: E731
        self.estimator = estimator
        self.reset()

    def reset(self):
        self.phase, self.t_phase, self.frames = "settle", None, []
        self.iters, self.move, self.result, self.log = 0, None, None, []  # move = (kind, amount, odom at start)
        self.last = {}  # 직전 잔차 — diverged 판정

    def _measure(self, gray, depths):
        d = np.stack(depths).astype(np.float32) * self.depth_scale
        d[d <= 0] = np.nan
        med = np.where(np.isfinite(d).mean(0) >= 0.5, np.nanmedian(d, 0), 0.0)  # depth_approach.capture 와 같은 규칙
        return self.estimator(gray, np.nan_to_num(med).astype(np.float32))

    def _decide(self, r: dict, th_deg: float, x_m: float):
        self.log.append({**r, "iter": self.iters, "after": self.move[0] if self.move else None})
        if not r["ok"]:
            return "measure_failed"
        yaw, fwd = r["yaw_deg"], r["fwd_m"]
        logger.info(f"[arrive] 보정 측정 {self.iters}: yaw {yaw:+.2f}° 앞 {fwd:+.3f} m 옆 {r['left_m']:+.3f} m")
        if abs(yaw) <= self.tol_deg and (self.yaw_only or abs(fwd) <= self.tol_m):
            return "converged"
        if self.move:
            k = self.move[0]
            new, old, m = (yaw, self.last["yaw_deg"], DIVERGE_DEG) if k == "turn" else (fwd, self.last["fwd_m"], DIVERGE_M)
            if new * old < 0 and abs(new) > abs(old) + m:  # 목표를 지나쳐 반대쪽에 더 크게 — 왕복. 같은 쪽에 남은 건(안 움직임·잡음) 다시 돈다 (10/29 1709)
                return "diverged"
        if self.iters >= self.max_iters:
            return "max_iters"
        kind, amt = ("turn", yaw) if abs(yaw) > self.tol_deg else ("drive", fwd)
        if abs(amt) > (self.max_deg if kind == "turn" else self.max_m):
            return "over_limit"
        self.last = r
        self.move = (kind, amt, th_deg if kind == "turn" else x_m)
        self.iters += 1
        logger.info(f"[arrive] 보정 동작 {self.iters}: {kind} {amt:+.3f}")
        return None

    def tick(self, now: float, th_deg: float, x_m: float, frame) -> tuple[float, float]:
        """매 틱. th_deg·x_m = 바퀴 실측 적분(°, m), frame() → (gray, depth_raw) 또는 None. (x.vel, theta.vel) 를 돌려준다."""
        if self.result is not None:
            return 0.0, 0.0
        if self.t_phase is None:
            self.t_phase = now
        if self.phase == "settle":
            if now - self.t_phase >= SETTLE_S:
                self.phase, self.t_phase, self.frames = "measure", now, []
            return 0.0, 0.0
        if self.phase == "measure":
            fr = frame()
            if fr is not None:
                self.frames.append(fr)
            if len(self.frames) >= N_FRAMES:
                self.result = self._decide(self._measure(self.frames[-1][0], [f[1] for f in self.frames]), th_deg, x_m)
                self.phase, self.t_phase = "move", now
            return 0.0, 0.0
        kind, amt, o0 = self.move
        sign = math.copysign(1.0, amt)
        gone = ((th_deg if kind == "turn" else x_m) - o0) * sign
        lead, speed = (LEAD_DEG, SPEED_DEG) if kind == "turn" else (LEAD_M, SPEED_M)
        lead = min(lead, abs(amt) / 2)  # 작은 각(1.6°)에서 리드를 다 빼면 바퀴 목표 0.4° — 유격 안에서 바퀴만 돌고 몸체는 안 돈다(10/29 17:01)
        if gone >= abs(amt) - lead or now - self.t_phase > abs(amt) / speed + 5.0:  # 뒤는 베이스가 안 움직일 때의 시간 상한
            self.phase, self.t_phase = "settle", now
            return 0.0, 0.0
        return (0.0, sign * math.radians(speed)) if kind == "turn" else (sign * speed, 0.0)
