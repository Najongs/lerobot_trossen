"""정책 구간 도착 판정 — lerobot-record 안에서 정책이 베이스를 모는 동안 「도착」을 정해 에피소드를 끝낸다.

개방루프 정책(ACT)은 도착 개념이 없다: PC1 10/20 #76 9 회는 스스로 멈춘 회차 0, 도착 뒤에도 새 청크가
+9~29° 를 더 돌았다(lerobot_trossen exp/18_eval_najy_20261020/RESULT.md §4). 그래서 보정 층의 첫 단계가 「언제 정책을 끊나」다.

ARRIVE_GATE (빈 값 = 끔, 설치 안 함)
  time  정책 구간 ARRIVE_TIME_S 초에 끝 — 정책 단독 기준선. 끝나는 시점만 회차마다 같게 한다
  odom  베이스 실측 속도(get_vel, mobileai._latest_base_velocity) 적분이 시연 끝점 「언저리」에 들면 끝.
        언저리 = 평균 ± ARRIVE_BAND_SIGMA(기본 1)·표준편차, 회전·전진 따로 — ARRIVE_STATS(demo_endpoints.py --json 의 *_meas).
        출발 자리가 흔들려 시연 끝점도 퍼져 있으므로(task01 100 ep: 78.7 ± 2.3° · 1.62 ± 0.10 m 실측 환산) 한 점이 아니라 띠로 본다.
        적분은 이동 중 한 방향으로 늘므로 「띠에 들어옴」 = 아래 끝(평균 − 폭)을 넘음. 축마다 따로: 들어온 축은 그 틱부터 그 축 명령만 0(잠금),
        나머지 축은 정책이 계속 몬다. 끝 = 모든 축이 잠금 또는 정지(평균의 STALL_MIN_FRAC 이상 간 뒤 STALL_S 동안 |속도| < STALL_VEL).
        PC1 10/29 #76: θ 는 3 s 에 띠에 드는데 x 가 1.43 m(띠 아래)에서 멈추고 그 뒤 θ 만 117° 까지 더 돌았다 — 두 축 동시 조건으로는 못 끊는다.
        판정 때 축마다 안·지남·정지를 기록한다.
  cam   cam_high RGB 를 ARRIVE_REF(arrive.py teach 폴더, depth 있음) 와 PnP 로 비교해
        |yaw| ≤ ARRIVE_TOL_DEG 이고 수평 거리 ≤ ARRIVE_TOL_M 이면 끝 — 「보정이 잡을 수 있는 범위에 들어옴」
모든 모드에 ARRIVE_TIME_S(기본 30) 가 상한으로 걸린다(이유 timeout).
도착하면 그 틱부터 베이스 명령을 0 으로 잠그고(팔은 그대로) events["exit_early"] 로 에피소드를 끝낸다.
ARRIVE_CORRECT=rack(회전+직진) · yaw(회전만) 이면 끝내지 않고 같은 루프에서 베이스만 rack_correct.RackCorrector 에 넘긴다(cam_high depth 필요 — run_policy.sh 가
use_depth 를 켠다): 랙 기준 잔차를 재고 회전·직진으로 닫은 뒤 에피소드를 끝낸다. ARRIVE_REF(teach 폴더)·TOL_DEG(1)·TOL_M(0.02)·MAX_ITERS(5).
ARRIVE_LOG=<csv> 틱마다 시각·실측 적분·카메라 잔차·판정을 쓴다.
"""

import csv
import logging
import math
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger("arrival_gate")
MODES = ("", "time", "odom", "cam")
AXES = {"theta": "theta.vel", "x": "x.vel"}
# odom 정지: 회전 중 x 가 ≈−0.02 m/s 로 0 근처라 「아직 안 감」과 구분하려고 평균의 절반 이상 간 뒤에만 센다
STALL_S, STALL_MIN_FRAC, STALL_VEL = 1.0, 0.5, {"theta": 3.0, "x": 0.02}  # s · 평균 대비 · °/s, m/s


def _f(env, k, default=None):
    v = env.get(k, "")
    if v == "":
        if default is None:
            raise ValueError(f"{k} 가 필요하다 (ARRIVE_GATE={env.get('ARRIVE_GATE')})")
        return default
    return float(v)


class CamEstimator:
    """기준(teach: gray + depth + K) 대비 현재 RGB 의 자세 — depth 는 기준 쪽에만 있으면 된다."""

    def __init__(self, ref_dir: Path, min_inliers: int = 30):
        import json

        import cv2

        from depth_yaw import pose_vs_ref
        self._pose_vs_ref, self._cv2 = pose_vs_ref, cv2
        self.ref_g = cv2.imread(str(ref_dir / "ref_gray.png"), cv2.IMREAD_GRAYSCALE)
        if self.ref_g is None:
            raise FileNotFoundError(f"기준이 없다: {ref_dir} — arrive.py teach 먼저")
        self.ref_d = np.load(ref_dir / "ref_depth_m.npy")
        meta = json.loads((ref_dir / "meta.json").read_text())
        self.K, self.pc = tuple(meta["K"]), meta["pc"]
        from base_drive import DEPTH_SCALE
        self.scale = DEPTH_SCALE.get(self.pc, 1.0)
        self.min_inliers = min_inliers

    def __call__(self, rgb: np.ndarray) -> dict:
        g = self._cv2.cvtColor(rgb, self._cv2.COLOR_RGB2GRAY)
        if g.shape != self.ref_g.shape:
            return {"ok": False, "why": f"해상도 {g.shape} ≠ 기준 {self.ref_g.shape}"}
        # pose_vs_ref(2D 기준, 3D 현재) 를 뒤집어 쓴다: 2D = 지금 영상, 3D = 기준. 돌려주는 값은 「지금 카메라」 의 기준 대비 자세
        r = self._pose_vs_ref(g, self.ref_g, self.ref_d, self.K)
        if r["yaw_deg"] is None or r["inliers"] < self.min_inliers:
            return {"ok": False, "inliers": r["inliers"]}
        return {"ok": True, "yaw_deg": r["yaw_deg"], "fwd_m": r["fwd_m"] * self.scale,
                "left_m": r["left_m"] * self.scale, "inliers": r["inliers"]}


class Gate:
    def __init__(self, env=os.environ, estimator=None):
        self.mode = env.get("ARRIVE_GATE", "").strip()
        if self.mode not in MODES:
            raise ValueError(f"ARRIVE_GATE 는 {MODES[1:]} 또는 빈 값")
        self.time_s = _f(env, "ARRIVE_TIME_S", 30.0)
        if self.mode == "odom":
            import json
            st = json.loads(Path(env["ARRIVE_STATS"]).read_text())["stats"]
            k = _f(env, "ARRIVE_BAND_SIGMA", 1.0)
            # (평균, 폭) — 부호는 평균의 부호(task01 은 둘 다 +)
            self.band = {"theta": (st["theta_deg_meas"]["mean"], k * st["theta_deg_meas"]["std"]),
                         "x": (st["x_m_meas"]["mean"], k * st["x_m_meas"]["std"])}
        if self.mode == "cam":
            self.tol_deg, self.tol_m = _f(env, "ARRIVE_TOL_DEG", 10.0), _f(env, "ARRIVE_TOL_M", 0.2)
            self.period = _f(env, "ARRIVE_CAM_PERIOD_S", 0.5)
            self.estimator = estimator or CamEstimator(Path(env["ARRIVE_REF"]))
        self.correct = env.get("ARRIVE_CORRECT", "").strip()
        if self.correct:
            if self.correct not in ("rack", "yaw"):
                raise ValueError("ARRIVE_CORRECT 는 rack · yaw 또는 빈 값")
            from base_drive import DEPTH_SCALE
            from rack_correct import RackCorrector
            self.corrector = RackCorrector(Path(env["ARRIVE_REF"]), _f(env, "ARRIVE_TOL_DEG", 1.0), _f(env, "ARRIVE_TOL_M", 0.02),
                                           int(_f(env, "ARRIVE_MAX_ITERS", 5)), depth_scale=DEPTH_SCALE.get(env.get("TROSSEN_PC", "pc1"), 1.0),
                                           yaw_only=self.correct == "yaw")
        else:
            self.corrector = None
        self._cam_scale = None  # (depth 원시값 → m 배율) — 첫 프레임에서 카메라로부터
        self.log_path = env.get("ARRIVE_LOG", "")
        self.events = self.csv = None  # record_loop 래퍼가 에피소드마다 채운다
        self._lock = threading.Lock()
        self.active = False
        self.reset()

    def reset(self):
        with self._lock:
            self.t0 = self.t_last = None
            self.th_deg = self.x_m = 0.0
            self.fired = None  # (이유, 정책 구간 시각 s)
            self.locked = set()  # odom: 띠에 든 축 — 그 축 명령만 0
            self.still = {a: 0.0 for a in AXES}  # odom: 축마다 |속도| < STALL_VEL 이 이어진 시간 s
            self.cam = None    # 마지막 카메라 판정 (dict, 측정한 프레임의 정책 구간 시각)
            self.frame = None  # (정책 구간 시각, RGB) — 워커가 가져간다
            if self.corrector:
                self.corrector.reset()

    def tick(self, now: float, meas_x: float, meas_th: float) -> bool:
        """send_action 마다 한 번 (정책 구간만). meas_* = 이 틱 시작에 읽은 실측 속도 (m/s, rad/s). True = 베이스 잠금."""
        with self._lock:
            if self.t0 is None:
                self.t0 = self.t_last = now
            dt = now - self.t_last
            self.t_last = now
            self.th_deg += math.degrees(meas_th) * dt
            self.x_m += meas_x * dt
            t = now - self.t0
            if self.fired is None:
                why = None
                if t >= self.time_s:
                    why = "time" if self.mode == "time" else "timeout"
                elif self.mode == "odom":
                    pos = {"theta": self.th_deg, "x": self.x_m}
                    vel = {"theta": math.degrees(meas_th), "x": meas_x}
                    rel = {a: pos[a] * math.copysign(1, m) - abs(m) for a, (m, _) in self.band.items()}  # 평균까지 남은(−)·지난(+) 양
                    state = {}
                    for a, (m, b) in self.band.items():
                        if a not in self.locked and rel[a] >= -b:
                            self.locked.add(a)
                            logger.info(f"[arrive] {a} 잠금 · t={t:.2f}s · 실측 θ {self.th_deg:+.1f}° x {self.x_m:+.3f} m")
                        self.still[a] = self.still[a] + dt if abs(vel[a]) < STALL_VEL[a] else 0.0
                        if a in self.locked:
                            state[a] = "안" if rel[a] <= b else "지남"
                        elif self.still[a] >= STALL_S and pos[a] * math.copysign(1, m) >= STALL_MIN_FRAC * abs(m):
                            state[a] = "정지"
                    if self.locked and len(state) == len(self.band):
                        why = "odom:" + ",".join(f"{a}{state[a]}" for a in self.band)
                elif self.mode == "cam" and self.cam is not None and self.cam[0].get("ok"):
                    c = self.cam[0]
                    if abs(c["yaw_deg"]) <= self.tol_deg and math.hypot(c["fwd_m"], c["left_m"]) <= self.tol_m:
                        why = "cam"
                if why:
                    self.fired = (why, t)
                    logger.info(f"[arrive] 도착 판정 {why} · t={t:.2f}s · 실측 θ {self.th_deg:+.1f}° x {self.x_m:+.3f} m · cam {self.cam}")
            return self.fired is not None

    def row(self) -> list:
        c = self.cam[0] if self.cam else {}
        return [round(self.t_last - self.t0, 3), round(self.th_deg, 3), round(self.x_m, 4),
                c.get("yaw_deg"), c.get("fwd_m"), c.get("left_m"), c.get("inliers"),
                None if not self.cam else round(self.cam[1], 3), self.fired[0] if self.fired else "",
                "+".join(sorted(self.locked)), (self.corrector.result or self.corrector.phase) if self.corrector and self.fired else ""]

    def grab(self, robot):
        """cam_high 의 최신 (gray, depth 원시값) — 보정 측정용. depth 스트림이 꺼져 있으면 None."""
        cam = robot.cameras.get("cam_high")
        if cam is None or not getattr(cam, "use_depth", False):
            return None
        if self._cam_scale is None:
            self._cam_scale = cam.rs_profile.get_device().first_depth_sensor().get_depth_scale()
            self.corrector.depth_scale *= self._cam_scale
        with cam.frame_lock:
            color, depth = cam.latest_color_frame, cam.latest_depth_frame
        if color is None or depth is None:
            return None
        import cv2
        return cv2.cvtColor(color, cv2.COLOR_RGB2GRAY), depth.copy()

    def offer_frame(self, now: float, rgb):
        if self.mode == "cam" and self.active and self.t0 is not None:
            with self._lock:
                self.frame = (now - self.t0, rgb)

    def cam_worker(self, stop: threading.Event):
        while not stop.wait(self.period):
            with self._lock:
                fr, self.frame = self.frame, None
            if fr is None or self.fired is not None:
                continue
            try:
                res = self.estimator(fr[1])
            except Exception as e:  # 판정 실패가 정책 루프를 죽이지 않게 — 시간 상한이 남는다
                res = {"ok": False, "why": repr(e)}
            with self._lock:
                self.cam = (res, fr[0])


CSV_HEADER = ["t_s", "meas_theta_deg", "meas_x_m", "cam_yaw_deg", "cam_fwd_m", "cam_left_m", "cam_inliers", "cam_frame_t_s", "fired", "locked", "correct"]


def wrap_record_loop(original, gate: Gate):
    """정책이 있는 record_loop 호출(에피소드) 동안만 판정을 켜고, 도착하면 그 호출의 events 로 끝낸다."""

    def record_loop(*args, **kwargs):
        if kwargs.get("policy") is None:
            return original(*args, **kwargs)
        gate.reset()
        gate.events = kwargs.get("events", args[1] if len(args) > 1 else None)
        gate.active = True
        stop = threading.Event()
        worker = threading.Thread(target=gate.cam_worker, args=(stop,), daemon=True) if gate.mode == "cam" else None
        f = open(gate.log_path, "a", newline="") if gate.log_path else None
        gate.csv = csv.writer(f) if f else None
        if f and f.tell() == 0:
            gate.csv.writerow(CSV_HEADER)
        if worker:
            worker.start()
        try:
            return original(*args, **kwargs)
        finally:
            gate.active = False
            stop.set()
            if f:
                f.close()
            gate.csv = None
            logger.info(f"[arrive] 정책 구간 끝 · 판정 {gate.fired or '없음'} · 실측 θ {gate.th_deg:+.1f}° x {gate.x_m:+.3f} m"
                        + (f" · 보정 {gate.corrector.result or gate.corrector.phase} · 동작 {gate.corrector.iters} 회 · 측정 {gate.corrector.log}" if gate.corrector else ""))

    return record_loop


def wrap_get_observation(original, gate: Gate):
    def get_observation(self):
        obs = original(self)
        if gate.active and "cam_high" in obs:
            gate.offer_frame(time.perf_counter(), obs["cam_high"])
        return obs

    return get_observation


def wrap_send_action(original, gate: Gate, latest_vel: dict):
    def send_action(self, action):
        if gate.active:
            now = time.perf_counter()
            fired = gate.tick(now, latest_vel["x.vel"], latest_vel["theta.vel"])
            if fired and gate.corrector and gate.corrector.result is None:  # 베이스만 보정기로, 팔은 정책 그대로
                xv, tv = gate.corrector.tick(now, gate.th_deg, gate.x_m, lambda: gate.grab(self))
                action = {**action, "x.vel": xv, "theta.vel": tv}
            else:
                zero = AXES if fired else gate.locked
                if zero:
                    action = {**action, **{AXES[a]: 0.0 for a in zero}}
                if fired and gate.events is not None:
                    gate.events["exit_early"] = True
            if gate.csv:
                gate.csv.writerow(gate.row())
        return original(self, action)

    return send_action


def install(env=os.environ) -> Gate | None:
    """lerobot_robot_trossen 을 먼저 import 한 뒤 부른다 (그쪽 record_loop 패치 위에 감싼다)."""
    gate = Gate(env)
    if not gate.mode:
        print("[arrive] ARRIVE_GATE 비어 있음 — 판정 없이 lerobot-record 그대로", file=sys.stderr)
        return None
    from lerobot.scripts import lerobot_record
    from lerobot_robot_trossen import mobileai
    lerobot_record.record_loop = wrap_record_loop(lerobot_record.record_loop, gate)
    mobileai.MobileAIRobot.get_observation = wrap_get_observation(mobileai.MobileAIRobot.get_observation, gate)
    mobileai.MobileAIRobot.send_action = wrap_send_action(mobileai.MobileAIRobot.send_action, gate, mobileai._latest_base_velocity)
    print(f"[arrive] 판정 설치: {gate.mode} · 상한 {gate.time_s}s"
          + (f" · 언저리 θ {gate.band['theta'][0]:.1f}±{gate.band['theta'][1]:.1f}° x {gate.band['x'][0]:.3f}±{gate.band['x'][1]:.3f} m · 축별 잠금·정지 {STALL_S}s" if gate.mode == "odom" else "")
          + (f" · 허용 {gate.tol_deg}° {gate.tol_m} m · {gate.period}s 마다" if gate.mode == "cam" else "")
          + (f" · 도착 뒤 랙 보정{' 회전만' if gate.corrector.yaw_only else ''} (허용 {gate.corrector.tol_deg}° {gate.corrector.tol_m} m · 최대 {gate.corrector.max_iters} 회)" if gate.corrector else ""), file=sys.stderr)
    return gate
