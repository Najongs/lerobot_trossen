"""arrival_gate 검산 — 합성 틱(time·odom·odom 축별 잠금·정지), 래퍼 배선(베이스 0 잠금·exit_early), 카메라 판정(10/28 PC2 실기 프레임).

  ./run.sh tests/test_gate.py
"""

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import arrival_gate as ag  # noqa: E402
from depth_yaw import K_PC2_HIGH  # noqa: E402


def ticks(gate, n, dt, x, th):
    """n 틱을 일정 속도(m/s, rad/s)로 — 잠긴 축은 0 (베이스가 명령대로 선다고 본다). 처음 도착한 틱 번호(없으면 None)."""
    hit = None
    for i in range(n):
        vx = 0.0 if "x" in gate.locked else (x(i * dt) if callable(x) else x)
        vt = 0.0 if "theta" in gate.locked else (th(i * dt) if callable(th) else th)
        if gate.tick(i * dt, vx, vt) and hit is None:
            hit = i
    return hit


def stats_env(**kw):
    st = {"stats": {"theta_deg_meas": {"mean": 80.0, "std": 2.0}, "x_m_meas": {"mean": 1.6, "std": 0.1}}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(st, f)
    return {"ARRIVE_GATE": "odom", "ARRIVE_STATS": f.name, **kw}


def test_time():
    g = ag.Gate({"ARRIVE_GATE": "time", "ARRIVE_TIME_S": "1.0"})
    assert ticks(g, 40, 0.05, 0.0, 0.0) == 20 and g.fired[0] == "time"


def test_odom():
    env = stats_env()
    # 10°/s·0.2 m/s: x 1.5 m 는 7.5 s 에 잠기고(멈춤), θ 78° 는 7.8 s → 7.8 s 에 판정. x 는 잠긴 1.5 m(띠 안)
    g = ag.Gate(env)
    hit = ticks(g, 400, 0.05, 0.2, np.radians(10.0))
    assert hit is not None and abs(hit * 0.05 - 7.8) < 0.06 and g.fired[0] == "odom:theta안,x안", (hit, g.fired)
    # 20°/s: θ 는 3.9 s 에 잠겨 78° 언저리에 선다 — 잠금 전이면 7.5 s 에 150° 였다
    g = ag.Gate(env)
    hit = ticks(g, 400, 0.05, 0.2, np.radians(20.0))
    assert abs(hit * 0.05 - 7.5) < 0.06 and g.fired[0] == "odom:theta안,x안" and g.th_deg < 80, (hit, g.fired, g.th_deg)
    # 반대로 돌면 판정 안 나고 상한
    g = ag.Gate({**env, "ARRIVE_TIME_S": "5"})
    assert ticks(g, 200, 0.05, 0.2, np.radians(-10.0)) == 100 and g.fired[0] == "timeout"


def test_odom_stall():
    """10/29 PC1 회차 모양: 제자리 회전(그동안 x ≈ −0.02 m/s) → 직진하다 1.42 m(띠 아래)에서 멈춤 → 정책이 다시 회전."""
    g = ag.Gate(stats_env())
    th = lambda t: np.radians(30.0) if t < 2.7 else np.radians(15.0)  # 잠금 뒤에도 회전 명령은 계속 나온다
    x = lambda t: -0.02 if t < 2.7 else (0.3 if t < 7.4 else 0.0)  # 7.4 s 에 멈춤: −0.054 + 0.3·4.7 ≈ 1.36 m
    hit = ticks(g, 400, 0.05, x, th)
    # θ 는 78° 에 잠겨도(≈2.6 s) 에피소드는 안 끝나고, x 가 멈추고 1 s 뒤(≈8.4 s) 끝 — x 는 「정지」
    assert hit is not None and abs(hit * 0.05 - 8.45) < 0.11 and g.fired[0] == "odom:theta안,x정지", (hit, g.fired)
    assert 78 <= g.th_deg < 80 and abs(g.x_m - 1.356) < 0.02, (g.th_deg, g.x_m)
    # 평균의 절반도 못 가고 멈추면 「정지」 로 안 본다 → 상한
    g = ag.Gate(stats_env(ARRIVE_TIME_S="10"))
    hit = ticks(g, 400, 0.05, lambda t: 0.3 if 2.7 <= t < 4.0 else 0.0, np.radians(30.0))
    assert hit == 200 and g.fired[0] == "timeout", (hit, g.fired)


def test_corrector():
    """합성 베이스(명령 지연 0.19 s · 회전 1.15 배 넘침)에서 회전만·둘 다 닫히는지, 측정 실패·나빠짐 정지."""
    from rack_correct import RackCorrector
    dt = 1 / 21

    def run(est, pose, yaw_only=False, ratio=1.15, n=2000):
        c = RackCorrector(None, 1.0, 0.02, 5, estimator=est, yaw_only=yaw_only)
        th = x = 0.0
        cmds = [(0.0, 0.0)] * 4  # 4 틱 ≈ 0.19 s 지연
        for i in range(n):
            xv, tv = c.tick(i * dt, th, x, lambda: (np.zeros((2, 2), np.uint8), np.ones((2, 2), np.uint16)))
            cmds.append((xv, tv))
            xv, tv = cmds.pop(0)
            th += np.degrees(tv) * dt * ratio
            x += xv * dt
            pose[0] -= np.degrees(tv) * dt * ratio  # 베이스가 왼쪽으로 돌면 남은 yaw 잔차가 준다
            pose[1] -= xv * dt
            if c.result:
                break
        return c, pose

    true = lambda p: (lambda g, d: {"ok": True, "yaw_deg": p[0], "fwd_m": p[1], "left_m": 0.0})  # noqa: E731
    p = [4.6, -0.12]
    c, p = run(true(p), p, yaw_only=True)
    assert c.result == "converged" and abs(p[0]) <= 1.0 and abs(p[1] + 0.12) < 1e-9 and c.iters <= 3, (c.result, p, c.iters)
    p = [-13.7, 0.09]
    c, p = run(true(p), p)
    assert c.result == "converged" and abs(p[0]) <= 1.0 and abs(p[1]) <= 0.02, (c.result, p, c.iters)
    c, _ = run(lambda g, d: {"ok": False, "why": "랙 없음"}, [0.0, 0.0])
    assert c.result == "measure_failed"
    worse = iter([4.0, -5.0])
    c, _ = run(lambda g, d: {"ok": True, "yaw_deg": next(worse), "fwd_m": 0.0, "left_m": 0.0}, [0.0, 0.0], yaw_only=True)
    assert c.result == "diverged" and c.iters == 1, (c.result, c.iters)
    stuck = iter([3.2, 3.8, 0.3])  # 안 움직이고 잡음만 — 다시 돈다 (10/29 1709 회차)
    c, _ = run(lambda g, d: {"ok": True, "yaw_deg": next(stuck), "fwd_m": 0.0, "left_m": 0.0}, [0.0, 0.0], yaw_only=True)
    assert c.result == "converged" and c.iters == 2, (c.result, c.iters)


def test_wiring():
    g = ag.Gate({"ARRIVE_GATE": "time", "ARRIVE_TIME_S": "0.1"})
    sent = []

    class Robot:
        def send_action(self, action):
            sent.append(action)
            return action

    vel = {"x.vel": 0.1, "theta.vel": 0.2}
    send = ag.wrap_send_action(Robot.send_action, g, vel)
    events = {"exit_early": False}

    def loop(robot, events, policy=None):
        for _ in range(5):
            send(robot, {"x.vel": 0.3, "theta.vel": 0.4, "left_joint_0.pos": 1.0})
        return events

    wrapped = ag.wrap_record_loop(loop, g)
    wrapped(Robot(), events=events, policy=None)  # 리셋 구간: 판정 안 함
    assert all(a["x.vel"] == 0.3 for a in sent) and not events["exit_early"]
    sent.clear()
    orig = ag.time.perf_counter
    clock = iter(np.arange(0, 1, 0.05))
    ag.time.perf_counter = lambda: float(next(clock))
    try:
        wrapped(Robot(), events=events, policy=object())
    finally:
        ag.time.perf_counter = orig
    assert [a["x.vel"] for a in sent] == [0.3, 0.3, 0.0, 0.0, 0.0], [a["x.vel"] for a in sent]  # t=0.1 틱부터 잠금
    assert all(a["left_joint_0.pos"] == 1.0 for a in sent) and events["exit_early"]  # 팔 그대로, 에피소드 끝
    # odom 축별 잠금: θ 만 띠에 들면 θ 명령만 0, x 는 정책 그대로, 에피소드는 계속
    g = ag.Gate(stats_env())
    g.active, g.events = True, {"exit_early": False}
    g.locked.add("theta")
    out = ag.wrap_send_action(Robot.send_action, g, {"x.vel": 0.1, "theta.vel": 0.0})(Robot(), {"x.vel": 0.3, "theta.vel": 0.4})
    assert out == {"x.vel": 0.3, "theta.vel": 0.0} and not g.events["exit_early"], out


def test_cam():
    run = Path(__file__).resolve().parents[2] / "outputs/base_turn"
    cases = [("20261028_145759", -28.81), ("20261028_145908", -14.99), ("20261028_145933", -9.86)]
    if not run.is_dir():
        print("  cam: 건너뜀 (10/28 프레임 없음)")
        return
    for name, done in cases:
        p = run / name
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            cv2.imwrite(str(td / "ref_gray.png"), cv2.imread(str(p / "first_color.png"), cv2.IMREAD_GRAYSCALE))
            np.save(td / "ref_depth_m.npy", np.load(p / "first_depth_m.npy"))
            (td / "meta.json").write_text(json.dumps({"K": list(K_PC2_HIGH), "pc": "pc2"}))
            est = ag.CamEstimator(td)
            cur = cv2.cvtColor(cv2.imread(str(p / "turn0_color.png"), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2RGB)
            r = est(cur)
        print(f"  cam {name}: 돈 양 {done:+.2f}° · 판정용 yaw {r.get('yaw_deg', float('nan')):+.2f}° · "
              f"앞 {r.get('fwd_m', float('nan')):+.3f} 옆 {r.get('left_m', float('nan')):+.3f} m · 인라이어 {r.get('inliers')}")
        assert r["ok"] and abs(r["yaw_deg"] - done) < 1.0, name  # 지금 카메라가 기준보다 done 만큼 돌아 있다


if __name__ == "__main__":
    for t in (test_time, test_odom, test_odom_stall, test_corrector, test_wiring, test_cam):
        t()
        print(f"{t.__name__} 통과")
