"""arrival_gate 검산 — 합성 틱(time·odom), 래퍼 배선(베이스 0 잠금·exit_early), 카메라 판정(10/28 PC2 실기 프레임).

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
    """n 틱을 일정 속도(m/s, rad/s)로. 처음 도착한 틱 번호(없으면 None)."""
    hit = None
    for i in range(n):
        if gate.tick(i * dt, x, th) and hit is None:
            hit = i
    return hit


def test_time():
    g = ag.Gate({"ARRIVE_GATE": "time", "ARRIVE_TIME_S": "1.0"})
    assert ticks(g, 40, 0.05, 0.0, 0.0) == 20 and g.fired[0] == "time"


def test_odom():
    import tempfile
    st = {"stats": {"theta_deg_meas": {"mean": 80.0, "std": 2.0}, "x_m_meas": {"mean": 1.6, "std": 0.1}}}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(st, f)
    env = {"ARRIVE_GATE": "odom", "ARRIVE_STATS": f.name}
    # 10°/s·0.2 m/s: θ 띠 아래 끝 78° 는 7.8 s, x 1.5 m 는 7.5 s → 7.8 s 에 판정, x 는 띠 안(1.56)
    g = ag.Gate(env)
    hit = ticks(g, 400, 0.05, 0.2, np.radians(10.0))
    assert hit is not None and abs(hit * 0.05 - 7.8) < 0.06 and g.fired[0] == "odom:theta안,x안", (hit, g.fired)
    # 회전이 먼저 띠를 지나쳐도(20°/s) x 가 들어오는 7.5 s 에 판정 — θ 는 「지남」 으로 기록
    g = ag.Gate(env)
    hit = ticks(g, 400, 0.05, 0.2, np.radians(20.0))
    assert abs(hit * 0.05 - 7.5) < 0.06 and g.fired[0] == "odom:theta지남,x안", (hit, g.fired)
    # 반대로 돌면 판정 안 나고 상한
    g = ag.Gate({**env, "ARRIVE_TIME_S": "5"})
    assert ticks(g, 200, 0.05, 0.2, np.radians(-10.0)) == 100 and g.fired[0] == "timeout"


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


def test_cam():
    run = Path.home() / "NAJY/lerobot_trossen/outputs/base_turn"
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
    for t in (test_time, test_odom, test_wiring, test_cam):
        t()
        print(f"{t.__name__} 통과")
