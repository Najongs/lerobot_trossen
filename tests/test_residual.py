"""residual() 부호·배관 검산 — 10/28 PC2 base_turn 실기 런의 저장 프레임으로.

turn 런은 first(출발) → turn0(도착) 를 돌았다. 도착 자리를 「현재」, 출발 프레임을 「기준」 으로 주면
잔차 yaw 는 그 런이 실제로 돈 양(final_yaw, 정착 VO)의 반대여야 한다. 같은 VO 라 정밀도 검증은 아니다.

  ~/NAJY/lerobot_trossen/.venv/bin/python tests/test_residual.py [base_turn 출력 폴더]
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from arrive import residual  # noqa: E402
from depth_yaw import K_PC2_HIGH  # noqa: E402

RUNS = ["20261028_145759", "20261028_145855", "20261028_145908", "20261028_145921", "20261028_145933"]


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path.home() / "NAJY/lerobot_trossen/outputs/base_turn")
    if not root.is_dir():
        print(f"건너뜀: {root} 없음")
        return
    for run in RUNS:
        p = root / run
        done = json.loads((p / "report.json").read_text())["results"][0]["final_yaw"]
        g = lambda k: cv2.imread(str(p / f"{k}_color.png"), cv2.IMREAD_GRAYSCALE)  # noqa: E731
        r = residual(g("turn0"), np.load(p / "turn0_depth_m.npy"), g("first"), np.load(p / "first_depth_m.npy"), K_PC2_HIGH)
        print(f"{run}: 돈 양 {done:+.2f}° · 잔차 {r.get('yaw_deg', float('nan')):+.2f}° (역 {r.get('yaw_rev_deg', float('nan')):+.2f}) "
              f"· 앞 {r.get('fwd_m', float('nan')):+.3f} m · ok {r['ok']}")
        assert r["ok"], run
        assert abs(r["yaw_deg"] + done) < 0.7, run
        assert abs(r["fwd_m"]) < 0.05, run  # 제자리 회전이라 카메라 이동은 회전 중심 오프셋만큼
    # 직진: base_drive 런은 +0.2 m(drive0) → −0.2 m(drive1, 출발 자리)를 갔다. 출발 자리에서 drive0 를 기준으로 주면 앞 +0.2 m
    droot = root.parent / "base_drive"
    for run in ["20261028_121433", "20261028_121709", "20261028_122007"]:
        p = droot / run
        if not p.is_dir():
            continue
        back = json.loads((p / "report.json").read_text())["results"][1]["odom_fwd_m"]
        g = lambda k: cv2.imread(str(p / f"{k}_color.png"), cv2.IMREAD_GRAYSCALE)  # noqa: E731
        r = residual(g("drive1"), np.load(p / "drive1_depth_m.npy"), g("drive0"), np.load(p / "drive0_depth_m.npy"), K_PC2_HIGH)
        print(f"{run}: 되돌아온 양(오도) {back:+.3f} m · 잔차 앞 {r.get('fwd_m', float('nan')):+.3f} m · yaw {r.get('yaw_deg', float('nan')):+.2f}° · ok {r['ok']}")
        assert r["ok"], run
        assert abs(r["fwd_m"] + back) < 0.03, run
    print("통과")


if __name__ == "__main__":
    main()
