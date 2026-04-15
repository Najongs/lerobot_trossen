"""Interactive teleop test with joystick/keyboard on a dummy qpos.

Run: uv run python tests/test_teleop.py
"""

import time

import numpy as np
from icecream import ic

from trossen_ai_sim.teleop.teleop_mobile import MobileTeleopController
from trossen_ai_sim.core.constants import MB_MUJOCO_QPOS_LEFT_FULL, MB_MUJOCO_QPOS_RIGHT_FULL

DT = 0.002


def main():
    teleop = MobileTeleopController()

    try:
        teleop.init()

        # Dummy qpos matching freejoint model layout (33 values):
        #   [0:7]  freejoint (xyz + quat), [7:9] drive wheels, [9:17] casters,
        #   [17:25] left arm(6) + carriages(2), [25:33] right arm(6) + carriages(2)
        qpos = np.zeros(33)
        qpos[MB_MUJOCO_QPOS_LEFT_FULL] = [
            0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.02, -0.02]
        qpos[MB_MUJOCO_QPOS_RIGHT_FULL] = [
            0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.02, -0.02]

        teleop.init_from_qpos(qpos)

        print("Teleop test running. Focus the pygame window.")
        print("  Arrow keys: base velocity")
        print("  Joystick: arm IK")
        print("  ESC / Ctrl+C: quit\n")

        while True:
            step_start = time.time()
            # ic(step_start)

            if not teleop.update(qpos, DT):
                break

            action = teleop.action
            # print(
            #     f"\rBase:[{action[0]:+.3f},{action[1]:+.3f}] "
            #     f"L_arm:[{action[2]:+.2f},{action[3]:+.2f},{action[4]:+.2f},"
            #     f"{action[5]:+.2f},{action[6]:+.2f},{action[7]:+.2f}] "
            #     f"L_grip:{action[8]:.3f} "
            #     f"R_arm:[{action[9]:+.2f},{action[10]:+.2f},{action[11]:+.2f},"
            #     f"{action[12]:+.2f},{action[13]:+.2f},{action[14]:+.2f}] "
            #     f"R_grip:{action[15]:.3f}",
            #     end="", flush=True,
            # )

            tl = teleop.twist_left
            tr = teleop.twist_right
            # ic(tl)
            # ic(tr)
            # print(
            #     f"\rL_tw:[{tl[0]:+.2f},{tl[1]:+.2f},{tl[2]:+.2f},"
            #     f"{tl[3]:+.2f},{tl[4]:+.2f},{tl[5]:+.2f}] "
            #     f"R_tw:[{tr[0]:+.2f},{tr[1]:+.2f},{tr[2]:+.2f},"
            #     f"{tr[3]:+.2f},{tr[4]:+.2f},{tr[5]:+.2f}] "
            #     f"Grip L:{'C' if action[8] < 0.03 else 'O'} "
            #     f"R:{'C' if action[15] < 0.03 else 'O'}",
            #     end="", flush=True,
            # )

            elapsed = time.time() - step_start
            # ic(elapsed)
            sleep_time = DT - elapsed
            # ic(sleep_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nDone.")

    finally:
        teleop.cleanup()


if __name__ == "__main__":
    main()
