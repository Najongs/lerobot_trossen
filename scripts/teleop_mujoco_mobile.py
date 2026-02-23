#!/usr/bin/env python3
"""Run MuJoCo teleop: keyboard (base) + joystick (arms) with viewer."""

import time

import mujoco.viewer

from trossen_ai_sim.core.constants import CTRL_DT
from trossen_ai_sim.sim.mujoco_mobile import MobileAISim
from trossen_ai_sim.teleop.teleop_mobile import TeleopController


def main():
    sim = MobileAISim()
    sim.load_keyframe("home")

    # Verify camera rendering
    images = sim.render_cameras()
    for name, img in images.items():
        print(f"  Camera '{name}': {img.shape}")

    # Initialize teleop
    teleop = TeleopController()
    teleop.init()
    teleop.init_from_qpos(sim.qpos)

    print("Teleop ready. Focus the pygame window.")
    print("  Arrow keys: base control")
    print("  Joystick:   arm control")
    print("  ESC:        quit")

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        try:
            while viewer.is_running():
                step_start = time.time()

                # Teleop: read inputs -> IK -> action
                if not teleop.update(sim.qpos, CTRL_DT):
                    break

                # Sim: action -> ctrl -> physics -> observation
                sim.set_action(teleop.action)
                sim.step()

                viewer.sync()

                # Real-time sync
                elapsed = time.time() - step_start
                sleep_time = CTRL_DT - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        finally:
            teleop.cleanup()


if __name__ == "__main__":
    main()
