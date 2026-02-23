#!/usr/bin/env python3
"""Run MuJoCo teleop: keyboard (base) + joystick (arms) with viewer."""

import math
import time

from icecream import ic

import mujoco
import mujoco.viewer
import numpy as np

from trossen_ai_sim.sim.mujoco_mobile import MobileAISim
from trossen_ai_sim.teleop.teleop_mobile import TeleopController


def main():
    # Initialize simulator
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

    base_body_id = mujoco.mj_name2id(
        sim.model, mujoco.mjtObj.mjOBJ_BODY, "mobile_base")

    with mujoco.viewer.launch_passive(
        sim.model, sim.data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        # Camera: FREE mode following mobile_base
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.distance = 1.8
        viewer.cam.elevation = -35.0

        try:
            wall_start = time.time()
            sim_time = 0.0

            while viewer.is_running():
                # Teleop: read inputs -> IK -> action
                if not teleop.update(sim.qpos, sim.dt):
                    break

                # Sim: action -> ctrl -> physics -> observation
                sim.set_action(teleop.action)
                sim.step()
                sim_time += sim.dt
                # ic(sim_time)

                # Update camera to follow base
                base_pos = sim.data.xpos[base_body_id]
                base_yaw = sim.qpos[2]
                viewer.cam.lookat[0] = base_pos[0]
                viewer.cam.lookat[1] = base_pos[1]
                viewer.cam.lookat[2] = base_pos[2] + 1.0
                viewer.cam.azimuth = math.degrees(base_yaw)

                viewer.sync()

                # Real-time sync: sleep until wall-clock catches up to sim time
                wall_elapsed = time.time() - wall_start
                sleep_time = sim_time - wall_elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        finally:
            teleop.cleanup()


if __name__ == "__main__":
    main()
