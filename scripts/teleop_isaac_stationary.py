#!/usr/bin/env python3
"""Run Isaac Sim teleop for Stationary AI: joystick (arms) with Isaac viewport.

IMPORTANT: SimulationApp must be created before any other isaacsim imports.

Usage:
    uv run scripts/teleop_isaac_stationary.py
    # uv run scripts/teleop_isaac.py tasks=mobile_transfer_cube record.enabled=true
"""


# TODO: integrate with mobile platform

# fmt: off
# ! SimulationApp MUST be created first
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# * Now safe to import everything else
import math 
import signal  # noqa: E402
import time 
from pathlib import Path

import hydra 
import numpy as np 
from omegaconf import DictConfig

from trossen_ai_sim.core.constants import (
    ASSETS_DIR,
    MB_ACTION_DIM,
    MB_JOINT_NAMES,
    MB_CAMERA_NAMES,
    ST_ACTION_DIM,
    ST_JOINT_NAMES,
    ST_CAMERA_NAMES,
    CAMERA_FPS,
)
# fmt: on


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    robot_type = cfg.tasks.robot
    task_name = Path(cfg.tasks.xml).stem

    if robot_type == "mobile":
        from trossen_ai_sim.sim.isaac_mobile import IsaacMobileAI  # noqa: E402
        from trossen_ai_sim.teleop.teleop_mobile import MobileTeleopController  # noqa: E402
        sim = IsaacMobileAI(simulation_app)
        teleop = MobileTeleopController()

        action_dim = MB_ACTION_DIM
        camera_names = MB_CAMERA_NAMES
        joint_names = MB_JOINT_NAMES

    elif robot_type == "stationary":
        from trossen_ai_sim.sim.isaac_stationary import IsaacStationaryAI  # noqa: E402
        from trossen_ai_sim.teleop.teleop_stationary import StationaryTeleopController  # noqa: E402
        sim = IsaacStationaryAI(
            simulation_app, usd_path=str(ASSETS_DIR / cfg.tasks.usd))

        teleop = StationaryTeleopController()
        action_dim = ST_ACTION_DIM
        camera_names = ST_CAMERA_NAMES
        joint_names = ST_JOINT_NAMES
    else:
        raise ValueError(
            f"Unknown robot type: '{robot_type}'. Choose 'mobile' or 'stationary'.")

    sim.load_keyframe("home")

    teleop.init()
    teleop.init_from_qpos(sim.qpos)

    print("Teleop ready. Focus the pygame window.")
    print("  Joystick:   arm control")
    print("  ESC:        quit")

    stop_requested = False

    def _signal_handler(signum, frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        print("\nStopping... (press Ctrl+C again to force quit)")

    signal.signal(signal.SIGINT, _signal_handler)

    try:
        while simulation_app.is_running() and not stop_requested:
            if not teleop.update(sim.qpos, sim.dt):
                break

            sim.set_action(teleop.action)
            sim.step()

    finally:
        teleop.cleanup()
        simulation_app.close()


if __name__ == "__main__":
    main()
