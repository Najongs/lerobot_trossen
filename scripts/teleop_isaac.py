#!/usr/bin/env python3
"""Unified Isaac Sim teleop for Mobile AI and Stationary AI platforms.

IMPORTANT: SimulationApp must be created before any other isaacsim imports.

Usage:
    # Stationary AI (default)
    uv run scripts/teleop_isaac.py
    uv run scripts/teleop_isaac.py record.enabled=true

    # Mobile AI
    uv run scripts/teleop_isaac.py tasks=mobile_transfer_cube
    uv run scripts/teleop_isaac.py tasks=mobile_transfer_cube record.enabled=true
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

import cv2 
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

VIEWPORT_SCALE = 0.5

cv2.namedWindow("Cameras", cv2.WINDOW_AUTOSIZE)
cv2.moveWindow("Cameras", 0, 0)


def _show_cameras_horizontal(images: dict[str, np.ndarray], scale: float) -> None:
    """Stack images horizontally (Mobile AI: 3 cameras)."""
    frames = []
    for name, img in images.items():
        h, w = img.shape[:2]
        small = cv2.resize(img, (int(w * scale), int(h * scale)))
        cv2.putText(small, name, (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        frames.append(small)
    cv2.imshow("Cameras", cv2.cvtColor(np.hstack(frames), cv2.COLOR_RGB2BGR))
    cv2.waitKey(1)


def _show_cameras_grid(images: dict[str, np.ndarray], scale: float) -> None:
    """Stack images in 2x2 grid (Stationary AI: 4 cameras)."""
    frames = []
    for name, img in images.items():
        h, w = img.shape[:2]
        small = cv2.resize(img, (int(w * scale), int(h * scale)))
        cv2.putText(small, name, (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        frames.append(small)
    combined = np.vstack([np.hstack(frames[:2]), np.hstack(frames[2:])])
    cv2.imshow("Cameras", cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    cv2.waitKey(1)


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    robot_type = cfg.tasks.robot
    task_name = Path(cfg.tasks.usd).stem

    if robot_type == "mobile":
        from trossen_ai_sim.sim.isaac_mobile import IsaacMobileAI  # noqa: E402
        from trossen_ai_sim.teleop.teleop_mobile import MobileTeleopController  # noqa: E402
        # sim = IsaacMobileAI(
        #     simulation_app, model_path=str(ASSETS_DIR / cfg.tasks.usd))
        sim = IsaacMobileAI(simulation_app)
        teleop = MobileTeleopController()
        action_dim = MB_ACTION_DIM
        camera_names = MB_CAMERA_NAMES
        joint_names = MB_JOINT_NAMES
        show_cameras = _show_cameras_horizontal

    elif robot_type == "stationary":
        from omni.kit.viewport.utility import get_active_viewport  # noqa: E402
        from trossen_ai_sim.sim.isaac_stationary import IsaacStationaryAI  # noqa: E402
        from trossen_ai_sim.teleop.teleop_stationary import StationaryTeleopController  # noqa: E402
        sim = IsaacStationaryAI(
            simulation_app, model_path=str(ASSETS_DIR / cfg.tasks.usd))
        teleop = StationaryTeleopController()
        action_dim = ST_ACTION_DIM
        camera_names = ST_CAMERA_NAMES
        joint_names = ST_JOINT_NAMES
        show_cameras = _show_cameras_grid

        # # Fix viewport to teleop camera
        # viewport = get_active_viewport()
        # viewport.camera_path = "/World/teleoperator_pov"
    else:
        raise ValueError(
            f"Unknown robot type: '{robot_type}'. Choose 'mobile' or 'stationary'.")

    # Initialize robot pose
    sim.load_keyframe("home")

    # randomize object properties
    if hasattr(cfg.tasks, "objects"):
        from trossen_ai_sim.core.sampling import sample_pose
        for obj_name, obj_cfg in cfg.tasks.objects.items():
            if hasattr(obj_cfg, "pose"):
                sim.set_object_pose(obj_name, sample_pose(obj_cfg.pose))

    # Initialize camera
    images = sim.render_cameras()
    for name, img in images.items():
        print(f"  Camera '{name}': {img.shape}")

    # Initialize teloperator
    teleop.init()
    teleop.init_from_qpos(sim.qpos)

    # Initialize recorder
    recorder = None
    if cfg.record.enabled:
        from trossen_ai_sim.data.recorder import Recorder, make_features

        hf_user = cfg.dataset.hf_user
        if not hf_user:
            raise ValueError(
                "dataset.hf_user must be set to record. "
                "Pass dataset.hf_user=<your-hf-username>"
            )
        repo_id = f"{hf_user}/{task_name}"
        features = make_features(
            state_dim=action_dim,
            action_dim=action_dim,
            camera_names=camera_names,
            state_names=joint_names,
            action_names=joint_names,
        )
        recorder = Recorder(
            repo_id=repo_id,
            fps=CAMERA_FPS,
            features=features,
            root=cfg.dataset.root,
            robot_type=robot_type,
        )
        print(f"Recording to: {cfg.dataset.root}/{repo_id}")

    print("Teleop ready. Focus the pygame window.")
    if robot_type == "mobile":
        print("  Arrow keys: base control")
    print("  Joystick:   arm control")
    print("  ESC:        quit")

    # Ctrl + C signal handler
    stop_requested = False

    def _signal_handler(signum, frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        print("\nStopping... (press Ctrl+C again to force quit)")

    signal.signal(signal.SIGINT, _signal_handler)

    if robot_type == "mobile":
        # TODO: camera viewport
        pass
    elif robot_type == "stationary":
        # Fix viewport to teleop camera
        viewport = get_active_viewport()
        viewport.camera_path = "/World/teleoperator_pov"

    try:
        cam_interval = max(1, round(1.0 / (CAMERA_FPS * sim.dt)))
        # sim_time = 0.0
        step_count = 0

        while simulation_app.is_running() and not stop_requested:
            if not teleop.update(sim.qpos, sim.dt):
                break

            sim.set_action(teleop.action)
            sim.step()

            # sim_time += sim.dt
            step_count += 1

            if robot_type == "mobile":
                # TODO: tracking camera viewport
                pass

            if step_count % cam_interval == 0:
                images = sim.render_cameras()
                show_cameras(images, VIEWPORT_SCALE)

                if recorder:
                    recorder.add_frame(
                        observation=sim.observation,
                        action=teleop.action,
                        images=images,
                        task=task_name,
                    )

    finally:
        if recorder and recorder.frame_count > 0:
            print(f"Saving episode ({recorder.frame_count} frames)...")
            recorder.save_episode()
            print(f"Saved episode {recorder.num_episodes - 1} "
                  f"({recorder.dataset.num_frames} total frames)")
        elif recorder:
            print("No frames recorded, skipping save.")
        cv2.destroyAllWindows()
        teleop.cleanup()
        import omni.timeline
        omni.timeline.get_timeline_interface().stop()
        simulation_app.close()


if __name__ == "__main__":
    main()
