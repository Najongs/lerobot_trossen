#!/usr/bin/env python3
"""Unified MuJoCo teleop for Mobile AI and Stationary AI platforms.

Usage:
    # Stationary AI (default)
    uv run scripts/teleop_mujoco.py
    uv run scripts/teleop_mujoco.py record.enabled=true

    # Mobile AI
    uv run scripts/teleop_mujoco.py tasks=mobile_transfer_cube
    uv run scripts/teleop_mujoco.py tasks=mobile_transfer_cube record.enabled=true
"""

import math
import signal
import time
from pathlib import Path

import cv2
import hydra
import mujoco
import mujoco.viewer
import numpy as np
from omegaconf import DictConfig

from trossen_ai_sim.core.base_kinematics import quat_to_yaw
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
    task_name = Path(cfg.tasks.xml).stem

    if robot_type == "mobile":
        from trossen_ai_sim.sim.mujoco_mobile import MuJoCoMobileAI
        from trossen_ai_sim.teleop.teleop_mobile import MobileTeleopController
        sim = MuJoCoMobileAI(model_path=str(ASSETS_DIR / cfg.tasks.xml))
        teleop = MobileTeleopController()
        action_dim = MB_ACTION_DIM
        camera_names = MB_CAMERA_NAMES
        joint_names = MB_JOINT_NAMES
        show_cameras = _show_cameras_horizontal
    elif robot_type == "stationary":
        from trossen_ai_sim.sim.mujoco_stationary import MuJoCoStationaryAI
        from trossen_ai_sim.teleop.teleop_stationary import StationaryTeleopController
        sim = MuJoCoStationaryAI(model_path=str(ASSETS_DIR / cfg.tasks.xml))
        teleop = StationaryTeleopController()
        action_dim = ST_ACTION_DIM
        camera_names = ST_CAMERA_NAMES
        joint_names = ST_JOINT_NAMES
        show_cameras = _show_cameras_grid
    else:
        raise ValueError(
            f"Unknown robot type: '{robot_type}'. Choose 'mobile' or 'stationary'.")

    sim.load_keyframe("home")

    # randomize object properties
    if hasattr(cfg.tasks, "objects"):
        from trossen_ai_sim.core.sampling import sample_pose
        for obj_name, obj_cfg in cfg.tasks.objects.items():
            if hasattr(obj_cfg, "pose"):
                sim.set_object_pose(obj_name, sample_pose(obj_cfg.pose))

    images = sim.render_cameras()
    for name, img in images.items():
        print(f"  Camera '{name}': {img.shape}")

    teleop.init()
    teleop.init_from_qpos(sim.qpos)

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

    print("Teleop ready.")
    if robot_type == "mobile":
        print("  Arrow keys: base control")
    print("  Joystick:   arm control")
    print("  ESC:        quit")
    if recorder:
        print("  Recording is ON")

    stop_requested = False

    def _signal_handler(signum, frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        print("\nStopping... (press Ctrl+C again to force quit)")

    signal.signal(signal.SIGINT, _signal_handler)

    with mujoco.viewer.launch_passive(
        sim.model, sim.data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        if robot_type == "mobile":
            base_body_id = mujoco.mj_name2id(
                sim.model, mujoco.mjtObj.mjOBJ_BODY, "mobile_base_link")
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            viewer.cam.distance = 1.2
            viewer.cam.elevation = -35.0
            viewer.cam.azimuth = 0.0
        elif robot_type == "stationary":
            teleop_cam_id = -1
            for _cam_name in ("teleoperator_pov", "cam_high"):
                teleop_cam_id = mujoco.mj_name2id(
                    sim.model, mujoco.mjtObj.mjOBJ_CAMERA, _cam_name)
                if teleop_cam_id >= 0:
                    break
            if teleop_cam_id >= 0:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                viewer.cam.fixedcamid = teleop_cam_id

        try:
            viewer_fps = 60
            viewer_interval = max(1, round(1.0 / (viewer_fps * sim.dt)))
            cam_interval = max(1, round(1.0 / (CAMERA_FPS * sim.dt)))
            teleop_interval = viewer_interval

            wall_start = time.time()
            sim_time = 0.0
            step_count = 0

            while viewer.is_running() and not stop_requested:
                if step_count % teleop_interval == 0:
                    if not teleop.update(sim.qpos, sim.dt * teleop_interval):
                        break

                sim.set_action(teleop.action)
                sim.step()
                sim_time += sim.dt
                step_count += 1

                if step_count % viewer_interval == 0:
                    if robot_type == "mobile":
                        base_pos = sim.data.xpos[base_body_id]
                        viewer.cam.lookat[0] = base_pos[0]
                        viewer.cam.lookat[1] = base_pos[1]
                        viewer.cam.lookat[2] = base_pos[2] + 1.0
                        qw, qx, qy, qz = sim.data.qpos[3:7]
                        yaw = quat_to_yaw(qw, qx, qy, qz)
                        viewer.cam.azimuth = math.degrees(yaw)

                    texts = [(
                        mujoco.mjtFont.mjFONT_NORMAL,
                        mujoco.mjtGridPos.mjGRID_TOPLEFT,
                        "Time", f"{sim.data.time:.1f}s",
                    )]
                    if recorder:
                        texts.append((
                            mujoco.mjtFont.mjFONT_NORMAL,
                            mujoco.mjtGridPos.mjGRID_TOPRIGHT,
                            f"Episode {recorder.num_episodes}",
                            f"{recorder.frame_count} frames",
                        ))
                    viewer.set_texts(texts)
                    viewer.sync()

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

                wall_elapsed = time.time() - wall_start
                sleep_time = sim_time - wall_elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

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


if __name__ == "__main__":
    main()
