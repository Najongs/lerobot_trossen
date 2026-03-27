#!/usr/bin/env python3
"""Run MuJoCo teleop for Stationary AI: joystick (arms) with viewer.

Usage:
    python teleop_mujoco_stationary.py                  # teleop only (no recording)
    python teleop_mujoco_stationary.py --record          # teleop + record to LeRobot dataset
    python teleop_mujoco_stationary.py --record --task "transfer_cube"
"""

import argparse
import signal
import time

from icecream import ic

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from trossen_ai_sim.core.constants import (
    ST_ACTION_DIM,
    ST_ARM_JOINT_NAMES,
    CAMERA_FPS,
    ST_CAMERA_NAMES,
)
from trossen_ai_sim.sim.mujoco_stationary import StationaryAISim
from trossen_ai_sim.teleop.teleop_stationary import StationaryTeleopController

VIEWPORT_SCALE = 0.5  # display at half resolution

# Create the window once upfront so moveWindow works reliably.
cv2.namedWindow("Cameras", cv2.WINDOW_AUTOSIZE)
cv2.moveWindow("Cameras", 0, 0)


def show_camera_viewport(images: dict[str, np.ndarray], scale: float = VIEWPORT_SCALE) -> None:
    """Stack camera images in a 2x2 grid and display via OpenCV."""
    frames = []
    for name, img in images.items():
        h, w = img.shape[:2]
        small = cv2.resize(img, (int(w * scale), int(h * scale)))
        cv2.putText(small, name, (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        frames.append(small)

    # 2x2 grid: [top_cam, bottom_cam] / [cam_left_wrist, cam_right_wrist]
    top_row = np.hstack(frames[:2])
    bottom_row = np.hstack(frames[2:])
    combined = np.vstack([top_row, bottom_row])
    cv2.imshow("Cameras", cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    cv2.waitKey(1)


def parse_args() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(description="MuJoCo Stationary AI teleop")
    parser.add_argument("--record", action="store_true", help="Record to LeRobot dataset")
    parser.add_argument("--repo-id", default="stationary_ai_teleop", help="Dataset repo id")
    parser.add_argument("--task", default="transfer_cube", help="Task description for recording")
    parser.add_argument("--root", default="data", help="Dataset root directory")
    # fmt: on
    return parser.parse_args()


def main():
    args = parse_args()

    # Initialize simulator
    sim = StationaryAISim()
    sim.load_keyframe("home")

    # Verify camera rendering
    images = sim.render_cameras()
    for name, img in images.items():
        print(f"  Camera '{name}': {img.shape}")

    # Initialize teleop
    teleop = StationaryTeleopController()
    teleop.init()
    teleop.init_from_qpos(sim.qpos)

    # Initialize recorder (optional)
    recorder = None
    if args.record:
        from trossen_ai_sim.data.recorder import Recorder, make_features

        features = make_features(
            state_dim=ST_ACTION_DIM,
            action_dim=ST_ACTION_DIM,
            camera_names=ST_CAMERA_NAMES,
            state_names=ST_ARM_JOINT_NAMES,
            action_names=ST_ARM_JOINT_NAMES,
        )
        recorder = Recorder(
            repo_id=args.repo_id,
            fps=CAMERA_FPS,
            features=features,
            root=args.root,
            robot_type="stationary_ai",
        )
        print(f"Recording to: {args.root}/{args.repo_id}")

    print("Teleop ready. Focus the pygame window.")
    print("  Joystick:   arm control")
    print("  ESC:        quit")
    if recorder:
        print("  Recording is ON")

    # Catch Ctrl+C gracefully so save_episode() can finish.
    stop_requested = False

    def _signal_handler(signum, frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt  # second Ctrl+C forces exit
        stop_requested = True
        print("\nStopping... (press Ctrl+C again to force quit)")

    signal.signal(signal.SIGINT, _signal_handler)

    with mujoco.viewer.launch_passive(
        sim.model, sim.data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        # Lock viewer to a fixed camera; prefer teleoperator_pov, fall back to cam_high
        for _cam_name in ("teleoperator_pov", "cam_high"):
            teleop_cam_id = mujoco.mj_name2id(
                sim.model, mujoco.mjtObj.mjOBJ_CAMERA, _cam_name)
            if teleop_cam_id >= 0:
                break
        if teleop_cam_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = teleop_cam_id
        try:
            # Physics: 500 Hz (dt=0.002), Viewer: 60 Hz, Cameras: CAMERA_FPS (30 Hz)
            # viewer.sync() is expensive for heavy scenes, so don't call it every step.
            viewer_fps = 60
            viewer_interval = max(1, round(1.0 / (viewer_fps * sim.dt)))
            cam_interval = max(1, round(1.0 / (CAMERA_FPS * sim.dt)))

            # Teleop (IK) runs at viewer_fps (60 Hz), not every physics step.
            # Between teleop updates, the last action is reused.
            teleop_interval = viewer_interval

            wall_start = time.time()
            sim_time = 0.0
            step_count = 0

            while viewer.is_running() and not stop_requested:
                # Teleop: update at 60 Hz, reuse last action otherwise
                if step_count % teleop_interval == 0:
                    if not teleop.update(sim.qpos, sim.dt * teleop_interval):
                        break

                # Sim: action -> ctrl -> physics -> observation
                sim.set_action(teleop.action)
                sim.step()
                sim_time += sim.dt
                step_count += 1

                # Viewer sync at viewer_fps (60 Hz)
                if step_count % viewer_interval == 0:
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

                # Camera viewport + recording at CAMERA_FPS (30 Hz)
                if step_count % cam_interval == 0:
                    images = sim.render_cameras()
                    show_camera_viewport(images)

                    if recorder:
                        recorder.add_frame(
                            observation=sim.observation,
                            action=teleop.action,
                            images=images,
                            task=args.task,
                        )

                # Real-time sync: sleep until wall-clock catches up to sim time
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
