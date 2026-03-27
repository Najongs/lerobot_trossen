#!/usr/bin/env python3
"""Run MuJoCo teleop: keyboard (base) + joystick (arms) with viewer.

Usage:
    python teleop_mujoco_mobile.py                  # teleop only (no recording)
    python teleop_mujoco_mobile.py --record          # teleop + record to LeRobot dataset
    python teleop_mujoco_mobile.py --record --task "transfer_cube"
"""

import argparse
import math
import signal
import time

from icecream import ic

import cv2
import mujoco
import mujoco.viewer
import numpy as np

from trossen_ai_sim.core.constants import (
    MB_ACTION_DIM,
    MB_JOINT_NAMES,
    CAMERA_FPS,
    MB_CAMERA_NAMES,
)
from trossen_ai_sim.sim.mujoco_mobile import MobileAISim
from trossen_ai_sim.teleop.teleop_mobile import MobileTeleopController

VIEWPORT_SCALE = 0.5  # display at half resolution

# Create the window once upfront so moveWindow works reliably.
cv2.namedWindow("Cameras", cv2.WINDOW_AUTOSIZE)
cv2.moveWindow("Cameras", 0, 0)


def show_camera_viewport(images: dict[str, np.ndarray], scale: float = VIEWPORT_SCALE) -> None:
    """Stack camera images horizontally and display via OpenCV."""
    frames = []
    for name, img in images.items():
        h, w = img.shape[:2]
        small = cv2.resize(img, (int(w * scale), int(h * scale)))
        cv2.putText(small, name, (5, 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        frames.append(small)
    combined = np.hstack(frames)
    cv2.imshow("Cameras", cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    cv2.waitKey(1)


def parse_args() -> argparse.Namespace:
    # fmt: off
    parser = argparse.ArgumentParser(description="MuJoCo Mobile AI teleop")
    parser.add_argument("--record", action="store_true", help="Record to LeRobot dataset")
    parser.add_argument("--repo-id", default="mobile_ai_teleop", help="Dataset repo id")
    parser.add_argument("--task", default="transfer_cube", help="Task description for recording")
    parser.add_argument("--root", default="data", help="Dataset root directory")
    # fmt: on
    return parser.parse_args()


def main():
    args = parse_args()

    # Initialize simulator
    sim = MobileAISim()
    sim.load_keyframe("home")

    # Verify camera rendering
    images = sim.render_cameras()
    for name, img in images.items():
        print(f"  Camera '{name}': {img.shape}")

    # Initialize teleop
    teleop = MobileTeleopController()
    teleop.init()
    teleop.init_from_qpos(sim.qpos)

    # Initialize recorder (optional)
    recorder = None
    if args.record:
        from trossen_ai_sim.data.recorder import Recorder, make_features

        features = make_features(
            state_dim=MB_ACTION_DIM,
            action_dim=MB_ACTION_DIM,
            camera_names=MB_CAMERA_NAMES,
            state_names=MB_JOINT_NAMES,
            action_names=MB_JOINT_NAMES,
        )
        recorder = Recorder(
            repo_id=args.repo_id,
            fps=CAMERA_FPS,
            features=features,
            root=args.root,
            robot_type="mobile_ai",
        )
        print(f"Recording to: {args.root}/{args.repo_id}")

    print("Teleop ready. Focus the pygame window.")
    print("  Arrow keys: base control")
    print("  Joystick:   arm control")
    print("  ESC:        quit")
    if recorder:
        print("  Recording is ON")

    base_body_id = mujoco.mj_name2id(
        sim.model, mujoco.mjtObj.mjOBJ_BODY, "mobile_base_link")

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
        # FREE camera tracking mobile base — lookat follows base each frame,
        # azimuth/distance stay fixed so the operator can still orbit manually.
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.distance = 1.2   # m behind robot
        viewer.cam.elevation = -35.0  # slightly above eye level, looking down
        # behind robot (adjusted per-frame with yaw)
        viewer.cam.azimuth = 0.0
        try:
            # Physics: 500 Hz (dt=0.002), Viewer: 60 Hz, Cameras: CAMERA_FPS (30 Hz)
            viewer_fps = 60
            viewer_interval = max(1, round(1.0 / (viewer_fps * sim.dt)))
            cam_interval = max(1, round(1.0 / (CAMERA_FPS * sim.dt)))

            # Teleop (IK) runs at viewer_fps (60 Hz), not every physics step.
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
                    # Track base: lookat follows position, azimuth follows yaw (camera behind robot)
                    base_pos = sim.data.xpos[base_body_id]
                    viewer.cam.lookat[0] = base_pos[0]
                    viewer.cam.lookat[1] = base_pos[1]
                    viewer.cam.lookat[2] = base_pos[2] + 1.0
                    qw, qx, qy, qz = sim.qpos[3:7]
                    yaw = math.atan2(2.0*(qw*qz + qx*qy),
                                     1.0 - 2.0*(qy*qy + qz*qz))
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
