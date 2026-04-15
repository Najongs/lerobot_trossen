#!/usr/bin/env python3
"""Run Isaac Sim teleop for Mobile AI: keyboard control with Isaac viewport.

IMPORTANT: SimulationApp must be created before any other isaacsim imports.

Usage:
    uv run python scripts/teleop_isaac_mobile.py
    uv run python scripts/teleop_isaac_mobile.py --headless
    uv run python scripts/teleop_isaac_mobile.py --record --repo-id my_dataset
    uv run python scripts/teleop_isaac_mobile.py --record --repo-id my_dataset --root data
"""

# === SimulationApp MUST be created first ===
import argparse

parser = argparse.ArgumentParser(
    description="Mobile AI Isaac Sim keyboard teleop")
parser.add_argument("--headless", action="store_true", help="Run without GUI")
parser.add_argument("--record", action="store_true",
                    help="Enable episode recording")
parser.add_argument("--repo-id", default="mobile_ai_isaac_teleop",
                    help="Dataset repo ID (default: mobile_ai_isaac_teleop)")
parser.add_argument("--root", default="data",
                    help="Dataset root directory (default: data)")
parser.add_argument("--task", default="teleop",
                    help="Task description string (default: teleop)")
ARGS = parser.parse_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": ARGS.headless})

# === Now safe to import everything else ===
import signal  # noqa: E402

from trossen_ai_sim.core.constants import (  # noqa: E402
    MB_ACTION_DIM,
    MB_CAMERA_NAMES,
    MB_JOINT_NAMES,
    CAMERA_FPS,
    DT,
)
from trossen_ai_sim.sim.isaac_mobile import IsaacMobileAI  # noqa: E402
from trossen_ai_sim.teleop.teleop_keyboard_isaac import KeyboardMobileTeleop  # noqa: E402


def main():
    sim = IsaacMobileAI(simulation_app)
    sim.load_keyframe("home")

    teleop = KeyboardMobileTeleop()
    teleop.init_from_qpos(sim.qpos)

    recorder = None
    if ARGS.record:
        from trossen_ai_sim.data.recorder import Recorder, make_features
        features = make_features(
            state_dim=MB_ACTION_DIM,
            action_dim=MB_ACTION_DIM,
            camera_names=MB_CAMERA_NAMES,
            state_names=MB_JOINT_NAMES,
            action_names=MB_JOINT_NAMES,
        )
        recorder = Recorder(
            repo_id=ARGS.repo_id,
            fps=CAMERA_FPS,
            features=features,
            root=ARGS.root,
            robot_type="mobile_ai",
        )
        print(f"Recording to: {ARGS.root}/{ARGS.repo_id}")

    print("Teleop ready. Focus this terminal window.")
    print("  Keyboard: see controls above")
    print("  ESC:      quit")
    if recorder:
        print("  Recording is ON (state/action + 3 cameras)")

    stop_requested = False

    def _signal_handler(signum, frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        print("\nStopping... (press Ctrl+C again to force quit)")

    signal.signal(signal.SIGINT, _signal_handler)

    import sys as _sys
    import traceback as _tb

    _log = open("/tmp/teleop_debug.log", "w", buffering=1)
    _log.write(f"[D1] before start, stop_requested={stop_requested}\n")

    try:
        teleop.start()
    except Exception as _e:
        _log.write(f"[D2] teleop.start() raised: {_e}\n{_tb.format_exc()}\n")
        raise

    _log.write(f"[D3] after start, stop_requested={stop_requested}\n")

    cam_interval = max(1, round(1.0 / (CAMERA_FPS * DT)))  # record at ~30 Hz

    step = 0
    try:
        _log.write(f"[D4] entering while, stop_requested={stop_requested}\n")
        while not stop_requested:
            _log.write(f"[D5] update call, step={step}\n")
            try:
                key_ok = teleop.update()
            except Exception as _ue:
                _log.write(
                    f"[D6-ERR] teleop.update() raised: {_ue}\n{_tb.format_exc()}\n")
                break
            _log.write(f"[D6] key_ok={key_ok}\n")
            if not key_ok:
                break
            sim.set_action(teleop.action)
            try:
                sim.step()
            except Exception as exc:
                _log.write(
                    f"[D7] sim.step() raised: {exc}\n{_tb.format_exc()}\n")
                break
            step += 1
            _log.write(
                f"[D8] step {step} done, is_running={simulation_app.is_running()}\n")
            if not simulation_app.is_running():
                break

            if recorder and step % cam_interval == 0:
                recorder.add_frame(
                    observation=sim.observation,
                    action=teleop.action,
                    images=sim.render_cameras(),
                    task=ARGS.task,
                )

    finally:
        _log.write("[D9] finally block\n")
        _log.flush()
        if recorder and recorder.frame_count > 0:
            print(f"Saving episode ({recorder.frame_count} frames)...")
            recorder.save_episode()
            print(f"Saved episode {recorder.num_episodes - 1} "
                  f"({recorder.dataset.num_frames} total frames)")
        elif recorder:
            print("No frames recorded, skipping save.")
        teleop.cleanup()
        simulation_app.close()


if __name__ == "__main__":
    main()
