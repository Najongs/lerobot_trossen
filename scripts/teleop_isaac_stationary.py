#!/usr/bin/env python3
"""Run Isaac Sim teleop for Stationary AI: joystick (arms) with Isaac viewport.

IMPORTANT: SimulationApp must be created before any other isaacsim imports.

Usage:
    uv run python scripts/teleop_isaac_stationary.py
"""


# TODO: integrate with mobile platform

# === SimulationApp MUST be created first ===
from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

# === Now safe to import everything else ===
import signal  # noqa: E402

from trossen_ai_sim.sim.isaac_stationary import IsaacStationaryAISim  # noqa: E402
from trossen_ai_sim.teleop.teleop_stationary import StationaryTeleopController  # noqa: E402


def main():
    sim = IsaacStationaryAISim(simulation_app)
    sim.load_keyframe("home")

    teleop = StationaryTeleopController()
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
