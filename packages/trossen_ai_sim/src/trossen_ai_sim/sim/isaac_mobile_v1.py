#!/usr/bin/env python3
"""Mobile AI Isaac Sim standalone scene.

Ported from: mobile_ai_isaac/mobile_ai_bringup/mobile_ai_bringup/hello_world_standalone.py

Loads Mobile AI robot + lab environment + task object (cube) and runs physics simulation
with ROS2 bridge for teleop/recorder integration.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


# Calculate workspace root: __file__ is at packages/trossen_ai_sim/src/trossen_ai_sim/sim/isaac_mobile.py
# parents[5] gets us to workspace root
WORKSPACE_ROOT = Path(__file__).resolve().parents[5]
ASSET_DIR = WORKSPACE_ROOT / "assets"

DEFAULT_MOBILE_AI_USD = ASSET_DIR / "robots" / "mobile_ai" / "mobile_ai.usd"
DEFAULT_ENV_USD = ASSET_DIR / "environments" / "lab_kim" / "Labenv.usd"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mobile AI standalone Isaac Sim scene")
    parser.add_argument("--headless", action="store_true", help="Run Isaac Sim without GUI")
    parser.add_argument(
        "--usd-path",
        default=os.environ.get("MOBILE_AI_USD_PATH", str(DEFAULT_MOBILE_AI_USD)),
        help="Path to Mobile AI USD",
    )
    parser.add_argument(
        "--env-usd-path",
        default=os.environ.get("MOBILE_AI_ENV_USD_PATH", str(DEFAULT_ENV_USD)),
        help="Path to environment USD",
    )
    return parser.parse_args()


ARGS = parse_args()


from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": ARGS.headless})

import carb  # noqa: E402
import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.utils.extensions import enable_extension  # noqa: E402
from isaacsim.core.utils.stage import add_reference_to_stage  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from isaacsim.core.experimental.materials import PreviewSurfaceMaterial  # noqa: E402
from isaacsim.core.experimental.objects import Cube  # noqa: E402
from isaacsim.core.experimental.prims import GeomPrim, RigidPrim, XformPrim  # noqa: E402

MOBILE_AI_PRIM_PATH = "/World/mobile_ai"
ENVIRONMENT_PRIM_PATH = "/World/Environment"
CUBE_PRIM_PATH = "/World/Cube"


class MobileAIStandaloneScene:
    def __init__(self, world: World, mobile_ai_usd_path: str, env_usd_path: str):
        self._world = world
        self._mobile_ai_usd_path = mobile_ai_usd_path
        self._env_usd_path = env_usd_path
        self._cube = None
        self._x_range = [1.4, 2.3]
        self._y_range = [-1.5, -1.2]
        self._z_height = 1.0

    def build(self) -> None:
        if not os.path.exists(self._mobile_ai_usd_path):
            raise FileNotFoundError(f"Mobile AI USD not found: {self._mobile_ai_usd_path}")
        if not os.path.exists(self._env_usd_path):
            raise FileNotFoundError(f"Environment USD not found: {self._env_usd_path}")

        add_reference_to_stage(usd_path=self._env_usd_path, prim_path=ENVIRONMENT_PRIM_PATH)
        add_reference_to_stage(usd_path=self._mobile_ai_usd_path, prim_path=MOBILE_AI_PRIM_PATH)

        robot_xform = XformPrim(MOBILE_AI_PRIM_PATH)
        robot_xform.set_world_poses(
            positions=np.array([1.7, 2.1, 0.2], dtype=np.float32),
            orientations=np.array([0.7071068, 0.0, 0.0, -0.7071068], dtype=np.float32),
        )

        visual_material = PreviewSurfaceMaterial("/World/Looks/red")
        visual_material.set_input_values("diffuseColor", [1.0, 0.0, 0.0])

        random_x = np.random.uniform(low=self._x_range[0], high=self._x_range[1])
        random_y = np.random.uniform(low=self._y_range[0], high=self._y_range[1])

        self._cube = Cube(
            paths=CUBE_PRIM_PATH,
            positions=np.array([random_x, random_y, self._z_height], dtype=np.float32),
            orientations=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            sizes=[1.0],
            scales=np.array([0.05, 0.05, 0.05], dtype=np.float32),
            reset_xform_op_properties=True,
        )
        GeomPrim(paths=self._cube.paths, apply_collision_apis=True)
        RigidPrim(paths=self._cube.paths)
        self._cube.apply_visual_materials(visual_material)

        set_camera_view(eye=[4.25852, 3.19759, 2.99563], target=[1.8, -1.35, 0.95])


def main() -> int:
    try:
        enable_extension("isaacsim.ros2.bridge")
        simulation_app.update()
    except Exception as exc:
        carb.log_warn(f"Failed to enable isaacsim.ros2.bridge automatically: {exc}")

    world = World(stage_units_in_meters=1.0)
    scene = MobileAIStandaloneScene(
        world=world,
        mobile_ai_usd_path=os.path.expanduser(ARGS.usd_path),
        env_usd_path=os.path.expanduser(ARGS.env_usd_path),
    )
    scene.build()
    world.reset()

    try:
        while simulation_app.is_running():
            world.step(render=True)
    finally:
        simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
