"""MuJoCo simulation for Trossen Mobile AI platform."""

import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

# Paths
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
MODEL_XML = ASSETS_DIR / "model" / "mobile_transfer_cube.xml"

# Dimensions (matching C++ mobile_aloha_params.hpp)
ACTION_DIM = 16   # 2(base) + 6+1(left arm+gripper) + 6+1(right arm+gripper)
MUJOCO_DIM = 19   # 3(base) + 6+2(left arm+gripper) + 6+2(right arm+gripper)
BASE_ACTION_DIM = 2
BASE_MUJOCO_DIM = 3

# Gripper parameters
GRIPPER_OPEN = 0.02
GRIPPER_CLOSE = 0.015

# Camera parameters (matching C++ mobile_aloha_mujoco.hpp)
CAMERA_NAMES = ["top_cam", "cam_left_wrist", "cam_right_wrist"]
CAMERA_WIDTH = 320
CAMERA_HEIGHT = 240


class MobileAISim:
    def __init__(self, model_path: str | Path = MODEL_XML):
        self.m = mujoco.MjModel.from_xml_path(str(model_path))
        self.d = mujoco.MjData(self.m)

        self.action = np.zeros(ACTION_DIM)
        self.mj_action = np.zeros(MUJOCO_DIM)
        self.observation = np.zeros(ACTION_DIM)
        self.mj_obs = np.zeros(MUJOCO_DIM)

        self.theta_base_des = 0.0
        self.theta_base_mes = 0.0
        self.dt = self.m.opt.timestep  # 0.002s

        # Camera renderer
        self.renderer = mujoco.Renderer(self.m, CAMERA_HEIGHT, CAMERA_WIDTH)

    def set_action(self, action: np.ndarray):
        """Set 16-dim action from teleop controller."""
        assert action.shape == (ACTION_DIM,)
        self.action[:] = action

    def unwrap_action(self):
        """Convert 16-dim action space to 19-dim MuJoCo control space."""
        # Base: (vx, wz) in body frame → (vx, vy, wz) in world frame
        self.theta_base_des += self.action[1] * self.dt
        self.mj_action[0] = self.action[0] * math.cos(self.theta_base_des)
        self.mj_action[1] = self.action[0] * math.sin(self.theta_base_des)
        self.mj_action[2] = self.action[1]

        # Left arm (6 joints)
        self.mj_action[3:9] = self.action[2:8]
        # Left gripper (mirrored)
        self.mj_action[9] = self.mj_action[10] = self.action[8]

        # Right arm (6 joints)
        self.mj_action[11:17] = self.action[9:15]
        # Right gripper (mirrored)
        self.mj_action[17] = self.mj_action[18] = self.action[15]

    def wrap_observation(self):
        """Convert 19-dim MuJoCo state to 16-dim observation space."""
        # Base: (vx, vy, wz) in world → (v, wz) in body frame
        self.observation[0] = self.mj_obs[0] * math.asin(self.theta_base_mes)
        self.observation[1] = self.mj_obs[2]

        # Left arm (6 joints)
        self.observation[2:8] = self.mj_obs[3:9]
        # Left gripper (normalized)
        self.observation[8] = (
            self.mj_obs[9] - GRIPPER_CLOSE) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Right arm (6 joints)
        self.observation[9:15] = self.mj_obs[11:17]
        # Right gripper (normalized)
        self.observation[15] = (
            self.mj_obs[17] - GRIPPER_CLOSE) / (GRIPPER_OPEN - GRIPPER_CLOSE)

    def read(self):
        """Read state from MuJoCo data."""
        self.mj_obs[:BASE_MUJOCO_DIM] = self.d.qvel[:BASE_MUJOCO_DIM]
        self.theta_base_mes = self.d.qpos[2]
        self.mj_obs[BASE_MUJOCO_DIM:] = self.d.qpos[BASE_MUJOCO_DIM:MUJOCO_DIM]

    def write(self):
        """Write control to MuJoCo data."""
        self.d.ctrl[:MUJOCO_DIM] = self.mj_action

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render all cameras and return RGB images."""
        images = {}
        for name in CAMERA_NAMES:
            self.renderer.update_scene(self.d, camera=name)
            images[name] = self.renderer.render().copy()
        return images

    def step(self):
        """Single simulation step: unwrap action → write → physics step → read → wrap observation."""
        self.unwrap_action()
        self.write()
        mujoco.mj_step(self.m, self.d)
        self.read()
        self.wrap_observation()


def main():
    print(f"MuJoCo version: {mujoco.__version__}")
    print(f"Loading model: {MODEL_XML}")

    sim = MobileAISim()

    # Load keyframe (initial pose)
    key_id = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(sim.m, sim.d, key_id)
    mujoco.mj_forward(sim.m, sim.d)

    # Verify camera rendering
    images = sim.render_cameras()
    for name, img in images.items():
        print(f"  Camera '{name}': {img.shape}")

    with mujoco.viewer.launch_passive(sim.m, sim.d) as viewer:
        while viewer.is_running():
            step_start = time.time()

            sim.step()
            viewer.sync()

            # Real-time synchronization
            elapsed = time.time() - step_start
            dt = sim.m.opt.timestep - elapsed
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
