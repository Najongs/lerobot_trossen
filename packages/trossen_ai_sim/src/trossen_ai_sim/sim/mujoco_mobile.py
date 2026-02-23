"""MuJoCo simulation for Trossen Mobile AI platform."""

import time

import mujoco
import mujoco.viewer
import numpy as np

from trossen_ai_sim.core.constants import (
    MJCF_DIR,
    ACTION_DIM,
    MUJOCO_DIM,
    BASE_MUJOCO_DIM,
    CAMERA_HEIGHT,
    CAMERA_NAMES,
    CAMERA_WIDTH,
    CTRL_DT,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    IDX_BASE,
    IDX_LEFT_ARM,
    IDX_LEFT_GRIP,
    IDX_RIGHT_ARM,
    IDX_RIGHT_GRIP,
    MJ_IDX_BASE,
    MJ_IDX_LEFT_ARM,
    MJ_IDX_LEFT_GRIP_L,
    MJ_IDX_LEFT_GRIP_R,
    MJ_IDX_RIGHT_ARM,
    MJ_IDX_RIGHT_GRIP_L,
    MJ_IDX_RIGHT_GRIP_R,
)
from trossen_ai_sim.core.base_kinematics import body_to_world, world_to_body
from trossen_ai_sim.teleop.teleop_mobile import TeleopController

MODEL_XML = MJCF_DIR / "mobile_ai" / "mobile_ai_transfer_cube.xml"


class MobileAISim:
    """MuJoCo simulation wrapper for Trossen Mobile AI.

    Handles:
    - 16-D action -> 19-D MuJoCo ctrl conversion (body-to-world for base)
    - 19-D MuJoCo state -> 16-D observation conversion (world-to-body for base)
    - Camera rendering
    - Physics stepping
    """

    # * ----- Constructor --------------------------------------------------------------------------
    def __init__(self, model_path: str | None = None):
        xml_path = model_path or str(MODEL_XML)
        self._model = mujoco.MjModel.from_xml_path(str(xml_path))
        self._data = mujoco.MjData(self._model)

        self._action = np.zeros(ACTION_DIM)
        self._mj_ctrl = np.zeros(MUJOCO_DIM)
        self._observation = np.zeros(ACTION_DIM)

        self._renderer = mujoco.Renderer(self._model, CAMERA_HEIGHT, CAMERA_WIDTH)

    # * ----- Getters ------------------------------------------------------------------------------
    @property
    def model(self) -> mujoco.MjModel:
        """MuJoCo model (needed by mujoco API calls and viewer)."""
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        """MuJoCo data (needed by mujoco API calls and viewer)."""
        return self._data

    @property
    def qpos(self) -> np.ndarray:
        """Current joint positions (view into MuJoCo data)."""
        return self._data.qpos

    @property
    def dt(self) -> float:
        """Simulation timestep."""
        return self._model.opt.timestep

    @property
    def observation(self) -> np.ndarray:
        """Current 16-D observation (read-only copy)."""
        return self._observation.copy()

    # * ----- Methods (Public) ---------------------------------------------------------------------
    def load_keyframe(self, name: str = "home") -> None:
        """Reset to a named keyframe defined in the MJCF.

        Args:
            name: keyframe name in the MJCF XML.
        """
        key_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_KEY, name)
        mujoco.mj_resetDataKeyframe(self._model, self._data, key_id)
        mujoco.mj_forward(self._model, self._data)

    def set_action(self, action: np.ndarray) -> None:
        """Set 16-D action from teleop controller."""
        self._action[:] = action

    def step(self) -> None:
        """Action -> ctrl -> physics -> observation."""
        self._action_to_ctrl()
        self._data.ctrl[:MUJOCO_DIM] = self._mj_ctrl
        mujoco.mj_step(self._model, self._data)
        self._state_to_obs()

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render all cameras and return RGB images."""
        images = {}
        for name in CAMERA_NAMES:
            self._renderer.update_scene(self._data, camera=name)
            images[name] = self._renderer.render().copy()
        return images

    # * ----- Methods (Internal) -------------------------------------------------------------------
    def _action_to_ctrl(self) -> None:
        """Convert 16-D action -> 19-D MuJoCo ctrl.

        Base: body-frame (v, w) -> world-frame (vx, vy, wz)
        Arms: direct pass-through
        Grippers: single value -> mirrored pair
        """
        # Base: body -> world
        v_lin = self._action[IDX_BASE][0]
        v_ang = self._action[IDX_BASE][1]
        theta = self._data.qpos[2]
        vx, vy, wz = body_to_world(v_lin, v_ang, theta)
        self._mj_ctrl[MJ_IDX_BASE] = [vx, vy, wz]

        # Left arm
        self._mj_ctrl[MJ_IDX_LEFT_ARM] = self._action[IDX_LEFT_ARM]
        self._mj_ctrl[MJ_IDX_LEFT_GRIP_L] = self._action[IDX_LEFT_GRIP]
        self._mj_ctrl[MJ_IDX_LEFT_GRIP_R] = -self._action[IDX_LEFT_GRIP]

        # Right arm
        self._mj_ctrl[MJ_IDX_RIGHT_ARM] = self._action[IDX_RIGHT_ARM]
        self._mj_ctrl[MJ_IDX_RIGHT_GRIP_L] = self._action[IDX_RIGHT_GRIP]
        self._mj_ctrl[MJ_IDX_RIGHT_GRIP_R] = -self._action[IDX_RIGHT_GRIP]

    def _state_to_obs(self) -> None:
        """Convert MuJoCo state -> 16-D observation.

        Base: world-frame qvel (vx, vy, wz) -> body-frame (v, w)
        Arms: joint positions pass-through
        Grippers: raw position -> normalized [0, 1]
        """
        # Base: world -> body
        vx, vy, wz = self._data.qvel[:3]
        theta = self._data.qpos[2]
        v, w = world_to_body(vx, vy, wz, theta)
        self._observation[IDX_BASE] = [v, w]

        # Left arm
        self._observation[IDX_LEFT_ARM] = self._data.qpos[BASE_MUJOCO_DIM:BASE_MUJOCO_DIM + 6]
        self._observation[IDX_LEFT_GRIP] = (
            self._data.qpos[BASE_MUJOCO_DIM + 6] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Right arm
        self._observation[IDX_RIGHT_ARM] = self._data.qpos[BASE_MUJOCO_DIM + 8:BASE_MUJOCO_DIM + 14]
        self._observation[IDX_RIGHT_GRIP] = (
            self._data.qpos[BASE_MUJOCO_DIM + 14] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)


def main():
    print(f"MuJoCo version: {mujoco.__version__}")
    print(f"Loading model: {MODEL_XML}")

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
    print("  Joystick: arm control")
    print("  ESC: quit")

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        try:
            while viewer.is_running():
                step_start = time.time()

                # Teleop: read inputs -> IK -> action
                if not teleop.update(sim.qpos, CTRL_DT):
                    break

                # Sim: action -> ctrl -> physics -> observation
                sim.set_action(teleop.action)
                sim.step()

                viewer.sync()

                # Real-time sync
                elapsed = time.time() - step_start
                sleep_time = CTRL_DT - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

        finally:
            teleop.cleanup()


if __name__ == "__main__":
    main()
