"""MuJoCo simulation for Trossen Stationary AI (bimanual) platform."""

import mujoco
import numpy as np

from trossen_ai_sim.core.constants import (
    MJCF_DIR,
    ST_ACTION_DIM,
    ST_MUJOCO_DIM,
    ST_CAMERA_NAMES,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    ST_IDX_LEFT_ARM,
    ST_IDX_LEFT_GRIP,
    ST_IDX_RIGHT_ARM,
    ST_IDX_RIGHT_GRIP,
    ST_MJ_IDX_LEFT_ARM,
    ST_MJ_IDX_LEFT_GRIP_L,
    ST_MJ_IDX_LEFT_GRIP_R,
    ST_MJ_IDX_RIGHT_ARM,
    ST_MJ_IDX_RIGHT_GRIP_L,
    ST_MJ_IDX_RIGHT_GRIP_R,
)

MODEL_XML = MJCF_DIR / "stationary_ai" / "stationary_ai_transfer_cube.xml"


class StationaryAISim:
    """MuJoCo simulation wrapper for Trossen Stationary AI.

    Handles:
    - 14-D action -> 16-D MuJoCo ctrl conversion (gripper mirroring)
    - 16-D MuJoCo state -> 14-D observation conversion
    - Camera rendering (4 cameras)
    - Physics stepping
    """

    # * ----- Constructor --------------------------------------------------------------------------
    def __init__(self, model_path: str | None = None):
        xml_path = model_path or str(MODEL_XML)
        self._model = mujoco.MjModel.from_xml_path(str(xml_path))
        self._data = mujoco.MjData(self._model)

        self._action = np.zeros(ST_ACTION_DIM)
        self._mj_ctrl = np.zeros(ST_MUJOCO_DIM)
        self._observation = np.zeros(ST_ACTION_DIM)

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
        """Current 14-D observation (read-only copy)."""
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
        """Set 14-D action from teleop controller."""
        self._action[:] = action

    def step(self) -> None:
        """Action -> ctrl -> physics -> observation."""
        self._action_to_ctrl()
        self._data.ctrl[:ST_MUJOCO_DIM] = self._mj_ctrl
        mujoco.mj_step(self._model, self._data)
        self._state_to_obs()

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render all cameras and return RGB images."""
        images = {}
        for name in ST_CAMERA_NAMES:
            self._renderer.update_scene(self._data, camera=name)
            images[name] = self._renderer.render().copy()
        return images

    # * ----- Methods (Internal) -------------------------------------------------------------------
    def _action_to_ctrl(self) -> None:
        """Convert 14-D action -> 16-D MuJoCo ctrl.

        Arms: direct pass-through
        Grippers: single value -> mirrored pair
        """
        # Left arm
        self._mj_ctrl[ST_MJ_IDX_LEFT_ARM] = self._action[ST_IDX_LEFT_ARM]
        self._mj_ctrl[ST_MJ_IDX_LEFT_GRIP_L] = self._action[ST_IDX_LEFT_GRIP]
        self._mj_ctrl[ST_MJ_IDX_LEFT_GRIP_R] = self._action[ST_IDX_LEFT_GRIP]

        # Right arm
        self._mj_ctrl[ST_MJ_IDX_RIGHT_ARM] = self._action[ST_IDX_RIGHT_ARM]
        self._mj_ctrl[ST_MJ_IDX_RIGHT_GRIP_L] = self._action[ST_IDX_RIGHT_GRIP]
        self._mj_ctrl[ST_MJ_IDX_RIGHT_GRIP_R] = self._action[ST_IDX_RIGHT_GRIP]

    def _state_to_obs(self) -> None:
        """Convert MuJoCo state -> 14-D observation.

        Arms: joint positions pass-through
        Grippers: raw position -> normalized [0, 1]

        Qpos layout (no base):
            qpos[0:6]   left arm joints
            qpos[6:8]   left gripper pair
            qpos[8:14]  right arm joints
            qpos[14:16] right gripper pair
        """
        # Left arm
        self._observation[ST_IDX_LEFT_ARM] = self._data.qpos[0:6]
        self._observation[ST_IDX_LEFT_GRIP] = (
            self._data.qpos[6] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Right arm
        self._observation[ST_IDX_RIGHT_ARM] = self._data.qpos[8:14]
        self._observation[ST_IDX_RIGHT_GRIP] = (
            self._data.qpos[14] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)
