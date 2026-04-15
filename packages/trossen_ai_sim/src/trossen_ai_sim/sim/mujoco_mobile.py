"""MuJoCo simulation for Trossen Mobile AI platform."""

import mujoco
import numpy as np

from trossen_ai_sim.core.constants import (
    MB_ACTION_DIM,
    MB_CAMERA_NAMES,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    WHEEL_RADIUS,
    WHEEL_TRACK,
    MB_IDX_BASE,
    MB_IDX_LEFT_ARM,
    MB_IDX_LEFT_GRIP,
    MB_IDX_RIGHT_ARM,
    MB_IDX_RIGHT_GRIP,
    MB_MUJOCO_QVEL_LEFT_WHEEL,
    MB_MUJOCO_QVEL_RIGHT_WHEEL,
    MB_MUJOCO_QPOS_LEFT_ARM,
    MB_MUJOCO_QPOS_LEFT_GRIP_L,
    MB_MUJOCO_QPOS_RIGHT_ARM,
    MB_MUJOCO_QPOS_RIGHT_GRIP_L,
    MB_MUJOCO_CTRL_BASE,
    MB_MUJOCO_CTRL_LEFT_ARM,
    MB_MUJOCO_CTRL_LEFT_GRIP,
    MB_MUJOCO_CTRL_RIGHT_ARM,
    MB_MUJOCO_CTRL_RIGHT_GRIP,
    MB_MUJOCO_QPOS_ARM_SEQUENTIAL,
)
from trossen_ai_sim.core.base_kinematics import base_to_wheels, wheels_to_base


class MuJoCoMobileAI:
    """MuJoCo simulation wrapper for Trossen Mobile AI.

    Handles:
    - 16-D action -> 19-D MuJoCo ctrl conversion (body-to-world for base)
    - 19-D MuJoCo state -> 16-D observation conversion (world-to-body for base)
    - Camera rendering
    - Physics stepping
    """

    # * ----- Constructor --------------------------------------------------------------------------
    def __init__(self, model_path: str):
        self._model = mujoco.MjModel.from_xml_path(str(model_path))
        self._data = mujoco.MjData(self._model)

        self._action = np.zeros(MB_ACTION_DIM)
        self._mj_ctrl = np.zeros(MB_ACTION_DIM)
        self._observation = np.zeros(MB_ACTION_DIM)

        self._renderer = mujoco.Renderer(
            self._model, CAMERA_HEIGHT, CAMERA_WIDTH)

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
        """Current 16-D 'arm' joint positions in sequential layout (simulator-agnostic).

        Layout: [left_arm(6), left_grip_L, left_grip_R,
                 right_arm(6), right_grip_L, right_grip_R]
        """
        return self._data.qpos[MB_MUJOCO_QPOS_ARM_SEQUENTIAL]

    @property
    def dt(self) -> float:
        """Physics timestep in seconds."""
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
        self._data.ctrl[:] = self._mj_ctrl
        mujoco.mj_step(self._model, self._data)
        self._state_to_obs()

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render all cameras and return RGB images."""
        images: dict[str, np.ndarray] = {}
        for name in MB_CAMERA_NAMES:
            self._renderer.update_scene(self._data, camera=name)
            images[name] = self._renderer.render().copy()
        return images

    # * ----- Methods (Internal) -------------------------------------------------------------------
    def _action_to_ctrl(self) -> None:
        """Convert 16-D action -> 16-D MuJoCo ctrl.

        Base: body-frame (v, w) -> differential drive wheel angular velocities
        Arms: direct pass-through
        Grippers: single value (equality constraint links L/R carriages)
        """
        # Base action: (v, w) -> wheel angular velocities via differential drive
        v, w = self._action[MB_IDX_BASE]
        omega_left, omega_right = base_to_wheels(
            v, w, WHEEL_RADIUS, WHEEL_TRACK)
        self._mj_ctrl[MB_MUJOCO_CTRL_BASE] = [omega_left, omega_right]

        # Left arm + gripper
        self._mj_ctrl[MB_MUJOCO_CTRL_LEFT_ARM] = self._action[MB_IDX_LEFT_ARM]
        self._mj_ctrl[MB_MUJOCO_CTRL_LEFT_GRIP] = self._action[MB_IDX_LEFT_GRIP]

        # Right arm + gripper
        self._mj_ctrl[MB_MUJOCO_CTRL_RIGHT_ARM] = self._action[MB_IDX_RIGHT_ARM]
        self._mj_ctrl[MB_MUJOCO_CTRL_RIGHT_GRIP] = self._action[MB_IDX_RIGHT_GRIP]

    def _state_to_obs(self) -> None:
        """Convert MuJoCo state -> 16-D observation.

        Base: wheel qvel -> body-frame (v, w) via inverse differential drive
        Arms: joint positions pass-through
        Grippers: raw position -> normalized [0, 1]

        MuJoCo qpos/qvel layout:
            qvel[6]     left wheel
            qvel[7]     right wheel
            qpos[17:23] left arm joints
            qpos[23:24] left gripper pair
            qpos[25:31] right arm joints
            qpos[31:33] right gripper pair
        """
        # Base: wheel angular velocities -> body-frame (v, w)
        omega_left = self._data.qvel[MB_MUJOCO_QVEL_LEFT_WHEEL]
        omega_right = self._data.qvel[MB_MUJOCO_QVEL_RIGHT_WHEEL]
        v, w = wheels_to_base(omega_left, omega_right,
                              WHEEL_RADIUS, WHEEL_TRACK)
        self._observation[MB_IDX_BASE] = [v, w]

        # Left arm
        self._observation[MB_IDX_LEFT_ARM] = self._data.qpos[MB_MUJOCO_QPOS_LEFT_ARM]
        self._observation[MB_IDX_LEFT_GRIP] = (
            self._data.qpos[MB_MUJOCO_QPOS_LEFT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Right arm
        self._observation[MB_IDX_RIGHT_ARM] = self._data.qpos[MB_MUJOCO_QPOS_RIGHT_ARM]
        self._observation[MB_IDX_RIGHT_GRIP] = (
            self._data.qpos[MB_MUJOCO_QPOS_RIGHT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)
