"""MuJoCo simulation for Trossen Stationary AI (bimanual) platform."""

import mujoco
import numpy as np

from trossen_ai_sim.core.constants import (
    ST_ACTION_DIM,
    ST_CAMERA_NAMES,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    ST_IDX_LEFT_ARM,
    ST_IDX_LEFT_GRIP,
    ST_IDX_RIGHT_ARM,
    ST_IDX_RIGHT_GRIP,
    ST_MUJOCO_QPOS_LEFT_ARM,
    ST_MUJOCO_QPOS_LEFT_GRIP_L,
    ST_MUJOCO_QPOS_RIGHT_ARM,
    ST_MUJOCO_QPOS_RIGHT_GRIP_L,
    ST_MUJOCO_QPOS_SEQUENTIAL,
    ST_MUJOCO_CTRL_LEFT_ARM,
    ST_MUJOCO_CTRL_LEFT_GRIP,
    ST_MUJOCO_CTRL_RIGHT_ARM,
    ST_MUJOCO_CTRL_RIGHT_GRIP,
)


class MuJoCoStationaryAI:
    """MuJoCo simulation wrapper for Trossen Stationary AI.

    Handles:
    - 14-D action -> 14-D MuJoCo ctrl (1:1, gripper L/R linked by equality constraint)
    - 16-D MuJoCo qpos -> 14-D observation conversion
    - Camera rendering (4 cameras)
    - Physics stepping
    """

    # * ----- Constructor --------------------------------------------------------------------------

    def __init__(self, model_path: str):
        self._model = mujoco.MjModel.from_xml_path(str(model_path))
        self._data = mujoco.MjData(self._model)

        self._action = np.zeros(ST_ACTION_DIM)
        self._mj_ctrl = np.zeros(ST_ACTION_DIM)
        self._observation = np.zeros(ST_ACTION_DIM)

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
        """Current 16-D joint positions in sequential layout (teleop-compatible, matched to URDF).

        Layout: [left_arm(6), left_grip_L, left_grip_R,
            right_arm(6), right_grip_L, right_grip_R]
        """
        return self._data.qpos[ST_MUJOCO_QPOS_SEQUENTIAL]

    @property
    def dt(self) -> float:
        """Physics timestep in seconds."""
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
        self._data.ctrl[:] = self._mj_ctrl
        mujoco.mj_step(self._model, self._data)
        self._state_to_obs()

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render all cameras and return RGB images."""
        images: dict[str, np.ndarray] = {}
        for name in ST_CAMERA_NAMES:
            self._renderer.update_scene(self._data, camera=name)
            images[name] = self._renderer.render().copy()
        return images

    def set_object_pose(self, name: str, pose: np.ndarray) -> None:
        """Set object free-joint pose.

        Args:
            name: Free joint name in the MJCF (e.g. "red_box_joint").
            pose: [x, y, z, qx, qy, qz, qw] (Pinocchio convention).
        """
        pos = pose[:3]
        qx, qy, qz, qw = pose[3:]
        # MuJoCo free joint qpos: [x, y, z, qw, qx, qy, qz]
        self._data.joint(name).qpos[:] = [*pos, qw, qx, qy, qz]
        mujoco.mj_forward(self._model, self._data)

    # * ----- Methods (Private) --------------------------------------------------------------------

    def _action_to_ctrl(self) -> None:
        """Convert 14-D action -> 14-D MuJoCo ctrl (1:1 mapping).

        Gripper L/R carriages are linked by equality constraint, so one actuator suffices.
        """
        # Left arm + gripper (ctrl layout == action layout: direct pass-through)
        self._mj_ctrl[ST_MUJOCO_CTRL_LEFT_ARM] = self._action[ST_IDX_LEFT_ARM]
        self._mj_ctrl[ST_MUJOCO_CTRL_LEFT_GRIP] = self._action[ST_IDX_LEFT_GRIP]

        # Right arm + gripper
        self._mj_ctrl[ST_MUJOCO_CTRL_RIGHT_ARM] = self._action[ST_IDX_RIGHT_ARM]
        self._mj_ctrl[ST_MUJOCO_CTRL_RIGHT_GRIP] = self._action[ST_IDX_RIGHT_GRIP]

    def _state_to_obs(self) -> None:
        """Convert MuJoCo state -> 14-D observation.

        Arms: joint positions pass-through
        Grippers: raw position -> normalized [0, 1]

        MuJoCo qpos layout:
            qpos[0:6]   left arm joints
            qpos[6:8]   left gripper pair
            qpos[8:14]  right arm joints
            qpos[14:16] right gripper pair
        """
        # Left arm
        self._observation[ST_IDX_LEFT_ARM] = self._data.qpos[ST_MUJOCO_QPOS_LEFT_ARM]
        self._observation[ST_IDX_LEFT_GRIP] = (
            self._data.qpos[ST_MUJOCO_QPOS_LEFT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Right arm
        self._observation[ST_IDX_RIGHT_ARM] = self._data.qpos[ST_MUJOCO_QPOS_RIGHT_ARM]
        self._observation[ST_IDX_RIGHT_GRIP] = (
            self._data.qpos[ST_MUJOCO_QPOS_RIGHT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)
