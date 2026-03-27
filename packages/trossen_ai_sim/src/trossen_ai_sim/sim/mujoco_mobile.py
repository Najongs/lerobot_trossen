"""MuJoCo simulation for Trossen Mobile AI platform."""

import mujoco
import numpy as np

from trossen_ai_sim.core.constants import (
    TASKS_DIR,
    ACTION_DIM,
    MUJOCO_DIM,
    CAMERA_HEIGHT,
    CAMERA_NAMES,
    CAMERA_WIDTH,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    WHEEL_RADIUS,
    WHEEL_TRACK,
    IDX_BASE,
    IDX_LEFT_ARM,
    IDX_LEFT_GRIP,
    IDX_RIGHT_ARM,
    IDX_RIGHT_GRIP,
    MJ_IDX_BASE,
    MJ_IDX_LEFT_ARM,
    MJ_IDX_LEFT_GRIP,
    MJ_IDX_RIGHT_ARM,
    MJ_IDX_RIGHT_GRIP,
    MJ_QPOS_LEFT_ARM,
    MJ_QPOS_LEFT_GRIP,
    MJ_QPOS_RIGHT_ARM,
    MJ_QPOS_RIGHT_GRIP,
)
from trossen_ai_sim.core.base_kinematics import quat_to_yaw, world_to_body

MODEL_XML = TASKS_DIR / "mobile_transfer_cube.xml"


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
        self._data.ctrl[:] = self._mj_ctrl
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
        """Convert 16-D action -> 16-D MuJoCo ctrl.

        Base: body-frame (v, w) -> differential drive wheel angular velocities
        Arms: direct pass-through
        Grippers: single value (equality constraint links L/R carriages)
        """
        # Base: differential drive  ω = (v ± w·L/2) / R
        v_lin = self._action[IDX_BASE][0]
        v_ang = self._action[IDX_BASE][1]
        omega_left = (v_lin - v_ang * WHEEL_TRACK / 2.0) / WHEEL_RADIUS
        omega_right = (v_lin + v_ang * WHEEL_TRACK / 2.0) / WHEEL_RADIUS
        self._mj_ctrl[MJ_IDX_BASE] = [omega_left, omega_right]

        # Left arm + gripper
        self._mj_ctrl[MJ_IDX_LEFT_ARM] = self._action[IDX_LEFT_ARM]
        self._mj_ctrl[MJ_IDX_LEFT_GRIP] = self._action[IDX_LEFT_GRIP]

        # Right arm + gripper
        self._mj_ctrl[MJ_IDX_RIGHT_ARM] = self._action[IDX_RIGHT_ARM]
        self._mj_ctrl[MJ_IDX_RIGHT_GRIP] = self._action[IDX_RIGHT_GRIP]

    def _state_to_obs(self) -> None:
        """Convert MuJoCo state -> 16-D observation.

        Base: freejoint world-frame qvel -> body-frame (v, w)
        Arms: joint positions pass-through
        Grippers: raw position -> normalized [0, 1]

        Qpos layout (freejoint model):
            qpos[0:7]   freejoint (xyz + quat wxyz)
            qpos[7]     left_wheel,  qpos[8] right_wheel
            qpos[9:17]  caster joints (8 total)
            qpos[17:23] left arm joints
            qpos[24]    left gripper (left_carriage)
            qpos[25:31] right arm joints
            qpos[32]    right gripper (left_carriage)
        """
        # Base: world -> body  (freejoint: qvel[0:3]=linear, qvel[3:6]=angular)
        vx, vy = self._data.qvel[0], self._data.qvel[1]
        wz = self._data.qvel[5]
        qw, qx, qy, qz = self._data.qpos[3:7]
        theta = quat_to_yaw(qw, qx, qy, qz)
        v, w = world_to_body(vx, vy, wz, theta)
        self._observation[IDX_BASE] = [v, w]

        # Left arm
        self._observation[IDX_LEFT_ARM] = self._data.qpos[MJ_QPOS_LEFT_ARM]
        self._observation[IDX_LEFT_GRIP] = (
            self._data.qpos[MJ_QPOS_LEFT_GRIP] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Right arm
        self._observation[IDX_RIGHT_ARM] = self._data.qpos[MJ_QPOS_RIGHT_ARM]
        self._observation[IDX_RIGHT_GRIP] = (
            self._data.qpos[MJ_QPOS_RIGHT_GRIP] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)
