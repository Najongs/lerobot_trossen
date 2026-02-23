"""Damped Least-Squares IK solver for WidowX AI arms.

Uses Pinocchio for FK and Jacobian computation. Each ArmIK instance
manages one 6-DOF arm (left or right) with a desired end-effector pose
that is integrated from twist commands.

Usage:
    ik = ArmIK()
    ik.init_from_joints(q_obs_8d)          # 8-D: 6 joints + 2 gripper
    q_des_6d = ik.update(q_obs_8d, twist_6d, dt)
"""

import math

import numpy as np
import pinocchio as pin

from trossen_ai_sim.core.constants import IK_DAMPING, IK_SCALE, URDF_PATH
from trossen_ai_sim.core.orientation import (
    integrate_quat,
    quat_conjugate,
    quat_multiply,
    quat_to_rotation,
    rotation_to_quat,
)


class ArmIK:
    """Pinocchio-based DLS IK solver for one 6-DOF arm.

    Maintains a desired end-effector pose that is incrementally updated
    by twist commands. The IK error is computed as the difference between
    the desired pose and the current FK pose, then solved via DLS.

    Args:
        urdf_path: Path to the arm URDF file.
        ee_frame:  Name of the end-effector frame in the URDF.
        damping:   DLS damping factor (lambda).
        scale:     IK step scale factor.
    """

    # * ----- Constructor --------------------------------------------------------------------------
    def __init__(
        self,
        urdf_path: str = str(URDF_PATH),
        ee_frame: str = "ee_gripper_link",
        damping: float = IK_DAMPING,
        scale: float = IK_SCALE,
    ):
        self._model = pin.buildModelFromUrdf(urdf_path)
        self._data = self._model.createData()
        self._ee_frame_id = self._model.getFrameId(ee_frame)
        self._damping = damping
        self._scale = scale

        # Joint configuration: 6 revolute + 2 prismatic (gripper)
        self._q = np.zeros(self._model.nq)

        # Desired EE pose (set on first init)
        self._p_des = np.zeros(3)
        self._quat_des = np.array([0.0, 0.0, 0.0, 1.0])  # [x, y, z, w]

        # Current EE pose (from FK)
        self._p_cur = np.zeros(3)
        self._R_cur = np.eye(3)

        self._initialized = False

    # * ----- Getters ------------------------------------------------------------------------------
    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def ee_position(self) -> np.ndarray:
        """Current EE position from FK (read-only copy)."""
        return self._p_cur.copy()

    @property
    def ee_rotation(self) -> np.ndarray:
        """Current EE rotation matrix from FK (read-only copy)."""
        return self._R_cur.copy()

    @property
    def desired_position(self) -> np.ndarray:
        """Desired EE position (read-only copy)."""
        return self._p_des.copy()

    @property
    def desired_quaternion(self) -> np.ndarray:
        """Desired EE quaternion [x, y, z, w] (read-only copy)."""
        return self._quat_des.copy()

    # * ----- Methods (Internal) -------------------------------------------------------------------
    def _compute_fk(self) -> None:
        """Run FK and update current EE pose."""
        pin.forwardKinematics(self._model, self._data, self._q)
        pin.updateFramePlacements(self._model, self._data)
        oMf = self._data.oMf[self._ee_frame_id]
        self._p_cur = oMf.translation.copy()
        self._R_cur = oMf.rotation.copy()

    def _compute_error(self) -> np.ndarray:
        """Compute 6D pose error between desired and current."""
        pos_error = self._p_des - self._p_cur

        q_current = rotation_to_quat(self._R_cur)
        q_error = quat_multiply(self._quat_des, quat_conjugate(q_current))
        ori_error = q_error[:3] * \
            math.copysign(1.0, q_error[3])  # shortest path

        return np.concatenate([pos_error, ori_error])

    def _solve_dls(self, jacobian: np.ndarray, error: np.ndarray) -> np.ndarray:
        """Solve Damped Least-Squares: dq = s * J^T (JJ^T + lambda^2 I)^{-1} e."""
        damping_matrix = np.eye(6) * (self._damping ** 2)
        JJT = jacobian @ jacobian.T + damping_matrix
        return self._scale * jacobian.T @ np.linalg.solve(JJT, error)

    # * ----- Methods (Public) ---------------------------------------------------------------------
    def init_from_joints(self, q_obs: np.ndarray) -> None:
        """Initialize desired pose from observed joint angles.

        Args:
            q_obs: 8D joint observation (6 revolute + 2 gripper prismatic).
        """
        self._q[:] = q_obs
        self._compute_fk()
        self._p_des = self._p_cur.copy()
        self._quat_des = rotation_to_quat(self._R_cur)
        self._initialized = True

    def update(self, q_obs: np.ndarray, twist: np.ndarray, dt: float) -> np.ndarray:
        """Run one IK step: integrate desired pose by twist, solve DLS.

        Args:
            q_obs: current 8D joint observation (6 joints + 2 gripper).
            twist: desired EE twist [vx, vy, vz, wx, wy, wz] in world frame.
            dt:    time step (seconds).

        Returns:
            6D desired joint angles (excludes gripper).
        """
        self._q[:] = q_obs
        self._compute_fk()

        if not self._initialized:
            self.init_from_joints(q_obs)
            return self._q[:6].copy()

        # Integrate desired pose with twist
        self._p_des += twist[:3] * dt
        self._quat_des = integrate_quat(self._quat_des, twist[3:], dt)

        # Compute Jacobian (6 x nv), take first 6 columns for 6-DOF joints
        pin.computeJointJacobians(self._model, self._data, self._q)
        J_full = pin.getFrameJacobian(
            self._model, self._data, self._ee_frame_id, pin.LOCAL_WORLD_ALIGNED
        )
        jacobian = J_full[:, :6]

        error = self._compute_error()
        delta_q = self._solve_dls(jacobian, error)

        return self._q[:6] + delta_q
