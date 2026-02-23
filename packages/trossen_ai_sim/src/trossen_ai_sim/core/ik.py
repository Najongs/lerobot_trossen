"""Damped Least-Squares IK solver for WidowX AI arms.

Uses Pinocchio for FK and Jacobian computation. Each ArmIK instance
manages one 6-DOF arm (left or right) with a desired end-effector pose
that is integrated from twist commands.

Ported from:
  - C++ mobile_aloha_teleop.cpp (DLS IK, quaternion integration)
  - Python teleop.py ArmIK class

Usage:
    ik = ArmIK()
    ik.init_from_joints(q_obs_8d)          # 8D: 6 joints + 2 gripper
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

    def __init__(
        self,
        urdf_path: str = str(URDF_PATH),
        ee_frame: str = "ee_gripper_link",
        damping: float = IK_DAMPING,
        scale: float = IK_SCALE,
    ):
        self.model = pin.buildModelFromUrdf(urdf_path)
        self.data = self.model.createData()
        self.ee_frame_id = self.model.getFrameId(ee_frame)
        self.damping = damping
        self.scale = scale

        # Joint configuration: 6 revolute + 2 prismatic (gripper)
        self.q = np.zeros(self.model.nq)

        # Desired EE pose (set on first init)
        self.p_des = np.zeros(3)
        self.quat_des = np.array([0.0, 0.0, 0.0, 1.0])  # [x, y, z, w]

        # Current EE pose (from FK)
        self.p_cur = np.zeros(3)
        self.R_cur = np.eye(3)

        self._initialized = False

    def _compute_fk(self):
        """Run FK and update current EE position/rotation."""
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        oMf = self.data.oMf[self.ee_frame_id]
        self.p_cur = oMf.translation.copy()
        self.R_cur = oMf.rotation.copy()

    def init_from_joints(self, q_obs: np.ndarray):
        """Initialize desired pose from observed joint angles.

        Args:
            q_obs: 8D joint observation (6 revolute + 2 gripper prismatic).
        """
        self.q[:] = q_obs
        self._compute_fk()
        self.p_des = self.p_cur.copy()
        self.quat_des = rotation_to_quat(self.R_cur)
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
        self.q[:] = q_obs
        self._compute_fk()

        if not self._initialized:
            self.init_from_joints(q_obs)
            return self.q[:6].copy()

        # Integrate desired pose with twist
        self.p_des += twist[:3] * dt
        self.quat_des = integrate_quat(self.quat_des, twist[3:], dt)

        # Compute Jacobian (6 x nv), take first 6 columns for 6-DOF joints
        pin.computeJointJacobians(self.model, self.data, self.q)
        J_full = pin.getFrameJacobian(
            self.model, self.data, self.ee_frame_id, pin.LOCAL_WORLD_ALIGNED
        )
        J = J_full[:, :6]

        # 6D error: position + orientation
        pos_error = self.p_des - self.p_cur

        q_current = rotation_to_quat(self.R_cur)
        q_error = quat_multiply(self.quat_des, quat_conjugate(q_current))
        ori_error = q_error[:3] * \
            math.copysign(1.0, q_error[3])  # shortest path

        error = np.concatenate([pos_error, ori_error])

        # Damped Least-Squares: dq = s * J^T (JJ^T + lambda^2 I)^{-1} e
        damping_matrix = np.eye(6) * (self.damping ** 2)
        JJT = J @ J.T + damping_matrix
        delta_q = self.scale * J.T @ np.linalg.solve(JJT, error)

        return self.q[:6] + delta_q
