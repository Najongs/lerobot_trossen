"""Quaternion and rotation utilities.

All quaternions use [x, y, z, w] convention (matching Pinocchio / ROS).

Ported from C++ orientation_tools.hpp.
"""

import math

import numpy as np


def euler_to_quat(rpy: np.ndarray) -> np.ndarray:
    """Euler ZYX (roll, pitch, yaw) → quaternion [x, y, z, w]."""
    cr, sr = np.cos(rpy[0]/2), np.sin(rpy[0]/2)
    cp, sp = np.cos(rpy[1]/2), np.sin(rpy[1]/2)
    cy, sy = np.cos(rpy[2]/2), np.sin(rpy[2]/2)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    return np.array([qx, qy, qz, qw])


def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """Quaternion [x, y, z, w] → 3x3 rotation matrix."""
    n = np.linalg.norm(q)
    if n < 1e-10:
        return np.eye(3)
    q = q / n
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, zx = x * y, y * z, z * x
    wx, wy, wz_ = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz_), 2 * (zx + wy)],
        [2 * (xy + wz_), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (zx - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ])


def rotation_to_quat(R: np.ndarray) -> np.ndarray:
    """3x3 rotation matrix → quaternion [x, y, z, w] (Shepperd's method)."""
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions [x, y, z, w]."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternion) [x, y, z, w] → [-x, -y, -z, w]."""
    return np.array([-q[0], -q[1], -q[2], q[3]])


def integrate_quat(q: np.ndarray, omega_world: np.ndarray, dt: float) -> np.ndarray:
    """Integrate quaternion with world-frame angular velocity.

    Matches C++ orientation_tools::get_new_quaternion:
    transforms omega from world to body frame, then computes dq/dt.

    Args:
        q:           quaternion [x, y, z, w]
        omega_world: angular velocity in world frame (3D)
        dt:          time step

    Returns:
        Updated unit quaternion [x, y, z, w].
    """
    q = q / np.linalg.norm(q)
    x, y, z, w = q

    # Quaternion multiplication matrix Q (4x4)
    Q = np.array([
        [w, -x, -y, -z],
        [x,  w, -z,  y],
        [y,  z,  w, -x],
        [z, -y,  x,  w],
    ])

    # Transform omega from world to body frame
    R_wb = quat_to_rotation(q)
    omega_b = R_wb.T @ omega_world

    omega_b_vec = np.array([0.0, omega_b[0], omega_b[1], omega_b[2]])
    q_dot = 0.5 * Q @ omega_b_vec
    # q_dot is [w_dot, x_dot, y_dot, z_dot] → reorder to [x, y, z, w]
    dq = np.array([q_dot[1], q_dot[2], q_dot[3], q_dot[0]])

    q_new = q + dq * dt
    n = np.linalg.norm(q_new)
    if n < 1e-10:
        return q
    return q_new / n
