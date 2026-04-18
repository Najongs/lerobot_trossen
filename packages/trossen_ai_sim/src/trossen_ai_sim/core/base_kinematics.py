"""Unicycle base kinematics for Trossen Mobile AI platform.

Handles body-frame ↔ world-frame velocity conversion for the mobile base.

The mobile base uses a unicycle model:
  - Body frame:   (v, w)       — linear velocity forward, angular velocity
  - World frame:  (vx, vy, wz) — velocities in MuJoCo global frame

The yaw angle (theta) is extracted from the freejoint quaternion in qpos[3:7]
using quat_to_yaw(), then passed to these functions.

Coordinate frames:
  - World frame: MuJoCo global frame (x-forward at theta=0)
  - Body frame:  x-forward along robot heading
"""

import math


def quat_to_yaw(qw: float, qx: float, qy: float, qz: float) -> float:
    """Extract yaw angle from a unit quaternion (MuJoCo freejoint convention).

    Args:
        qw, qx, qy, qz: quaternion components (MuJoCo stores as w,x,y,z in qpos)

    Returns:
        yaw angle in radians
    """
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def body_to_world(v: float, w: float, theta: float) -> tuple[float, float, float]:
    # TODO: remove
    """Body-frame (v, w) → world-frame (vx, vy, wz).

    Args:
        v:     linear velocity in body x-direction
        w:     angular velocity (yaw rate)
        theta: current base yaw angle (rad)

    Returns:
        (vx, vy, wz) in world frame.
    """
    vx = v * math.cos(theta)
    vy = v * math.sin(theta)
    return vx, vy, w


def world_to_body(vx: float, vy: float, wz: float, theta: float) -> tuple[float, float]:
    # TODO: remove
    """World-frame (vx, vy, wz) → body-frame (v, w).

    Args:
        vx, vy, wz: velocities in world frame
        theta:      current base yaw angle (rad)

    Returns:
        (v, w) in body frame.
    """
    v = vx * math.cos(theta) + vy * math.sin(theta)
    return v, wz


def base_to_wheels(
    v: float, w: float, wheel_radius: float, wheel_track: float
) -> tuple[float, float]:
    """Body-frame (v, w) → wheel angular velocities via differential drive.

    Args:
        v:           linear velocity (m/s)
        w:           angular velocity (rad/s)
        wheel_radius: wheel radius (m)
        wheel_track:  distance between left and right wheels (m)

    Returns:
        (omega_left, omega_right) in rad/s
    """
    omega_left = (v - w * wheel_track / 2.0) / wheel_radius
    omega_right = (v + w * wheel_track / 2.0) / wheel_radius
    return omega_left, omega_right


def wheels_to_base(
    omega_left: float, omega_right: float, wheel_radius: float, wheel_track: float
) -> tuple[float, float]:
    """Wheel angular velocities → body-frame (v, w) via differential drive (inverse).

    Args:
        omega_left, omega_right: wheel angular velocities (rad/s)
        wheel_radius: wheel radius (m)
        wheel_track:  distance between left and right wheels (m)

    Returns:
        (v, w) — linear velocity (m/s) and angular velocity (rad/s)
    """
    v = (omega_left + omega_right) * wheel_radius / 2.0
    w = (omega_right - omega_left) * wheel_radius / wheel_track
    return v, w
