"""Unicycle base kinematics for Trossen Mobile AI platform.

Handles body-frame ↔ world-frame velocity conversion for the mobile base.

The mobile base uses a unicycle model:
  - Body frame:   (v, w)       — linear velocity forward, angular velocity
  - World frame:  (vx, vy, wz) — velocities in MuJoCo global frame

The yaw angle (theta) from MuJoCo qpos[2] (measured yaw, not desired)
is used for the rotation.

Coordinate frames:
  - World frame: MuJoCo global frame (x-forward at theta=0)
  - Body frame:  x-forward along robot heading
"""

import math


def body_to_world(v: float, w: float, theta: float) -> tuple[float, float, float]:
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
    """World-frame (vx, vy, wz) → body-frame (v, w).

    Args:
        vx, vy, wz: velocities in world frame
        theta:      current base yaw angle (rad)

    Returns:
        (v, w) in body frame.
    """
    v = vx * math.cos(theta) + vy * math.sin(theta)
    return v, wz
