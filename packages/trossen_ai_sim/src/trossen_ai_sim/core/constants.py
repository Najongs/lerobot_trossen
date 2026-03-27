"""Constants for Trossen AI platforms (Mobile AI + Stationary AI).

Consolidates parameters from:
  - gym-mobile-aloha constants (joint names, action names)
  - sim.py / teleop.py (camera, IK, base control params)

Mobile AI constants use bare names (ACTION_DIM, IDX_*, MJ_IDX_*).
Stationary AI constants use ST_ prefix (ST_ACTION_DIM, ST_IDX_*, ST_MJ_IDX_*).
"""

from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Project root: kiro-mobile-ai-sim/
PROJECT_ROOT = Path(__file__).resolve().parents[5]
ASSETS_DIR = PROJECT_ROOT / "assets"
TASKS_DIR = ASSETS_DIR / "tasks"
ROBOTS_DIR = ASSETS_DIR / "robots"
URDF_PATH = ROBOTS_DIR / "wxai" / "wxai_base.urdf"
ST_USD_PATH = ROBOTS_DIR / "stationary_ai" / "stationary_ai.usd"

# ---------------------------------------------------------------------------
# Simulation timing
# ---------------------------------------------------------------------------
DT = 0.02  # control timestep (50Hz). Different from model.opt.timestep


# ---------------------------------------------------------------------------
# Camera parameters
# ---------------------------------------------------------------------------
CAMERA_NAMES = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30


# ---------------------------------------------------------------------------
# Action / observation dimensions
# ---------------------------------------------------------------------------
# Action space: 2(base) + 6(left arm) + 1(left gripper) + 6(right arm) + 1(right gripper) = 16
ACTION_DIM = 16
BASE_ACTION_DIM = 2
ARM_ACTION_DIM = 6
GRIPPER_ACTION_DIM = 1

# MuJoCo control space: 2(wheels) + 6(left arm) + 1(left gripper) + 6(right arm) + 1(right gripper)
# Gripper L/R carriages linked by equality constraint → one actuator per gripper.
MUJOCO_DIM = 16
BASE_MUJOCO_DIM = 2

# Differential-drive wheel geometry (from mobile_ai.xml)
# ω_left  = (v - ω_z × WHEEL_TRACK/2) / WHEEL_RADIUS  [rad/s]
# ω_right = (v + ω_z × WHEEL_TRACK/2) / WHEEL_RADIUS  [rad/s]
WHEEL_RADIUS = 0.085   # m  (wheel collision sphere size)
WHEEL_TRACK = 0.384   # m  (2 × 0.192, wheel Y-axis offset)

# Isaac base dim: Caster wheels + swivel (4+4=8), Drive wheels (L/R) (1+1=2)
ISAAC_DIM = 26
BASE_ISAAC_DIM = 10

# ---------------------------------------------------------------------------
# Action vector layout:  [base(2) | left_arm(6) | left_grip(1) | right_arm(6) | right_grip(1)]
# base = [x.vel (m/s), theta.vel (rad/s)] in body frame  ← matches HW set_cmd_vel()
# ---------------------------------------------------------------------------
# fmt: off
IDX_BASE        = slice(0, 2)    # action[0:2]
IDX_LEFT_ARM    = slice(2, 8)    # action[2:8]
IDX_LEFT_GRIP   = 8              # action[8]
IDX_RIGHT_ARM   = slice(9, 15)   # action[9:15]
IDX_RIGHT_GRIP  = 15             # action[15]
# fmt: on

# MuJoCo ctrl layout: [left_wheel | right_wheel | left_arm(6) | left_grip | right_arm(6) | right_grip]
# fmt: off
MJ_IDX_BASE       = slice(0, 2)    # ctrl[0:2]  — wheel angular velocities [rad/s]
MJ_IDX_LEFT_ARM   = slice(2, 8)    # ctrl[2:8]
MJ_IDX_LEFT_GRIP  = 8              # ctrl[8]
MJ_IDX_RIGHT_ARM  = slice(9, 15)   # ctrl[9:15]
MJ_IDX_RIGHT_GRIP = 15             # ctrl[15]
# fmt: on

# MuJoCo qpos layout (freejoint model):
#   [0:7]  freejoint (xyz + quat wxyz)
#   [7]    left_wheel,  [8]  right_wheel
#   [9:17] casters (4 swivel + 4 wheel joints)
#   [17:23] follower_left_joint_0..5
#   [23]   follower_left_right_carriage_joint
#   [24]   follower_left_left_carriage_joint  ← gripper actuator target
#   [25:31] follower_right_joint_0..5
#   [31]   follower_right_right_carriage_joint
#   [32]   follower_right_left_carriage_joint ← gripper actuator target
# fmt: off
MJ_QPOS_LEFT_ARM   = slice(17, 23)
MJ_QPOS_LEFT_GRIP  = 24             # follower_left_left_carriage_joint
MJ_QPOS_RIGHT_ARM  = slice(25, 31)
MJ_QPOS_RIGHT_GRIP = 32             # follower_right_left_carriage_joint
# Full 8-DOF arm slices (6 joints + 2 gripper carriages) used by IK solver
MJ_QPOS_LEFT_FULL  = slice(17, 25)  # follower_left_joint_0..5 + carriages
MJ_QPOS_RIGHT_FULL = slice(25, 33)  # follower_right_joint_0..5 + carriages
# fmt: on

# ---------------------------------------------------------------------------
# Joint names (for LeRobot schema / observation labels)
# ---------------------------------------------------------------------------
BASE_JOINT_NAMES = [
    "x.vel",
    "theta.vel",
]

ARM_JOINT_NAMES = [
    "left_joint_0.pos",
    "left_joint_1.pos",
    "left_joint_2.pos",
    "left_joint_3.pos",
    "left_joint_4.pos",
    "left_joint_5.pos",
    "left_left_carriage_joint.pos",
    "right_joint_0.pos",
    "right_joint_1.pos",
    "right_joint_2.pos",
    "right_joint_3.pos",
    "right_joint_4.pos",
    "right_joint_5.pos",
    "right_left_carriage_joint.pos",
]

ALL_JOINT_NAMES = BASE_JOINT_NAMES + ARM_JOINT_NAMES  # 16 names


# ---------------------------------------------------------------------------
# Start Configuration
# ---------------------------------------------------------------------------
START_BASE_POSE = [0.0, 0.0, 0.0]
START_ARM_POSE = [
    0.0,    # left joint_0
    0.0,    # left joint_1
    0.0,    # left joint_2
    0.0,    # left joint_3
    0.0,    # left joint_4
    0.0,    # left joint_5
    0.02,   # left gripper
    -0.02,  # left gripper
    0.0,    # right joint_0
    0.0,    # right joint_1
    0.0,    # right joint_2
    0.0,    # right joint_3
    0.0,    # right joint_4
    0.0,    # right joint_5
    0.02,   # right gripper
    -0.02,  # right gripper
]
START_ROBOT_POSE = np.concatenate([START_BASE_POSE, START_ARM_POSE])

# ---------------------------------------------------------------------------
# Joint limits
# @url: https://docs.trossenrobotics.com/trossen_arm/main/specifications/wxai.html
# ---------------------------------------------------------------------------
JOINT_LIMITS = np.array([
    # [min_pos, max_pos, max_vel, max_effort]
    [-3.1416,  3.1416, 6.2832, 27.0],  # joint_0
    [0.0,     3.1416, 6.2832, 27.0],   # joint_1
    [0.0,     2.3562, 6.2832, 27.0],   # joint_2
    [-1.5708,  1.5708, 9.4248,  7.0],  # joint_3
    [-1.5708,  1.5708, 9.4248,  7.0],  # joint_4
    [-3.1416,  3.1416, 9.4248,  7.0],  # joint_5
])

JOINT_POS_MIN = JOINT_LIMITS[:, 0]
JOINT_POS_MAX = JOINT_LIMITS[:, 1]
JOINT_VEL_MAX = JOINT_LIMITS[:, 2]
JOINT_TAU_MAX = JOINT_LIMITS[:, 3]


# ---------------------------------------------------------------------------
# Gripper parameters
# ---------------------------------------------------------------------------
# MuJoCo gripper prismatic joint range (meters)
GRIPPER_OPEN = 0.04
GRIPPER_CLOSE = 0.005

# Teleop gripper command range (wider than sim, from teleop.py)
# TELEOP_GRIPPER_OPEN = 0.044
# TELEOP_GRIPPER_CLOSE = 0.01


def normalize_gripper(pos: float) -> float:
    """MuJoCo gripper position → normalized [0, 1] (0=close, 1=open)."""
    return (pos - GRIPPER_CLOSE) / (GRIPPER_OPEN - GRIPPER_CLOSE)


def normalize_gripper_vel(vel: float) -> float:
    """MuJoCo gripper velocity → normalized [0, 1] (0=close, 1=open)."""
    return vel / (GRIPPER_OPEN - GRIPPER_CLOSE)


def unnormalize_gripper(norm: float) -> float:
    """Normalized [0, 1] → MuJoCo gripper position."""
    return norm * (GRIPPER_OPEN - GRIPPER_CLOSE) + GRIPPER_CLOSE


# ---------------------------------------------------------------------------
# Base control parameters (from C++ teleop + teleop.py)
# ---------------------------------------------------------------------------
BASE_LIN_VEL_MAX = 1.0
BASE_ANG_VEL_MAX = 1.0
BASE_LIN_SCALE = 0.5       # keyboard linear speed
BASE_ANG_SCALE = 0.3       # keyboard angular speed
BASE_SMOOTHING_ALPHA = 0.1  # exponential filter coefficient

# ---------------------------------------------------------------------------
# IK parameters
# ---------------------------------------------------------------------------
IK_DAMPING = 0.05
IK_SCALE = 1.0
IK_LIN_SCALE = 0.1   # joystick linear velocity scaling
IK_ANG_SCALE = 0.2   # joystick angular velocity scaling


# ===========================================================================
# Stationary AI platform constants
# ===========================================================================

# ---------------------------------------------------------------------------
# Camera parameters (Stationary AI)
# ---------------------------------------------------------------------------
ST_CAMERA_NAMES = ["cam_high", "cam_low",
                   "cam_left_wrist", "cam_right_wrist"]

# ---------------------------------------------------------------------------
# Action / observation dimensions (Stationary AI — no base)
# ---------------------------------------------------------------------------
# Action space: 6(left arm) + 1(left gripper) + 6(right arm) + 1(right gripper) = 14
ST_ACTION_DIM = 14

# MuJoCo control space: 6(left arm) + 1(left gripper) + 6(right arm) + 1(right gripper) = 14
# Gripper L/R carriages are linked via equality constraint, so only one actuator per gripper.
ST_MUJOCO_DIM = 14

# ---------------------------------------------------------------------------
# Action vector layout (Stationary AI):
#   [left_arm(6) | left_grip(1) | right_arm(6) | right_grip(1)]
# ---------------------------------------------------------------------------
# fmt: off
ST_IDX_LEFT_ARM    = slice(0, 6)    # action[0:6]
ST_IDX_LEFT_GRIP   = 6              # action[6]
ST_IDX_RIGHT_ARM   = slice(7, 13)   # action[7:13]
ST_IDX_RIGHT_GRIP  = 13             # action[13]
# fmt: on

# MuJoCo ctrl layout (Stationary AI):
#   [left_arm(6) | left_grip(1) | right_arm(6) | right_grip(1)]
# fmt: off
ST_MJ_IDX_LEFT_ARM   = slice(0, 6)    # ctrl[0:6]
ST_MJ_IDX_LEFT_GRIP  = 6              # ctrl[6]
ST_MJ_IDX_RIGHT_ARM  = slice(7, 13)   # ctrl[7:13]
ST_MJ_IDX_RIGHT_GRIP = 13             # ctrl[13]
# fmt: on

# ---------------------------------------------------------------------------
# Joint names (Stationary AI — for LeRobot schema)
# ---------------------------------------------------------------------------
ST_ARM_JOINT_NAMES = [
    "left_joint_0.pos",
    "left_joint_1.pos",
    "left_joint_2.pos",
    "left_joint_3.pos",
    "left_joint_4.pos",
    "left_joint_5.pos",
    "left_left_carriage_joint.pos",
    "right_joint_0.pos",
    "right_joint_1.pos",
    "right_joint_2.pos",
    "right_joint_3.pos",
    "right_joint_4.pos",
    "right_joint_5.pos",
    "right_left_carriage_joint.pos",
]


# ===========================================================================
# Isaac Sim Stationary AI constants
# ===========================================================================

# ---------------------------------------------------------------------------
# Isaac DOF layout (interleaved left/right arms + gripper block)
# ---------------------------------------------------------------------------
# fmt: off
ST_ISAAC_IDX_LEFT_ARM    = [0, 2, 4, 6, 8, 10]
ST_ISAAC_IDX_RIGHT_ARM   = [1, 3, 5, 7, 9, 11]
ST_ISAAC_IDX_LEFT_GRIP_L = 12
ST_ISAAC_IDX_LEFT_GRIP_R = 13
ST_ISAAC_IDX_RIGHT_GRIP_L = 14
ST_ISAAC_IDX_RIGHT_GRIP_R = 15
# fmt: on

# Isaac interleaved DOFs → sequential teleop qpos layout (16-D)
# teleop expects: [left_arm(6), left_grip_L, left_grip_R, right_arm(6), right_grip_L, right_grip_R]
ST_ISAAC_TO_SEQUENTIAL = [0, 2, 4, 6, 8, 10, 12, 13, 1, 3, 5, 7, 9, 11, 14, 15]

# Default DOF positions (all arms at 0, all grippers open at 0.044)
ST_ISAAC_DEFAULT_DOF = [0.0] * 12 + [0.044] * 4

# USD asset path (defined in Paths section above)
