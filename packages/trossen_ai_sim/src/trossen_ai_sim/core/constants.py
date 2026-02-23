"""Constants for Trossen Mobile AI platform.

Consolidates parameters from:
  - gym-mobile-aloha constants (joint names, action names)
  - sim.py / teleop.py (camera, IK, base control params)
"""

from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Project root: kiro-mobile-ai-sim/
PROJECT_ROOT = Path(__file__).resolve().parents[5]
ASSETS_DIR = PROJECT_ROOT / "assets"
MJCF_DIR = ASSETS_DIR / "mjcf"
URDF_DIR = ASSETS_DIR / "urdf"
USD_DIR = ASSETS_DIR / "usd"
URDF_PATH = URDF_DIR / "wxai_base.urdf"

# ---------------------------------------------------------------------------
# Simulation timing
# ---------------------------------------------------------------------------
SIM_DT = 0.002     # MuJoCo physics timestep (500 Hz)
CTRL_DT = 0.005    # control / recording rate (200 Hz)


# ---------------------------------------------------------------------------
# Camera parameters
# ---------------------------------------------------------------------------
CAMERA_NAMES = ["top_cam", "cam_left_wrist", "cam_right_wrist"]
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 360
CAMERA_FPS = 50       # camera publish rate
# CONTROL_FPS = 50


# ---------------------------------------------------------------------------
# Action / observation dimensions
# ---------------------------------------------------------------------------
# Action space: 2(base) + 6(left arm) + 1(left gripper) + 6(right arm) + 1(right gripper) = 16
ACTION_DIM = 16
BASE_ACTION_DIM = 2
ARM_ACTION_DIM = 6
GRIPPER_ACTION_DIM = 1

# MuJoCo control space: 3(base) + 6(left arm) + 2(left gripper) + 6(right arm) + 2(right gripper)
MUJOCO_DIM = 19
BASE_MUJOCO_DIM = 3

# Isaac base dim: Caster wheels + swivel (4+4=8), Drive wheels (L/R) (1+1=2)
ISAAC_DIM = 26
BASE_ISAAC_DIM = 10

# ---------------------------------------------------------------------------
# Action vector layout:  [base(2) | left_arm(6) | left_grip(1) | right_arm(6) | right_grip(1)]
# Index slices for convenience
# ---------------------------------------------------------------------------
# fmt: off
IDX_BASE        = slice(0, 2)    # action[0:2]
IDX_LEFT_ARM    = slice(2, 8)    # action[2:8]
IDX_LEFT_GRIP   = 8              # action[8]
IDX_RIGHT_ARM   = slice(9, 15)   # action[9:15]
IDX_RIGHT_GRIP  = 15             # action[15]
# fmt: on

# MuJoCo ctrl vector layout: [base(3) | left_arm(6) | left_grip(1) | right_arm(6) | right_grip(1)]
# fmt: off
MJ_IDX_BASE         = slice(0, 3)     # ctrl[0:3]
MJ_IDX_LEFT_ARM     = slice(3, 9)     # ctrl[3:9]
MJ_IDX_LEFT_GRIP_L  = 9              # ctrl[9]
MJ_IDX_LEFT_GRIP_R  = 10             # ctrl[10]
MJ_IDX_RIGHT_ARM    = slice(11, 17)  # ctrl[11:17]
MJ_IDX_RIGHT_GRIP_L = 17             # ctrl[17]
MJ_IDX_RIGHT_GRIP_R = 18             # ctrl[18]
# fmt: on

# ---------------------------------------------------------------------------
# Joint names (for LeRobot schema / observation labels)
# ---------------------------------------------------------------------------
BASE_JOINT_NAMES = [
    "base_linvel_x",
    "base_angvel_z",
]

ARM_JOINT_NAMES = [
    "left_joint_0",
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_joint_5",
    "left_gripper",
    "right_joint_0",
    "right_joint_1",
    "right_joint_2",
    "right_joint_3",
    "right_joint_4",
    "right_joint_5",
    "right_gripper",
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
