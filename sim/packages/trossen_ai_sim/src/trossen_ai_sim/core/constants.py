"""Constants for Trossen AI platforms (Mobile AI + Stationary AI).

Consolidates parameters from:
  - gym-mobile-aloha constants (joint names, action names)
  - sim.py / teleop.py (camera, IK, base control params)

Mobile AI constants use bare names (MB_ACTION_DIM, IDX_*, MJ_IDX_BASE, MJ_QPOS_*).
Stationary AI constants use ST_ prefix (ST_ACTION_DIM, ST_IDX_*, ST_ISAAC_*).
"""

from pathlib import Path

import numpy as np

# fmt: off

# ===========================================================================
# Paths
# ===========================================================================
# Project root: trossen-ai-simulation/
PROJECT_ROOT = Path(__file__).resolve().parents[5]
ASSETS_DIR   = PROJECT_ROOT / "assets"
ROBOTS_DIR   = ASSETS_DIR / "robots"
SCENE_DIR    = ASSETS_DIR / "scenes"
TASKS_DIR    = ASSETS_DIR / "tasks"
URDF_PATH    = ROBOTS_DIR / "wxai" / "wxai_base.urdf"

MB_ISAAC_ROBOT_PRIM = "/World/mobile_ai"
ST_ISAAC_ROBOT_PRIM = "/World/stationary_ai"


# ===========================================================================
# Simulation timing
# ===========================================================================
GYM_DT = 0.02   # control timestep (50Hz). Differ from simulation timestep e.g. model.opt.timestep
ISAAC_DT = 1.0 / 60.0   # default Isaac Sim physics timestep

# ===========================================================================
# Camera parameters
# ===========================================================================
# Camera spec
CAMERA_WIDTH  = 640
CAMERA_HEIGHT = 480
CAMERA_FPS    = 30

# Camera names
MB_CAMERA_NAMES  = ["cam_high", "cam_left_wrist", "cam_right_wrist"]            # Mobile
ST_CAMERA_NAMES  = ["cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"] # Stationary

# Camera path (for Isaac Sim)
ST_ISAAC_CAMERA_PATH = {
    "cam_high": f"{ST_ISAAC_ROBOT_PRIM}/cam_high_link/cam_high_color_frame/cam_high",
    "cam_low" : f"{ST_ISAAC_ROBOT_PRIM}/cam_low_link/cam_low_color_frame/cam_low",
    "cam_left_wrist": (
        f"{ST_ISAAC_ROBOT_PRIM}/follower_left_camera_link"
        "/follower_left_camera_color_frame/cam_left"
    ),
    "cam_right_wrist": (
        f"{ST_ISAAC_ROBOT_PRIM}/follower_right_camera_link"
        "/follower_right_camera_color_frame/cam_right"
    ),
}


# ===========================================================================
# IK parameters
# ===========================================================================
IK_DAMPING   = 0.05
IK_SCALE     = 1.0
IK_LIN_SCALE = 0.1   # joystick linear velocity scaling
IK_ANG_SCALE = 0.2   # joystick angular velocity scaling


# ===========================================================================
# Action / Observation parameters
# ===========================================================================

# ---------------------------------------------------------------------------
# Mobile AI
# ---------------------------------------------------------------------------
# Dim: 16-D [base(2) | left_arm(6) | left_grip(1) | right_arm(6) | right_grip(1)]
# - base action = [linear-x, angular-z] velocity in base local frame
MB_ACTION_DIM         = 16
MB_BASE_ACTION_DIM    = 2
MB_ARM_ACTION_DIM     = 6
MB_GRIPPER_ACTION_DIM = 1

# Indices
MB_IDX_BASE        = slice(0, 2)    # action[0:2]
MB_IDX_LEFT_ARM    = slice(2, 8)    # action[2:8]
MB_IDX_LEFT_GRIP   = 8                             # action[8]
MB_IDX_RIGHT_ARM   = slice(9, 15)   # action[9:15]
MB_IDX_RIGHT_GRIP  = 15                            # action[15]

# Full 8-D arm slices in sequential (6 joints + 2 gripper carriages) used by IK solver (URDF-based)
# - Sequential layout (arm-only, 16-D, same as stationary):
#   [left_arm(6) | left_grip_L | left_grip_R | right_arm(6) | right_grip_L | right_grip_R]
MB_SEQ_QPOS_LEFT_FULL  = slice(0, 8)    # sequential[0:8]
MB_SEQ_QPOS_RIGHT_FULL = slice(8, 16)   # sequential[8:16]


# * MuJoCo indices
# qpos layout (33-D):
#   [0:7]   freejoint (xyz + quat wxyz)
#   [7]     left_wheel,
#   [8]     right_wheel
#   [9:17]  casters (4 swivel + 4 wheel joints)
#   [17:23] follower_left_joint_0..5
#   [23]    follower_left_right_carriage_joint
#   [24]    follower_left_left_carriage_joint   ← gripper actuator target
#   [25:31] follower_right_joint_0..5
#   [31]    follower_right_right_carriage_joint
#   [32]    follower_right_left_carriage_joint  ← gripper actuator target
MB_MUJOCO_QVEL_LEFT_WHEEL   = 6     # ! nq (qpos) != nv (qvel)
MB_MUJOCO_QVEL_RIGHT_WHEEL  = 7     # ! nq (qpos) != nv (qvel)
MB_MUJOCO_QPOS_LEFT_ARM     = slice(17, 23)
MB_MUJOCO_QPOS_LEFT_GRIP_R  = 23
MB_MUJOCO_QPOS_LEFT_GRIP_L  = 24
MB_MUJOCO_QPOS_RIGHT_ARM    = slice(25, 31)
MB_MUJOCO_QPOS_RIGHT_GRIP_R = 31
MB_MUJOCO_QPOS_RIGHT_GRIP_L = 32
MB_MUJOCO_QPOS_ARM_SEQUENTIAL = [
    17, 18, 19, 20, 21, 22, 24, 23, # left: arm(6) + grip_L + grip_R
    25, 26, 27, 28, 29, 30, 32, 31, # right: arm(6) + grip_L + grip_R
]

# ctrl layout: matches action layout (1:1) pass-through, equality constraint on gripper carriages)
#   [0:2]   wheel angular velocities [rad/s]    ← converted from action (v, w) via diff drive
#   [2:8]    follower_left_joint_0...5          ← direct pass-through from action
#   [8]      follower_left_left_carriage_joint
#   [9:15]   follower_left_joint_0...5
#   [15]     follower_right_left_carriage_joint
MB_MUJOCO_CTRL_BASE       = slice(0, 2)
MB_MUJOCO_CTRL_LEFT_ARM   = slice(2, 8)
MB_MUJOCO_CTRL_LEFT_GRIP  = 8
MB_MUJOCO_CTRL_RIGHT_ARM  = slice(9, 15)
MB_MUJOCO_CTRL_RIGHT_GRIP = 15

# * Isaac indices
# qpos layout (26-D):
#   [0-3]               caster_swivel_joint_front/rear_left/right (passive)
#   [4]                 left_wheel
#   [5]                 right_wheel
#   [6-9]               caster_wheel_joint_front/rear_left/right (passive)
#   [10,12,14,16,18,20] follower_left_joint_0~5 (left arm, interleaved)
#   [11,13,15,17,19,21] follower_right_joint_0~5 (right arm, interleaved)
#   [22,23]             follower_left_left/right_carriage_joint (left gripper L, R)
#   [24,25]             follower_right_left/right_carriage_joint (right gripper L, R)
MB_ISAAC_QVEL_LEFT_WHEEL   = 4
MB_ISAAC_QVEL_RIGHT_WHEEL  = 5
MB_ISAAC_QPOS_LEFT_ARM     = [10, 12, 14, 16, 18, 20]
MB_ISAAC_QPOS_RIGHT_ARM    = [11, 13, 15, 17, 19, 21]
MB_ISAAC_QPOS_LEFT_GRIP_L  = 22
MB_ISAAC_QPOS_LEFT_GRIP_R  = 23
MB_ISAAC_QPOS_RIGHT_GRIP_L = 24
MB_ISAAC_QPOS_RIGHT_GRIP_R = 25
MB_ISAAC_QPOS_ARM_SEQUENTIAL = [
    10, 12, 14, 16, 18, 20, 22, 23,  # left: arm(6) + grip_L + grip_R
    11, 13, 15, 17, 19, 21, 24, 25   # right: arm(6) + grip_L + grip_R
]

# ctrl layout: same DOF indices as qpos (Isaac Sim uses unified DOF numbering for read and write)
# Wheels use set_dof_velocity_targets; arms/grippers use set_dof_position_targets — but same indices.
MB_ISAAC_CTRL_LEFT_WHEEL     = MB_ISAAC_QVEL_LEFT_WHEEL
MB_ISAAC_CTRL_RIGHT_WHEEL    = MB_ISAAC_QVEL_RIGHT_WHEEL
MB_ISAAC_CTRL_LEFT_ARM       = MB_ISAAC_QPOS_LEFT_ARM
MB_ISAAC_CTRL_RIGHT_ARM      = MB_ISAAC_QPOS_RIGHT_ARM
MB_ISAAC_CTRL_LEFT_GRIP_L    = MB_ISAAC_QPOS_LEFT_GRIP_L
MB_ISAAC_CTRL_LEFT_GRIP_R    = MB_ISAAC_QPOS_LEFT_GRIP_R
MB_ISAAC_CTRL_RIGHT_GRIP_L   = MB_ISAAC_QPOS_RIGHT_GRIP_L
MB_ISAAC_CTRL_RIGHT_GRIP_R   = MB_ISAAC_QPOS_RIGHT_GRIP_R
# MB_ISAAC_CTRL_ARM_SEQUENTIAL = MB_ISAAC_QPOS_ARM_SEQUENTIAL

# ---------------------------------------------------------------------------
# Stationary AI
# ---------------------------------------------------------------------------
# Dim: 14-D [left_arm(6) | left_grip(1) | right_arm(6) | right_grip(1)]
ST_ACTION_DIM = 14

# Indices
ST_IDX_LEFT_ARM    = slice(0, 6)    # action/ctrl[0:6]
ST_IDX_LEFT_GRIP   = 6                             # action/ctrl[6]
ST_IDX_RIGHT_ARM   = slice(7, 13)   # action/ctrl[7:13]
ST_IDX_RIGHT_GRIP  = 13                            # action/ctrl[13]

# Full 8-D arm slices in sequential (6 joints + 2 gripper carriages) used by IK solver (URDF-based)
# - Sequential layout:
#   [base(2) | left_arm(6) | left_grip_L | left_grip_R | right_arm(6) | right_grip_L | right_grip_R]
ST_SEQ_QPOS_LEFT_FULL  = slice(0, 8)
ST_SEQ_QPOS_RIGHT_FULL = slice(8, 16)

# * MuJoCo indices
# qpos layout:
#   [0:6]   follower_left_joint_0..5
#   [6]     follower_left_right_carriage_joint
#   [7]     follower_left_left_carriage_joint   ← gripper actuator target
#   [8:14]  follower_right_joint_0..5
#   [14]    follower_right_right_carriage_joint
#   [15]    follower_right_left_carriage_joint  ← gripper actuator target
ST_MUJOCO_QPOS_LEFT_ARM      = slice(0, 6)
ST_MUJOCO_QPOS_LEFT_GRIP_R   = 6
ST_MUJOCO_QPOS_LEFT_GRIP_L   = 7
ST_MUJOCO_QPOS_RIGHT_ARM     = slice(8, 14)
ST_MUJOCO_QPOS_RIGHT_GRIP_R  = 14
ST_MUJOCO_QPOS_RIGHT_GRIP_L  = 15
ST_MUJOCO_QPOS_SEQUENTIAL    = [
    0, 1, 2, 3, 4, 5, 7, 6, 8,  # left: arm(6) + grip_L + grip_R
    9, 10, 11, 12, 13, 15, 14   # right: arm(6) + grip_L + grip_R
]

# ctrl layout matches action layout (1:1) pass-through, equality constraint on gripper carriages)
#   [0:6]    follower_left_joint_0...5
#   [6]      follower_left_left_carriage_joint
#   [7:13]   follower_left_joint_0...5
#   [13]     follower_right_left_carriage_joint
ST_MUJOCO_CTRL_LEFT_ARM      = slice(0, 6)
ST_MUJOCO_CTRL_LEFT_GRIP     = 6
ST_MUJOCO_CTRL_RIGHT_ARM     = slice(7, 13)
ST_MUJOCO_CTRL_RIGHT_GRIP    = 13

# * Isaac indices 
# qpos layout (interleaved left/right arms + gripper block):
#   [0,2,4,6,8,10]  follower_left_joint_0..5
#   [1,3,5,7,9,11]  follower_right_joint_0..5
#   [12]            follower_left_left_carriage_joint   ← gripper actuator target
#   [13]            follower_left_right_carriage_joint  ← gripper actuator target
#   [14]            follower_right_left_carriage_joint  ← gripper actuator target
#   [15]            follower_right_right_carriage_joint ← gripper actuator target
ST_ISAAC_QPOS_LEFT_ARM     = [0, 2, 4, 6, 8, 10]
ST_ISAAC_QPOS_RIGHT_ARM    = [1, 3, 5, 7, 9, 11]
ST_ISAAC_QPOS_LEFT_GRIP_L  = 12
ST_ISAAC_QPOS_LEFT_GRIP_R  = 13
ST_ISAAC_QPOS_RIGHT_GRIP_L = 14
ST_ISAAC_QPOS_RIGHT_GRIP_R = 15
ST_ISAAC_QPOS_SEQUENTIAL   = [
    0, 2, 4, 6, 8, 10, 12, 13,  # left: arm(6) + grip_L + grip_R
    1, 3, 5, 7, 9, 11, 14, 15   # right: arm(6) + grip_L + grip_R
]

# ctrl layout (interleaved left/right arms + gripper block):
#   [0,2,4,6,8,10]  follower_left_joint_0..5
#   [1,3,5,7,9,11]  follower_right_joint_0..5
#   [12]            follower_left_left_carriage_joint
#   [13]            follower_left_right_carriage_joint
#   [14]            follower_right_left_carriage_joint
#   [15]            follower_right_right_carriage_joint
ST_ISAAC_CTRL_LEFT_ARM     = ST_ISAAC_QPOS_LEFT_ARM
ST_ISAAC_CTRL_RIGHT_ARM    = ST_ISAAC_QPOS_RIGHT_ARM
ST_ISAAC_CTRL_LEFT_GRIP_L  = ST_ISAAC_QPOS_LEFT_GRIP_L
ST_ISAAC_CTRL_LEFT_GRIP_R  = ST_ISAAC_QPOS_LEFT_GRIP_R
ST_ISAAC_CTRL_RIGHT_GRIP_L = ST_ISAAC_QPOS_RIGHT_GRIP_L
ST_ISAAC_CTRL_RIGHT_GRIP_R = ST_ISAAC_QPOS_RIGHT_GRIP_R


# ===========================================================================
# Joint names (for LeRobot schema / observation labels)
# - matches HW set_cmd_vel()
# ===========================================================================
BASE_JOINT_NAMES = [    # base local frame velocity
    "x.vel",            # [m/s]
    "theta.vel",        # [rad/s]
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

MB_JOINT_NAMES = BASE_JOINT_NAMES + ARM_JOINT_NAMES  # 16 names
ST_JOINT_NAMES = ARM_JOINT_NAMES  # identical content; alias for stationary consumers


# ===========================================================================
# Start Configuration
# ===========================================================================
MUJOCO_BASE_HOME_POSE = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0] # base freejoint
# ISAAC_BASE_HOME_POSE = [] # TODO

ARM_HOME_POSE = [
    0.0,    # left joint_0
    0.0,    # left joint_1
    0.0,    # left joint_2
    0.0,    # left joint_3
    0.0,    # left joint_4
    0.0,    # left joint_5
]
GRIP_HOME_POSE = [ 0.044 ]

ST_MUJOCO_HOME_POSE = ARM_HOME_POSE + GRIP_HOME_POSE * 2 + ARM_HOME_POSE + GRIP_HOME_POSE * 2 
ST_MUJOCO_HOME_CTRL = ARM_HOME_POSE + GRIP_HOME_POSE + ARM_HOME_POSE + GRIP_HOME_POSE
ST_ISAAC_HOME_POSE  = ARM_HOME_POSE + ARM_HOME_POSE + GRIP_HOME_POSE * 2 + GRIP_HOME_POSE * 2
MB_MUJOCO_HOME_POSE = MUJOCO_BASE_HOME_POSE + ST_MUJOCO_HOME_POSE

# Default DOF positions for 26 DOFs (arms at 0, grippers open at 0.044, passive/wheels at 0)
MB_ISAAC_DEFAULT_DOF = [0.0] * 22 + [0.044] * 4

# ===========================================================================
# Joint limits
# @url: https://docs.trossenrobotics.com/trossen_arm/main/specifications/wxai.html
# ===========================================================================

# Differential-drive wheel geometry (from mobile_ai.xml)
# w_left  = (v - w_z × WHEEL_TRACK/2) / WHEEL_RADIUS  [rad/s]
# w_right = (v + w_z × WHEEL_TRACK/2) / WHEEL_RADIUS  [rad/s]
WHEEL_RADIUS = 0.085   # m  (wheel collision sphere size)
WHEEL_TRACK  = 0.384   # m  (2 × 0.192, wheel Y-axis offset)

# TODO: check slate's specification
BASE_LIN_VEL_MAX     = 1.0
BASE_ANG_VEL_MAX     = 1.0
BASE_LIN_SCALE       = 0.5  # keyboard linear speed
BASE_ANG_SCALE       = 0.3  # keyboard angular speed
BASE_SMOOTHING_ALPHA = 0.1  # exponential filter coefficient

JOINT_LIMITS = np.array([
    # [min_pos,     max_pos,    max_vel,    max_effort]
    [-3.1416,       3.1416,     6.2832,     27.0],  # joint_0
    [0.0,           3.1416,     6.2832,     27.0],  # joint_1
    [0.0,           2.3562,     6.2832,     27.0],  # joint_2
    [-1.5708,       1.5708,     9.4248,     7.0],   # joint_3
    [-1.5708,       1.5708,     9.4248,     7.0],   # joint_4
    [-3.1416,       3.1416,     9.4248,     7.0],   # joint_5
])

JOINT_POS_MIN = JOINT_LIMITS[:, 0]
JOINT_POS_MAX = JOINT_LIMITS[:, 1]
JOINT_VEL_MAX = JOINT_LIMITS[:, 2]
JOINT_TAU_MAX = JOINT_LIMITS[:, 3]

# Gripper prismatic joint range (meters)
GRIPPER_OPEN  = 0.044
GRIPPER_CLOSE = 0.005


def normalize_gripper(pos: float) -> float:
    """MuJoCo gripper position → normalized [0, 1] (0=close, 1=open)."""
    return (pos - GRIPPER_CLOSE) / (GRIPPER_OPEN - GRIPPER_CLOSE)


def normalize_gripper_vel(vel: float) -> float:
    """MuJoCo gripper velocity → normalized [0, 1] (0=close, 1=open)."""
    return vel / (GRIPPER_OPEN - GRIPPER_CLOSE)


def unnormalize_gripper(norm: float) -> float:
    """Normalized [0, 1] → MuJoCo gripper position."""
    return norm * (GRIPPER_OPEN - GRIPPER_CLOSE) + GRIPPER_CLOSE

# fmt: on