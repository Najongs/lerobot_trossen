import numpy as np

from pathlib import Path

# MJCF file directory
ASSETS_DIR = Path(__file__).parent.resolve() / "model"

# Simulation envs fixed constants
DT = 0.02  # 0.02 ms -> 1/0.2 = 50 hz
FPS = 50

JOINTS = [
    "left_arm_waist",
    "left_arm_shoulder",
    "left_arm_elbow",
    "left_arm_forearm_roll",
    "left_arm_wrist_angle",
    "left_arm_wrist_rotate",
    "left_arm_gripper",  # normalized gripper position 0: close, 1: open
    "right_arm_waist",
    "right_arm_shoulder",
    "right_arm_elbow",
    "right_arm_forearm_roll",
    "right_arm_wrist_angle",
    "right_arm_wrist_rotate",
    "right_arm_gripper",  # normalized gripper position 0: close, 1: open
]

BASE_JOINT = [
    "base_linvel_x",
    "base_angvel_z",
]

ACTIONS = [
    # position and quaternion for end effector
    "left_arm_waist",
    "left_arm_shoulder",
    "left_arm_elbow",
    "left_arm_forearm_roll",
    "left_arm_wrist_angle",
    "left_arm_wrist_rotate",
    "left_arm_gripper",  # normalized gripper position (0: close, 1: open)
    "right_arm_waist",
    "right_arm_shoulder",
    "right_arm_elbow",
    "right_arm_forearm_roll",
    "right_arm_wrist_angle",
    "right_arm_wrist_rotate",
    "right_arm_gripper",  # normalized gripper position (0: close, 1: open)
]

BASE_ACTION = [
    "base_linvel_x",
    "base_angvel_z",
]

# TODO: Check real WidowX AI HW's starting pose
START_BASE_POSE = [0.0, 0.0, 0.0]
START_ARM_POSE = [
    0.0,    # left arm waist
    0.0,    # left arm shoulder
    0.0,    # left arm elbow
    0.0,    # left arm forearm roll
    0.0,    # left arm wrist angle
    0.0,    # left arm wrist rotate
    0.02,   # left arm gripper
    -0.02,  # left arm gripper
    0.0,    # right arm waist
    0.0,    # right arm shoulder
    0.0,    # right arm elbow
    0.0,    # right arm forearm roll
    0.0,    # right arm wrist angle
    0.0,    # right arm wrist rotate
    0.02,   # right arm gripper
    -0.02,  # right arm gripper
]
START_ROBOT_POSE = np.concatenate([START_BASE_POSE, START_ARM_POSE])


# * ----- Utilities for gripper position and velocity ----- * #
# TODO: Change to real WidowX AI HW's limits. These values require some tuning.
# Left finger position limits, right_finger = -1 * left_finger
PUPPET_GRIPPER_POSITION_OPEN = 0.02
PUPPET_GRIPPER_POSITION_CLOSE = 0.015


def normalize_puppet_gripper_position(x):
    return (x - PUPPET_GRIPPER_POSITION_CLOSE) / (
        PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE
    )


def normalize_puppet_gripper_velocity(x):
    return x / (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE)


def unnormalize_puppet_gripper_position(x):
    return x * (PUPPET_GRIPPER_POSITION_OPEN - PUPPET_GRIPPER_POSITION_CLOSE) + PUPPET_GRIPPER_POSITION_CLOSE
