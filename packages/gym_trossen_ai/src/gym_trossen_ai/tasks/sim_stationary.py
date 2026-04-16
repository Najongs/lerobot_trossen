# Originally derived from gym-aloha (https://github.com/huggingface/gym-aloha)
# Copyright 2024 The Hugging Face team. Licensed under Apache License 2.0.
# Modified for Trossen AI platform by [Jeongwoo Hong / KIRO].

import collections

import numpy as np
from dm_control.suite import base

from trossen_ai_sim.core.constants import (
    GYM_DT,
    ST_ACTION_DIM,
    ST_IDX_LEFT_ARM,
    ST_IDX_LEFT_GRIP,
    ST_IDX_RIGHT_ARM,
    ST_IDX_RIGHT_GRIP,
    ST_MUJOCO_HOME_POSE,
    ST_MUJOCO_HOME_CTRL,
    ST_MUJOCO_QPOS_LEFT_ARM,
    ST_MUJOCO_QPOS_LEFT_GRIP_L,
    ST_MUJOCO_QPOS_RIGHT_ARM,
    ST_MUJOCO_QPOS_RIGHT_GRIP_L,
    normalize_gripper,
    normalize_gripper_vel,
    unnormalize_gripper,
)

BOX_POSE = [None]  # to be changed from outside

"""
Environment for simulated robot bi-manual manipulation, with joint position control
Action space:
- action:          [left_arm_qpos (6),             # absolute joint position
                    left_gripper_qpos (1),    # normalized gripper position (0: close, 1: open)
                    right_arm_qpos (6),            # absolute joint position
                    right_gripper_qpos (1),]  # normalized gripper position (0: close, 1: open)

Observation space: {"qpos": Concat[ left_arm_qpos (6),      # absolute joint position
                                    left_gripper_qpos (1),  # normalized gripper position (0: close, 1: open)
                                    right_arm_qpos (6),     # absolute joint position
                                    right_gripper_qpos (1)] # normalized gripper position (0: close, 1: open)
                    "qvel": Concat[ left_arm_qvel (6),      # absolute joint velocity (rad/s)
                                    left_gripper_qvel (1),  # normalized gripper velocity (+: opening, -: closing)
                                    right_arm_qvel (6),         # absolute joint velocity (rad/s)
                                    right_gripper_qvel (1)]     # normalized gripper velocity (+: opening, -: closing)
                    "effort": Concat[ left_arm_effort (6),      # absolute joint effort (Nm)
                                    left_gripper_effort (1),    # normalized gripper effort
                                    right_arm_effort (6),       # absolute joint effort (Nm)
                                    right_gripper_effort (1),]  # normalized gripper effort
                    "images": {"main": (480x640x3)}             # h, w, c, dtype='uint8'
"""


class BimanualWidowXTask(base.Task):
    def __init__(self, random=None):
        super().__init__(random=random)

    def before_step(self, action, physics):
        """ Transform action to env action
        action: [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)] = 14D
        ctrl:   [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)] = 14D
        """
        left_arm_action = action[ST_IDX_LEFT_ARM]       # action[0:6]
        left_gripper_norm = action[ST_IDX_LEFT_GRIP]    # action[6]
        right_arm_action = action[ST_IDX_RIGHT_ARM]     # action[7:13]
        right_gripper_norm = action[ST_IDX_RIGHT_GRIP]  # action[13]

        left_gripper_action = unnormalize_gripper(left_gripper_norm)
        right_gripper_action = unnormalize_gripper(right_gripper_norm)

        # ctrl is 14D: [left_arm(6), left_grip(1), right_arm(6), right_grip(1)]
        # Gripper L/R linked by equality constraint → single actuator per side
        env_action = np.concatenate(
            [left_arm_action, [left_gripper_action],
             right_arm_action, [right_gripper_action]]
        )
        super().before_step(env_action, physics)
        return

    def initialize_episode(self, physics):
        """Sets the state of the environment at the start of each episode."""
        super().initialize_episode(physics)

    @staticmethod
    def get_qpos(physics):
        # qpos layout (16D): [left_arm(6), left_grip_R, left_grip_L, right_arm(6), right_grip_R, right_grip_L]
        qpos_raw = physics.data.qpos.copy()
        left_arm_qpos = qpos_raw[ST_MUJOCO_QPOS_LEFT_ARM]       # qpos_raw[0:6]
        right_arm_qpos = qpos_raw[ST_MUJOCO_QPOS_RIGHT_ARM]     # qpos_raw[8:14]
        left_gripper_qpos = [normalize_gripper(qpos_raw[ST_MUJOCO_QPOS_LEFT_GRIP_L])]   # qpos_raw[7]
        right_gripper_qpos = [normalize_gripper(qpos_raw[ST_MUJOCO_QPOS_RIGHT_GRIP_L])] # qpos_raw[15]
        return np.concatenate([left_arm_qpos, left_gripper_qpos, right_arm_qpos, right_gripper_qpos])

    @staticmethod
    def get_qvel(physics):
        # qvel layout mirrors qpos layout (16D)
        qvel_raw = physics.data.qvel.copy()
        left_arm_qvel = qvel_raw[ST_MUJOCO_QPOS_LEFT_ARM]       # qvel_raw[0:6]
        right_arm_qvel = qvel_raw[ST_MUJOCO_QPOS_RIGHT_ARM]     # qvel_raw[8:14]
        left_gripper_qvel = [normalize_gripper_vel(qvel_raw[ST_MUJOCO_QPOS_LEFT_GRIP_L])]   # qvel_raw[7]
        right_gripper_qvel = [normalize_gripper_vel(qvel_raw[ST_MUJOCO_QPOS_RIGHT_GRIP_L])] # qvel_raw[15]
        return np.concatenate([left_arm_qvel, left_gripper_qvel, right_arm_qvel, right_gripper_qvel])

    @staticmethod
    def get_effort(physics):
        effort_raw = physics.data.qfrc_actuator.copy()
        left_arm_effort = effort_raw[ST_MUJOCO_QPOS_LEFT_ARM]
        right_arm_effort = effort_raw[ST_MUJOCO_QPOS_RIGHT_ARM]
        left_gripper_effort = [effort_raw[ST_MUJOCO_QPOS_LEFT_GRIP_L]]
        right_gripper_effort = [effort_raw[ST_MUJOCO_QPOS_RIGHT_GRIP_L]]
        return np.concatenate([left_arm_effort, left_gripper_effort, right_arm_effort, right_gripper_effort])

    @staticmethod
    def get_env_state(physics):
        raise NotImplementedError

    def get_observation(self, physics):
        obs = collections.OrderedDict()
        obs["qpos"] = self.get_qpos(physics)
        obs["qvel"] = self.get_qvel(physics)
        # obs["effort"] = self.get_effort(physics)
        obs["env_state"] = self.get_env_state(physics)
        obs["images"] = {}
        obs["images"]["cam_high"] = physics.render(
            height=480, width=640, camera_id="cam_high")
        obs["images"]["cam_low"] = physics.render(
            height=480, width=640, camera_id="cam_low")
        obs["images"]["left_wrist"] = physics.render(
            height=480, width=640, camera_id="cam_left_wrist")
        obs["images"]["right_wrist"] = physics.render(
            height=480, width=640, camera_id="cam_right_wrist")

        return obs

    def get_reward(self, physics):
        raise NotImplementedError


class StationaryTransferCubeTask(BimanualWidowXTask):
    def __init__(self, random=None):
        super().__init__(random=random)
        self.max_reward = 4

    def initialize_episode(self, physics):
        """Sets the state of the environment at the start of each episode."""
        with physics.reset_context():
            # qpos is 16D: [left_arm(6), left_grip_R, left_grip_L, right_arm(6), right_grip_R, right_grip_L]
            physics.named.data.qpos[:ST_ACTION_DIM + 2] = ST_MUJOCO_HOME_POSE
            # ctrl is 14D: [left_arm(6), left_grip(1), right_arm(6), right_grip(1)]
            np.copyto(physics.data.ctrl[:], ST_MUJOCO_HOME_CTRL)
            assert BOX_POSE[0] is not None
            physics.named.data.qpos[-7:] = BOX_POSE[0]
        super().initialize_episode(physics)

    @staticmethod
    def get_env_state(physics):
        env_state = physics.data.qpos.copy()[len(ST_MUJOCO_HOME_POSE):]
        return env_state

    def get_reward(self, physics):
        all_contact_pairs = []
        for i_contact in range(physics.data.ncon):
            id_geom_1 = physics.data.contact[i_contact].geom1
            id_geom_2 = physics.data.contact[i_contact].geom2
            name_geom_1 = physics.model.id2name(id_geom_1, "geom")
            name_geom_2 = physics.model.id2name(id_geom_2, "geom")
            all_contact_pairs.append((name_geom_1, name_geom_2))

        def _contact(a, b):
            return (a, b) in all_contact_pairs or (b, a) in all_contact_pairs

        # Right gripper picks up the cube first, then transfers to left gripper
        touch_right_gripper = (
            _contact("cube", "follower_right_gripper_left_tip") or
            _contact("cube", "follower_right_gripper_right_tip")
        )
        touch_left_gripper = (
            _contact("cube", "follower_left_gripper_left_tip") or
            _contact("cube", "follower_left_gripper_right_tip")
        )
        touch_table = _contact("cube", "tabletop")

        reward = 0
        if touch_right_gripper:
            reward = 1
        if touch_right_gripper and not touch_table:  # lifted
            reward = 2
        if touch_left_gripper:  # attempted transfer
            reward = 3
        if touch_left_gripper and not touch_table:  # successful transfer
            reward = 4
        return reward
