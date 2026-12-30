# Originally derived from gym-aloha (https://github.com/huggingface/gym-aloha)
# Copyright 2024 The Hugging Face team. Licensed under Apache License 2.0.
# Modified for Trossen AI platform by [Jeongwoo Hong / KIRO].
# TODO: modify mobile ai dimensions

import collections

import numpy as np
from dm_control.suite import base

# import constants from gym_mobile_aloha package
# from trossen_ai_sim.core.constants import (
#     GYM_DT,
#     MB_MUJOCO_HOME_POSE,
#     ST_MUJOCO_HOME_POSE,
#     normalize_puppet_gripper_position,
#     normalize_puppet_gripper_velocity,
#     unnormalize_puppet_gripper_position,
# )
from trossen_ai_sim.core.constants import (
    GYM_DT,
    MB_MUJOCO_HOME_POSE,
    ST_MUJOCO_HOME_POSE,
    normalize_gripper,
    normalize_gripper_vel,
    unnormalize_gripper,
)

from trossen_ai_sim.core.base_kinematics import body_to_world, world_to_body

BOX_POSE = [None]  # to be changed from outside

"""
Environment for simulated robot bi-manual manipulation, with joint position control
Action space:
- action:          [left_arm_qpos (6),             # absolute joint position
                    left_gripper_qpos (1),    # normalized gripper position (0: close, 1: open)
                    right_arm_qpos (6),            # absolute joint position
                    right_gripper_qpos (1),]  # normalized gripper position (0: close, 1: open)
- base_action:     [linear_vel (1),             # linear velocity in local x-coordinate (m/s) 
                    angular_vel (1)]            # angular velocity in local z-coordinate (rad/s)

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
                    "base_vel": Concat[ linear_vel (1),     # local linear x-velocity (m/s)
                                        angular_vel (1)]    # local angular yaw rate (rad/s)
"""


class MobileBimanualWidowXTask(base.Task):
    def __init__(self, random=None):
        super().__init__(random=random)

    def before_step(self, action, physics):
        """ Transform action to env action 
        action: action(left arm position + left arm gripper + right arm position + right arm gripper) + base action (linear velocity + angular velocity)
        """
        left_arm_action = action[:6]
        right_arm_action = action[7:13]
        normalized_left_gripper_action = action[6]
        normalized_right_gripper_action = action[13]
        base_action = action[14:16]  # linear velocity + angular velocity
        theta_des = action[15] * GYM_DT  # TODO: Check if this is correct
        base_action_world = np.array(body_to_world(
            base_action[0], base_action[1], theta_des))

        left_gripper_action = unnormalize_gripper(
            normalized_left_gripper_action)
        right_gripper_action = unnormalize_gripper(
            normalized_right_gripper_action)

        full_left_gripper_action = [left_gripper_action, -left_gripper_action]
        full_right_gripper_action = [
            right_gripper_action, -right_gripper_action]

        # ! Order & Dimension should be matched with actuator order in MJCF
        env_action = np.concatenate(
            [base_action_world, left_arm_action, full_left_gripper_action,
                right_arm_action, full_right_gripper_action]
        )
        super().before_step(env_action, physics)
        return

    def initialize_episode(self, physics):
        """Sets the state of the environment at the start of each episode."""
        super().initialize_episode(physics)

    # * getter for base states are included for observation
    @staticmethod
    def get_qpos(physics):
        qpos_raw = physics.data.qpos.copy()
        # base_qpos_raw = qpos_raw[:3]  # 2-DoF translation + 1-DoF rotation
        left_qpos_raw = qpos_raw[3:11]  # 6 joint + 2 gripper
        right_qpos_raw = qpos_raw[11:19]  # 6 joint + 2 gripper
        left_arm_qpos = left_qpos_raw[:6]
        right_arm_qpos = right_qpos_raw[:6]
        left_gripper_qpos = [
            normalize_gripper(left_qpos_raw[6])]
        right_gripper_qpos = [
            normalize_gripper(right_qpos_raw[6])]

        return np.concatenate([left_arm_qpos, left_gripper_qpos, right_arm_qpos, right_gripper_qpos])

    @staticmethod
    def get_qvel(physics):
        qvel_raw = physics.data.qvel.copy()
        # base_qvel_raw = qvel_raw[:3]  # 2-DoF translation + 1-DoF rotation
        left_qvel_raw = qvel_raw[3:11]  # 6 joint + 2 gripper
        right_qvel_raw = qvel_raw[11:19]  # 6 joint + 2 gripper
        left_arm_qvel = left_qvel_raw[:6]
        right_arm_qvel = right_qvel_raw[:6]
        left_gripper_qvel = [
            normalize_gripper_vel(left_qvel_raw[6])]
        right_gripper_qvel = [
            normalize_gripper_vel(right_qvel_raw[6])]
        return np.concatenate([left_arm_qvel, left_gripper_qvel, right_arm_qvel, right_gripper_qvel])

    @staticmethod
    def get_effort(physics):
        # TODO: Check if this should be data.act
        effort_raw = physics.data.qfrc_actuator.copy()
        # base_effort_raw = effort_raw[:3]
        left_effort_raw = effort_raw[3:11]
        right_effort_raw = effort_raw[11:19]
        left_arm_effort = left_effort_raw[:6]
        right_arm_effort = right_effort_raw[:6]
        # left_gripper_effort = left_effort_raw[6]
        # right_gripper_effort = right_effort_raw[6]
        left_gripper_effort = [left_effort_raw[6]]
        right_gripper_effort = [right_effort_raw[6]]

        return np.concatenate([left_arm_effort, left_gripper_effort, right_arm_effort, right_gripper_effort])

    @staticmethod
    def get_base_vel(physics):
        """ Get mobile base velocity in local frame """
        qpos_raw = physics.data.qpos.copy()
        qvel_raw = physics.data.qvel.copy()
        base_qvel_raw = qvel_raw[:3]
        theta = qpos_raw[2]
        # TODO: Check if this is correct
        base_vel_local = np.array(world_to_body(
            base_qvel_raw[0], base_qvel_raw[1], base_qvel_raw[2], theta))
        return base_vel_local

    @staticmethod
    def get_env_state(physics):
        raise NotImplementedError

    def get_observation(self, physics):
        obs = collections.OrderedDict()
        obs["qpos"] = self.get_qpos(physics)
        obs["qvel"] = self.get_qvel(physics)
        # obs["effort"] = self.get_effort(physics)
        obs["base_vel"] = self.get_base_vel(physics)
        obs["env_state"] = self.get_env_state(physics)
        obs["images"] = {}
        obs["images"]["top"] = physics.render(
            height=480, width=640, camera_id="cam_high")
        obs["images"]["left_wrist"] = physics.render(
            height=480, width=640, camera_id="cam_left_wrist")
        obs["images"]["right_wrist"] = physics.render(
            height=480, width=640, camera_id="cam_right_wrist")

        return obs

    def get_reward(self, physics):
        # return whether left gripper is holding the box
        raise NotImplementedError


class MobileTransferCubeTask(MobileBimanualWidowXTask):
    def __init__(self, random=None):
        super().__init__(random=random)
        self.max_reward = 4

    def initialize_episode(self, physics):
        """Sets the state of the environment at the start of each episode."""
        # TODO Notice: this function does not randomize the env configuration. Instead, set BOX_POSE from outside
        # reset qpos, control and box position
        with physics.reset_context():
            # TODO: Check if this is correct
            # physics.named.data.qpos[0:3] = MUJOCO_BASE_HOME_POSE
            # physics.named.data.qpos[3:19] = ST_MUJOCO_HOME_POSE
            physics.named.data.qpos[:19] = MB_MUJOCO_HOME_POSE
            base_ctrl_init = np.array([0.0, 0.0, 0.0])
            np.copyto(physics.data.ctrl[0:3], base_ctrl_init)
            np.copyto(physics.data.ctrl[3:19], ST_MUJOCO_HOME_POSE)
            assert BOX_POSE[0] is not None
            physics.named.data.qpos[-7:] = BOX_POSE[0]
            # print(f"{BOX_POSE=}")
        super().initialize_episode(physics)

    @staticmethod
    def get_env_state(physics):
        env_state = physics.data.qpos.copy()[19:]
        return env_state

    def get_reward(self, physics):
        # return whether left gripper is holding the box
        all_contact_pairs = []
        for i_contact in range(physics.data.ncon):
            id_geom_1 = physics.data.contact[i_contact].geom1
            id_geom_2 = physics.data.contact[i_contact].geom2
            name_geom_1 = physics.model.id2name(id_geom_1, "geom")
            name_geom_2 = physics.model.id2name(id_geom_2, "geom")
            contact_pair = (name_geom_1, name_geom_2)
            all_contact_pairs.append(contact_pair)

        # TODO: Check if this is correct
        touch_left_gripper = (
            "red_box", "wxai_left/gripper_left") in all_contact_pairs
        touch_right_gripper = (
            "red_box", "wxai_right/girpper_right") in all_contact_pairs
        touch_table = ("red_box", "table") in all_contact_pairs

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
