# Originally derived from gym-aloha (https://github.com/huggingface/gym-aloha)
# Copyright 2024 The Hugging Face team. Licensed under Apache License 2.0.
# Modified for Trossen AI platform by [Jeongwoo Hong / KIRO].

import numpy as np

import gymnasium as gym
from gymnasium import spaces
from dm_control import mujoco
from dm_control.rl import control

# from trossen_ai_sim.core.constants import (
#     ASSETS_DIR,
#     GYM_DT,
#     JOINTS,
#     BASE_JOINT,
#     ACTIONS,
#     BASE_ACTION,
# )
from trossen_ai_sim.core.constants import (
    TASKS_DIR,
    GYM_DT,
    BASE_JOINT_NAMES,
    ARM_JOINT_NAMES,
    ST_JOINT_NAMES,
)

from gym_trossen_ai.tasks.sim_mobile import BOX_POSE as MOBILE_BOX_POSE, MobileTransferCubeTask
from gym_trossen_ai.tasks.sim_stationary import BOX_POSE as STATIONARY_BOX_POSE, StationaryTransferCubeTask
from gym_trossen_ai.utils import sample_box_pose, sample_stationary_box_pose


class MobileAiEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        task,
        obs_type="pixels",
        render_mode="rgb_array",
        observation_width=640,
        observation_height=480,
        visualization_width=640,
        visualization_height=480,
    ):
        super().__init__()
        self.task = task
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.observation_width = observation_width
        self.observation_height = observation_height
        self.visualization_width = visualization_width
        self.visualization_height = visualization_height

        self._env = self._make_env_task(self.task)

        # TODO: Check if this is correct.
        # Observation space initialization
        if self.obs_type == "state":
            raise NotImplementedError()
            # NOTE: This is a dead code
            self.observation_space = spaces.Box(
                low=np.array([0] * len(JOINTS)),  # ???
                high=np.array([255] * len(JOINTS)),  # ???
                dtype=np.float64,
            )
        elif self.obs_type == "pixels":
            self.observation_space = spaces.Dict(
                {
                    "top": spaces.Box(
                        low=0,
                        high=255,
                        shape=(self.observation_height,
                               self.observation_width, 3),
                        dtype=np.uint8,
                    ),
                    "left_wrist": spaces.Box(
                        low=0,
                        high=255,
                        shape=(self.observation_height,
                               self.observation_width, 3),
                        dtype=np.uint8,
                    ),
                    "right_wrist": spaces.Box(
                        low=0,
                        high=255,
                        shape=(self.observation_height,
                               self.observation_width, 3),
                        dtype=np.uint8,
                    )
                }
            )
        elif self.obs_type == "pixels_agent_pos_base_vel":
            self.observation_space = spaces.Dict(
                {
                    "pixels": spaces.Dict(
                        {
                            "top": spaces.Box(
                                low=0,
                                high=255,
                                shape=(self.observation_height,
                                       self.observation_width, 3),
                                dtype=np.uint8,
                            ),
                            "left_wrist": spaces.Box(
                                low=0,
                                high=255,
                                shape=(self.observation_height,
                                       self.observation_width, 3),
                                dtype=np.uint8,
                            ),
                            "right_wrist": spaces.Box(
                                low=0,
                                high=255,
                                shape=(self.observation_height,
                                       self.observation_width, 3),
                                dtype=np.uint8,
                            )
                        }
                    ),
                    "agent_pos": spaces.Box(
                        low=-1000.0,
                        high=1000.0,
                        shape=(len(ARM_JOINT_NAMES),),
                        dtype=np.float64,
                    ),
                    "base_vel": spaces.Box(
                        low=-1.0,
                        high=1.0,
                        shape=(len(BASE_JOINT_NAMES),),
                        dtype=np.float64,
                    )
                }
            )

        # Action space initialization
        self.action_space = spaces.Box(
            low=-1, high=1, shape=(len(ARM_JOINT_NAMES) + len(BASE_JOINT_NAMES),), dtype=np.float32)

    def render(self):
        return self._render(visualize=True)

    # TODO: Check if wrapper for multiple camera is necessary.
    def _render(self, visualize=False):
        assert self.render_mode == "rgb_array"
        width, height = (
            (self.visualization_width, self.visualization_height)
            if visualize
            else (self.observation_width, self.observation_height)
        )

        image = self._env.physics.render(
            height=height, width=width, camera_id="cam_high")
        return image

    def _make_env_task(self, task_name):
        # time limit is controlled by StepCounter in env factory
        time_limit = float("inf")

        if task_name == "transfer_cube":
            # TODO: accept xml_path as constructor arg
            xml_path = TASKS_DIR / "mobile_transfer_cube.xml"
            physics = mujoco.Physics.from_xml_path(str(xml_path))
            task = MobileTransferCubeTask()
        else:
            raise NotImplementedError(task_name)

        env = control.Environment(
            physics, task, time_limit, control_timestep=GYM_DT, n_sub_steps=None, flat_observation=False)
        return env

    # TODO: Check if this is correct. --------------------------------------
    def _format_raw_obs(self, raw_obs):
        if self.obs_type == "state":
            raise NotImplementedError()
        elif self.obs_type == "pixels":
            obs = {
                "top": raw_obs["images"]["top"].copy(),
                "left_wrist": raw_obs["images"]["left_wrist"].copy(),
                "right_wrist": raw_obs["images"]["right_wrist"].copy(),
            }
        elif self.obs_type == "pixels_agent_pos_base_vel":
            obs = {
                "pixels": {"top": raw_obs["images"]["top"].copy(),
                           "left_wrist": raw_obs["images"]["left_wrist"].copy(),
                           "right_wrist": raw_obs["images"]["right_wrist"].copy()},
                "agent_pos": raw_obs["qpos"],
                "base_vel": raw_obs["base_vel"],
            }
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # TODO(rcadene): how to seed the env?
        if seed is not None:
            self._env.task.random.seed(seed)
            self._env.task._random = np.random.RandomState(seed)

        # TODO(rcadene): do not use global variable for this
        if self.task == "transfer_cube":
            MOBILE_BOX_POSE[0] = sample_box_pose(seed)  # used in sim reset
        else:
            raise ValueError(self.task)

        raw_obs = self._env.reset()

        observation = self._format_raw_obs(raw_obs.observation)

        info = {"is_success": False}
        return observation, info

    def step(self, action):
        assert action.ndim == 1
        # TODO(rcadene): add info["is_success"] and info["success"] ?

        _, reward, _, raw_obs = self._env.step(action)

        # TODO(rcadene): add an enum
        terminated = is_success = reward == 4

        info = {"is_success": is_success}

        observation = self._format_raw_obs(raw_obs)

        truncated = False
        return observation, reward, terminated, truncated, info

    def close(self):
        pass


class StationaryAiEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        task,
        obs_type="pixels",
        render_mode="rgb_array",
        observation_width=640,
        observation_height=480,
        visualization_width=640,
        visualization_height=480,
    ):
        super().__init__()
        self.task = task
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.observation_width = observation_width
        self.observation_height = observation_height
        self.visualization_width = visualization_width
        self.visualization_height = visualization_height

        self._env = self._make_env_task(self.task)

        # TODO: Check if this is correct.
        # Observation space initialization
        if self.obs_type == "state":
            raise NotImplementedError()
            # NOTE: This is a dead code
            self.observation_space = spaces.Box(
                low=np.array([0] * len(JOINTS)),  # ???
                high=np.array([255] * len(JOINTS)),  # ???
                dtype=np.float64,
            )
        elif self.obs_type == "pixels":
            self.observation_space = spaces.Dict(
                {
                    "top": spaces.Box(
                        low=0,
                        high=255,
                        shape=(self.observation_height,
                               self.observation_width, 3),
                        dtype=np.uint8,
                    ),
                    "left_wrist": spaces.Box(
                        low=0,
                        high=255,
                        shape=(self.observation_height,
                               self.observation_width, 3),
                        dtype=np.uint8,
                    ),
                    "right_wrist": spaces.Box(
                        low=0,
                        high=255,
                        shape=(self.observation_height,
                               self.observation_width, 3),
                        dtype=np.uint8,
                    )
                }
            )
        elif self.obs_type == "pixels_agent_pos":
            self.observation_space = spaces.Dict(
                {
                    "pixels": spaces.Dict(
                        {
                            "cam_high": spaces.Box(
                                low=0,
                                high=255,
                                shape=(self.observation_height,
                                       self.observation_width, 3),
                                dtype=np.uint8,
                            ),
                            "cam_low": spaces.Box(
                                low=0,
                                high=255,
                                shape=(self.observation_height,
                                       self.observation_width, 3),
                                dtype=np.uint8,
                            ),
                            "cam_left_wrist": spaces.Box(
                                low=0,
                                high=255,
                                shape=(self.observation_height,
                                       self.observation_width, 3),
                                dtype=np.uint8,
                            ),
                            "cam_right_wrist": spaces.Box(
                                low=0,
                                high=255,
                                shape=(self.observation_height,
                                       self.observation_width, 3),
                                dtype=np.uint8,
                            )
                        }
                    ),
                    "agent_pos": spaces.Box(
                        low=-1000.0,
                        high=1000.0,
                        shape=(len(ST_JOINT_NAMES),),
                        dtype=np.float64,
                    )
                }
            )

        # Action space initialization
        self.action_space = spaces.Box(
            low=-1, high=1, shape=(len(ST_JOINT_NAMES),), dtype=np.float32)

    def render(self):
        return self._render(visualize=True)

    # TODO: Check if wrapper for multiple camera is necessary.
    def _render(self, visualize=False):
        assert self.render_mode == "rgb_array"
        width, height = (
            (self.visualization_width, self.visualization_height)
            if visualize
            else (self.observation_width, self.observation_height)
        )

        image = self._env.physics.render(
            height=height, width=width, camera_id="cam_high")
        return image

    def _make_env_task(self, task_name):
        # time limit is controlled by StepCounter in env factory
        time_limit = float("inf")

        if task_name == "transfer_cube":
            # TODO: accept xml_path as constructor arg
            xml_path = TASKS_DIR / "stationary_transfer_cube.xml"
            physics = mujoco.Physics.from_xml_path(str(xml_path))
            task = StationaryTransferCubeTask()
        else:
            raise NotImplementedError(task_name)

        env = control.Environment(
            physics, task, time_limit, control_timestep=GYM_DT, n_sub_steps=None, flat_observation=False)
        return env

    # TODO: Check if this is correct. --------------------------------------
    def _format_raw_obs(self, raw_obs):
        if self.obs_type == "state":
            raise NotImplementedError()
        elif self.obs_type == "pixels":
            obs = {
                "top": raw_obs["images"]["top"].copy(),
                "left_wrist": raw_obs["images"]["left_wrist"].copy(),
                "right_wrist": raw_obs["images"]["right_wrist"].copy(),
            }
        elif self.obs_type == "pixels_agent_pos_base_vel":
            obs = {
                "pixels": {"cam_high": raw_obs["images"]["cam_high"].copy(),
                           "cam_left_wrist": raw_obs["images"]["left_wrist"].copy(),
                           "cam_right_wrist": raw_obs["images"]["right_wrist"].copy()},
                "agent_pos": raw_obs["qpos"],
                "base_vel": raw_obs["base_vel"],
            }
        elif self.obs_type == "pixels_agent_pos":
            obs = {
                "pixels": {"cam_high": raw_obs["images"]["cam_high"].copy(),
                           "cam_low": raw_obs["images"]["cam_low"].copy(),
                           "cam_left_wrist": raw_obs["images"]["left_wrist"].copy(),
                           "cam_right_wrist": raw_obs["images"]["right_wrist"].copy()},
                "agent_pos": raw_obs["qpos"],
            }
        return obs

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # TODO(rcadene): how to seed the env?
        if seed is not None:
            self._env.task.random.seed(seed)
            self._env.task._random = np.random.RandomState(seed)

        # TODO(rcadene): do not use global variable for this
        if self.task == "transfer_cube":
            STATIONARY_BOX_POSE[0] = sample_stationary_box_pose(
                seed)  # used in sim reset
        else:
            raise ValueError(self.task)

        raw_obs = self._env.reset()

        observation = self._format_raw_obs(raw_obs.observation)

        info = {"is_success": False}
        return observation, info

    def step(self, action):
        assert action.ndim == 1
        # TODO(rcadene): add info["is_success"] and info["success"] ?

        _, reward, _, raw_obs = self._env.step(action)

        # TODO(rcadene): add an enum
        terminated = is_success = reward == 4

        info = {"is_success": is_success}

        observation = self._format_raw_obs(raw_obs)

        truncated = False
        return observation, reward, terminated, truncated, info

    def close(self):
        pass
