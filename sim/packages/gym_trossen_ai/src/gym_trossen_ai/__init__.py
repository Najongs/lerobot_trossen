# Originally derived from gym-aloha (https://github.com/huggingface/gym-aloha)
# Copyright 2024 The Hugging Face team. Licensed under Apache License 2.0.
# Modified for Trossen AI platform by [Jeongwoo Hong / KIRO].

from gymnasium.envs.registration import register

register(
    # id="gym_trossen_ai/MobileAlohaTransferCube-v0",
    # entry_point="gym_trossen_ai.env:MobileAlohaEnv",
    id="gym_trossen_ai/MobileAiTransferCube-v0",
    entry_point="gym_trossen_ai.env:MobileAiEnv",
    max_episode_steps=1000,
    # Even after seeding, the rendered observations are slightly different,
    # so we set `nondeterministic=True` to pass `check_env` tests
    nondeterministic=True,
    # TODO: check obs_type
    kwargs={"obs_type": "pixels_agent_pos_base_vel", "task": "transfer_cube"},
)


register(
    id="gym_trossen_ai/StationaryAiTransferCube-v0",
    entry_point="gym_trossen_ai.env:StationaryAiEnv",
    max_episode_steps=1000,
    # Even after seeding, the rendered observations are slightly different,
    # so we set `nondeterministic=True` to pass `check_env` tests
    nondeterministic=True,
    # TODO: check obs_type
    kwargs={"obs_type": "pixels_agent_pos", "task": "transfer_cube"},
)
