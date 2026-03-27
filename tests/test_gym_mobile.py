import imageio
import gymnasium as gym
import numpy as np

import gym_trossen_ai

# Create Mobile ALOHA environment
env = gym.make("gym_trossen_ai/MobileAiTransferCube-v0")
observation, info = env.reset()
frames = []
cameras = ["cam_high", "cam_left_wrist", "cam_right_wrist"]

# print(f"Observation space: {env.observation_space}")
# print(f"Action space: {env.action_space}")
# print(f"Action space shape: {env.action_space.shape}")

for step_count in range(1000):
    # Sample random action: 16-dim [arms(14) + base(2)]
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

    # Render and save frames
    # image = env.render()
    # frames.append(image)

    # render 3 cameras simultaneously
    images = []
    for camera_name in cameras:
        image = env.unwrapped._env.physics.render(
            height=240, width=320, camera_id=camera_name)
        images.append(image)

    # 2x2 grid of images
    top_row = np.hstack([images[0], images[1]])
    bottom_row = np.hstack([images[2], np.zeros_like(images[2])])
    combined_image = np.vstack([top_row, bottom_row])
    frames.append(combined_image)

    # if step_count % 50 == 0:
    #     print(f"Step {step_count}: reward = {reward}")

    if terminated or truncated:
        print(f"Episode terminated or truncated at step {step_count}")
        observation, info = env.reset()

env.close()

# Save video
print("Saving video to example_mobile.mp4...")
imageio.mimsave("example_mobile.mp4", np.stack(frames), fps=50)
print("Done!")
