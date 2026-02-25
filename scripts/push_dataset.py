#!/usr/bin/env python3
"""Push a local LeRobot dataset to HuggingFace Hub."""

import argparse

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description="Push LeRobot dataset to HuggingFace Hub")
    parser.add_argument("--repo-id", required=True, help="HuggingFace repo id (e.g. jwhong1209/stationary-ai-teleop)")
    parser.add_argument("--root", required=True, help="Local dataset root path (e.g. data/trossen/stationary_ai_teleop)")
    args = parser.parse_args()

    ds = LeRobotDataset(repo_id=args.repo_id, root=args.root)
    print(f"Dataset: {ds.repo_id} ({ds.num_episodes} episodes, {ds.num_frames} frames)")
    ds.push_to_hub()
    print(f"Pushed to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
