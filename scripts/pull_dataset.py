#!/usr/bin/env python3
"""Pull a LeRobot dataset from HuggingFace Hub to a local path."""

import argparse

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def main():
    parser = argparse.ArgumentParser(description="Pull LeRobot dataset from HuggingFace Hub")
    parser.add_argument("--repo-id", required=True, help="HuggingFace repo id (e.g. jwhong1209/stationary-ai-teleop)")
    parser.add_argument("--root", required=True, help="Local dataset root path (e.g. data/stationary_ai_teleop)")
    args = parser.parse_args()

    print(f"Downloading {args.repo_id} to {args.root} ...")
    ds = LeRobotDataset(repo_id=args.repo_id, root=args.root)
    print(f"Done: {ds.num_episodes} episodes, {ds.num_frames} frames")


if __name__ == "__main__":
    main()
