#!/usr/bin/env python3
"""
LeRobot v3.0 Dataset Recorder for Mobile ALOHA MuJoCo Simulation.

Subscribes to ROS2 topics (action, observation, camera images) and saves
data in LeRobot v3.0 dataset format (parquet + MP4).

Usage:
    python3 scripts/record_lerobot.py --repo-id user/dataset_name --task "pick up object"
    python3 scripts/record_lerobot.py --repo-id user/dataset_name --task "pick up object" --episodes 10

Dependencies (install via pip in nix develop shell):
    pip install pyarrow imageio[ffmpeg] numpy
"""

import argparse
import json
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image, JointState

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
FPS = 50
STATE_DIM = 16  # base(2) + left_arm(6) + left_gripper(1) + right_arm(6) + right_gripper(1)
ACTION_DIM = 16

CAMERA_NAMES = ["top_cam", "cam_left_wrist", "cam_right_wrist"]
CAMERA_HEIGHT = 180
CAMERA_WIDTH = 320

STATE_MOTOR_NAMES = [
    "base_vel_linear", "base_vel_angular",
    "left_joint_0", "left_joint_1", "left_joint_2",
    "left_joint_3", "left_joint_4", "left_joint_5",
    "left_gripper",
    "right_joint_0", "right_joint_1", "right_joint_2",
    "right_joint_3", "right_joint_4", "right_joint_5",
    "right_gripper",
]

# LeRobot v3.0 video key naming: observation.images.<camera_name>
VIDEO_KEYS = [f"observation.images.{name}" for name in CAMERA_NAMES]


# ---------------------------------------------------------------------------
# Video encoding helper
# ---------------------------------------------------------------------------
def encode_video_ffmpeg(image_dir: Path, output_path: Path, fps: int, codec: str = "libx264"):
    """Encode a directory of frame PNGs into an MP4 video using ffmpeg.

    SIGINT is masked during encoding so that Ctrl+C does not kill the ffmpeg
    subprocess before it can write the MP4 trailer (moov atom).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps),
        "-i", str(image_dir / "frame-%06d.png"),
        "-c:v", codec,
        "-pix_fmt", "yuv420p",
        "-g", "2",
        "-crf", "30",
        str(output_path),
    ]

    # Ignore SIGINT in the child process so ffmpeg can finish cleanly
    prev_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
    finally:
        signal.signal(signal.SIGINT, prev_handler)

    if result.returncode != 0:
        print(f"[WARN] ffmpeg failed (rc={result.returncode}): "
              f"{result.stderr.splitlines()[-1] if result.stderr.strip() else 'unknown'}",
              file=sys.stderr)
        return False
    return True


# ---------------------------------------------------------------------------
# LeRobot v3.0 dataset writer
# ---------------------------------------------------------------------------
class LeRobotWriter:
    """Minimal LeRobot v3.0 dataset writer (standalone, no lerobot dependency)."""

    def __init__(self, root: Path, repo_id: str, task: str, fps: int = FPS):
        self.root = root
        self.repo_id = repo_id
        self.task = task
        self.fps = fps

        self.global_index = 0
        self.episode_index = 0
        self.total_frames = 0

        # Accumulate all rows across episodes for parquet
        self.all_rows = []
        # Episode metadata
        self.episode_metas = []

        # Create directory structure
        (self.root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
        (self.root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
        for vk in VIDEO_KEYS:
            (self.root / "videos" / vk / "chunk-000").mkdir(parents=True, exist_ok=True)

        # Per-episode temporary image dirs
        self._tmp_dirs = {}  # camera_name -> tempfile.TemporaryDirectory
        self._frame_count = 0

    def start_episode(self):
        """Start a new episode. Creates temp dirs for camera frames."""
        self._frame_count = 0
        self._tmp_dirs = {}
        for name in CAMERA_NAMES:
            self._tmp_dirs[name] = tempfile.TemporaryDirectory()

    def add_frame(self, state: np.ndarray, action: np.ndarray,
                  images: dict[str, np.ndarray], timestamp: float | None = None):
        """Add a single frame to the current episode."""
        if timestamp is None:
            timestamp = self._frame_count / self.fps

        row = {
            "observation.state": state.astype(np.float32).tolist(),
            "action": action.astype(np.float32).tolist(),
            "timestamp": float(timestamp),
            "frame_index": self._frame_count,
            "episode_index": self.episode_index,
            "index": self.global_index,
            "task_index": 0,
        }
        self.all_rows.append(row)

        # Save camera frames as PNGs for later video encoding
        for cam_name, img in images.items():
            if img is not None:
                import imageio.v3 as iio
                frame_path = Path(self._tmp_dirs[cam_name].name) / f"frame-{self._frame_count:06d}.png"
                iio.imwrite(frame_path, img)

        self._frame_count += 1
        self.global_index += 1

    def save_episode(self):
        """Finalize current episode: encode videos, record metadata."""
        if self._frame_count == 0:
            print("[WARN] No frames in episode, skipping")
            return

        episode_length = self._frame_count
        dataset_from = self.global_index - episode_length
        dataset_to = self.global_index

        # Encode videos
        video_meta = {}
        for cam_name in CAMERA_NAMES:
            vk = f"observation.images.{cam_name}"
            video_path = (self.root / "videos" / vk / "chunk-000" /
                          f"file-{self.episode_index:03d}.mp4")
            img_dir = Path(self._tmp_dirs[cam_name].name)

            success = encode_video_ffmpeg(img_dir, video_path, self.fps)
            if success:
                video_meta[vk] = {
                    "chunk_index": 0,
                    "file_index": self.episode_index,
                    "from_timestamp": 0.0,
                    "to_timestamp": (episode_length - 1) / self.fps,
                }
            else:
                print(f"[WARN] Failed to encode video for {cam_name}")

        # Cleanup temp dirs
        for td in self._tmp_dirs.values():
            td.cleanup()
        self._tmp_dirs = {}

        # Record episode metadata
        self.episode_metas.append({
            "episode_index": self.episode_index,
            "tasks": [self.task],
            "length": episode_length,
            "dataset_from_index": dataset_from,
            "dataset_to_index": dataset_to,
            "data_chunk_index": 0,
            "data_file_index": 0,
            "video_meta": video_meta,
        })

        self.total_frames += episode_length
        self.episode_index += 1

        print(f"  Episode {self.episode_index - 1}: {episode_length} frames saved")

    def finalize(self):
        """Write parquet files and info.json."""
        if not self.all_rows:
            print("[WARN] No data to finalize")
            return

        # --- Write data parquet ---
        table = pa.table({
            "observation.state": [r["observation.state"] for r in self.all_rows],
            "action": [r["action"] for r in self.all_rows],
            "timestamp": pa.array([r["timestamp"] for r in self.all_rows], type=pa.float32()),
            "frame_index": pa.array([r["frame_index"] for r in self.all_rows], type=pa.int64()),
            "episode_index": pa.array([r["episode_index"] for r in self.all_rows], type=pa.int64()),
            "index": pa.array([r["index"] for r in self.all_rows], type=pa.int64()),
            "task_index": pa.array([r["task_index"] for r in self.all_rows], type=pa.int64()),
        })
        data_path = self.root / "data" / "chunk-000" / "file-000.parquet"
        pq.write_table(table, data_path, compression="snappy")
        print(f"  Data parquet: {data_path} ({len(self.all_rows)} rows)")

        # --- Write tasks parquet ---
        tasks_table = pa.table({
            "task_index": pa.array([0], type=pa.int64()),
            "task": [self.task],
        })
        tasks_path = self.root / "meta" / "tasks.parquet"
        pq.write_table(tasks_table, tasks_path)

        # --- Write episodes parquet ---
        ep_table = pa.table({
            "episode_index": pa.array([m["episode_index"] for m in self.episode_metas], type=pa.int64()),
            "tasks": [[self.task] for _ in self.episode_metas],
            "length": pa.array([m["length"] for m in self.episode_metas], type=pa.int64()),
            "data/chunk_index": pa.array([m["data_chunk_index"] for m in self.episode_metas], type=pa.int64()),
            "data/file_index": pa.array([m["data_file_index"] for m in self.episode_metas], type=pa.int64()),
            "dataset_from_index": pa.array([m["dataset_from_index"] for m in self.episode_metas], type=pa.int64()),
            "dataset_to_index": pa.array([m["dataset_to_index"] for m in self.episode_metas], type=pa.int64()),
        })
        ep_path = self.root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
        pq.write_table(ep_table, ep_path)

        # --- Write stats.json (placeholder, compute later) ---
        stats = {}
        for key in ["observation.state", "action"]:
            vals = np.array([r[key] for r in self.all_rows], dtype=np.float32)
            stats[key] = {
                "mean": vals.mean(axis=0).tolist(),
                "std": vals.std(axis=0).tolist(),
                "min": vals.min(axis=0).tolist(),
                "max": vals.max(axis=0).tolist(),
            }
        stats_path = self.root / "meta" / "stats.json"
        with open(stats_path, "w") as f:
            json.dump(stats, f, indent=2)

        # --- Write info.json ---
        video_info = {
            "video.fps": float(self.fps),
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "has_audio": False,
        }

        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": [STATE_DIM],
                "names": {"motors": STATE_MOTOR_NAMES},
            },
            "action": {
                "dtype": "float32",
                "shape": [ACTION_DIM],
                "names": {"motors": STATE_MOTOR_NAMES},
            },
        }
        for cam_name in CAMERA_NAMES:
            features[f"observation.images.{cam_name}"] = {
                "dtype": "video",
                "shape": [CAMERA_HEIGHT, CAMERA_WIDTH, 3],
                "names": ["height", "width", "channel"],
                "video_info": video_info,
            }
        # Default features
        features.update({
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        })

        info = {
            "codebase_version": "v3.0",
            "robot_type": "mobile_aloha",
            "total_episodes": self.episode_index,
            "total_frames": self.total_frames,
            "total_tasks": 1,
            "chunks_size": 1000,
            "data_files_size_in_mb": 100,
            "video_files_size_in_mb": 200,
            "fps": self.fps,
            "splits": {"train": f"0:{self.episode_index}"},
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            "features": features,
        }

        info_path = self.root / "meta" / "info.json"
        with open(info_path, "w") as f:
            json.dump(info, f, indent=2)

        print(f"\nDataset finalized: {self.root}")
        print(f"  Episodes: {self.episode_index}")
        print(f"  Total frames: {self.total_frames}")


# ---------------------------------------------------------------------------
# ROS2 Recorder Node
# ---------------------------------------------------------------------------
class LeRobotRecorderNode(Node):
    """ROS2 node that subscribes to simulation topics and records LeRobot dataset."""

    def __init__(self, writer: LeRobotWriter):
        super().__init__("lerobot_recorder")
        self.writer = writer

        # QoS for sensor data
        qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Latest message storage
        self._latest_obs = None
        self._latest_action = None
        self._latest_images = {name: None for name in CAMERA_NAMES}

        # Subscribers
        self.sub_obs = self.create_subscription(
            JointState, "mobile_aloha/observation", self._obs_cb, qos)
        self.sub_action = self.create_subscription(
            JointState, "mobile_aloha/action", self._action_cb, qos)

        self.sub_cameras = {}
        for name in CAMERA_NAMES:
            self.sub_cameras[name] = self.create_subscription(
                Image, f"mobile_aloha/camera/{name}",
                lambda msg, n=name: self._image_cb(msg, n), qos)

        # Recording state
        self.recording = False
        self._frame_timer = None

    def _obs_cb(self, msg: JointState):
        self._latest_obs = np.array(msg.position[:STATE_DIM], dtype=np.float32)

    def _action_cb(self, msg: JointState):
        self._latest_action = np.array(msg.position[:ACTION_DIM], dtype=np.float32)

    def _image_cb(self, msg: Image, camera_name: str):
        # Convert sensor_msgs/Image to numpy array (rgb8)
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
        self._latest_images[camera_name] = img.copy()

    def start_recording(self):
        """Start recording an episode."""
        self.recording = True
        self.writer.start_episode()

        # Timer at FPS to sample synchronized data
        period = 1.0 / FPS
        self._frame_timer = self.create_timer(period, self._record_frame)
        self.get_logger().info("Recording started")

    def stop_recording(self):
        """Stop recording and save episode."""
        if not self.recording:
            return
        self.recording = False

        # Destroy the timer first to prevent _record_frame from firing
        # while save_episode() is encoding videos.
        if self._frame_timer:
            self._frame_timer.cancel()
            self.destroy_timer(self._frame_timer)
            self._frame_timer = None

        print("[INFO] Encoding videos, please wait...")
        self.writer.save_episode()
        self.get_logger().info("Recording stopped, episode saved")

    def _record_frame(self):
        """Called at FPS rate. Samples latest data and adds frame."""
        if not self.recording or not self.writer._tmp_dirs:
            return

        # Wait until we have at least observation data
        if self._latest_obs is None:
            return

        state = self._latest_obs.copy()
        action = self._latest_action.copy() if self._latest_action is not None else np.zeros(ACTION_DIM, dtype=np.float32)
        images = {name: self._latest_images[name] for name in CAMERA_NAMES}

        self.writer.add_frame(state, action, images)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="LeRobot v3.0 Dataset Recorder")
    parser.add_argument("--repo-id", type=str, default="local/mobile_aloha_sim",
                        help="Dataset repo ID (used for info.json)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output directory (default: assets/data/<repo-id>)")
    parser.add_argument("--task", type=str, default="teleoperation",
                        help="Task description for the episodes")
    parser.add_argument("--episodes", type=int, default=1,
                        help="Number of episodes to record")
    parser.add_argument("--fps", type=int, default=FPS,
                        help=f"Recording FPS (default: {FPS})")
    args = parser.parse_args()

    # Resolve output path: default to assets/data/<repo-id>
    project_root = Path(__file__).resolve().parent.parent.parent
    if args.output:
        output_dir = Path(args.output)
        if not output_dir.is_absolute():
            output_dir = project_root / args.output
    else:
        output_dir = project_root / "assets" / "data" / args.repo_id.replace("/", "_")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"LeRobot v3.0 Dataset Recorder")
    print(f"  Output: {output_dir}")
    print(f"  Task: {args.task}")
    print(f"  Episodes: {args.episodes}")
    print(f"  FPS: {args.fps}")
    print()

    writer = LeRobotWriter(output_dir, args.repo_id, args.task, args.fps)

    rclpy.init()
    node = LeRobotRecorderNode(writer)

    # Handle Ctrl+C gracefully
    shutdown_requested = False
    stopping = False  # guard against repeated Ctrl+C during encoding

    def signal_handler(sig, frame):
        nonlocal shutdown_requested, stopping
        if stopping:
            # Already stopping — ignore repeated Ctrl+C while encoding
            return
        if node.recording:
            print("\n[Ctrl+C] Stopping current recording...")
            stopping = True
            node.stop_recording()
            stopping = False
            shutdown_requested = True
        else:
            shutdown_requested = True

    signal.signal(signal.SIGINT, signal_handler)

    try:
        for ep in range(args.episodes):
            if shutdown_requested:
                break

            print(f"\n--- Episode {ep} ---")
            input("Press ENTER to start recording (Ctrl+C to stop)...")

            if shutdown_requested:
                break

            node.start_recording()

            # Spin until recording is stopped (by Ctrl+C)
            while node.recording and not shutdown_requested:
                rclpy.spin_once(node, timeout_sec=0.01)

            if node.recording:
                node.stop_recording()

    except EOFError:
        # input() raises EOFError when stdin is closed
        if node.recording:
            node.stop_recording()

    writer.finalize()

    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
