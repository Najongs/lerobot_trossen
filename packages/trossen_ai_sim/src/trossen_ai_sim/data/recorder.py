"""LeRobot dataset recorder for Trossen AI platforms.

Wraps LeRobotDataset with a simple interface for teleop recording.
Platform-specific configuration (state/action dims, camera names) is
passed via the features dict at construction time.
"""

import shutil
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def make_features(
    state_dim: int,
    action_dim: int,
    camera_names: list[str],
    state_names: list[str] | None = None,
    action_names: list[str] | None = None,
    image_height: int = 480,
    image_width: int = 640,
    use_videos: bool = True,
) -> dict:
    """Build a LeRobot-compatible features dict.

    Args:
        state_dim: Dimension of observation.state vector.
        action_dim: Dimension of action vector.
        camera_names: Camera keys (e.g. ["top_cam", "cam_left_wrist"]).
        state_names: Optional per-dim names for state.
        action_names: Optional per-dim names for action.
        image_height: Image height in pixels.
        image_width: Image width in pixels.
        use_videos: If True, dtype="video" with codec metadata; else "image".
    """
    features: dict = {
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": action_names,
        },
    }

    img_dtype = "video" if use_videos else "image"
    for cam in camera_names:
        feat: dict = {
            "dtype": img_dtype,
            "shape": (3, image_height, image_width),
            "names": ["channels", "height", "width"],
        }
        if use_videos:
            feat.update({
                "video.fps": None,  # filled by create() from dataset fps
                "video.codec": "av1",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            })
        features[f"observation.images.{cam}"] = feat

    return features


class Recorder:
    """Record teleop episodes into a LeRobot dataset.

    Usage::

        features = make_features(
            state_dim=16,
            action_dim=16,
            camera_names=["top_cam", "cam_left_wrist", "cam_right_wrist"],
            state_names=MB_JOINT_NAMES,
            action_names=MB_JOINT_NAMES,
        )
        rec = Recorder("user/mobile_ai_teleop", fps=30, features=features)

        # Per-frame (at CAMERA_FPS intervals):
        rec.add_frame(observation, action, images, task="transfer_cube")

        # End of episode:
        rec.save_episode()
    """

    def __init__(
        self,
        repo_id: str,
        fps: int,
        features: dict,
        root: str | Path | None = None,
        robot_type: str | None = None,
        use_videos: bool = True,
        image_writer_processes: int = 0,
        image_writer_threads: int = 1,
    ):
        # LeRobot treats `root` as the dataset directory itself.
        # We combine root + repo_id so multiple datasets can coexist.
        ds_root = Path(root) / repo_id if root is not None else None

        # A dataset is valid if it has info.json AND at least one saved episode
        # (episodes dir with parquet files). Otherwise it's incomplete/corrupt.
        is_valid = False
        if ds_root is not None and (ds_root / "meta" / "info.json").exists():
            episodes_dir = ds_root / "meta" / "episodes"
            is_valid = episodes_dir.exists() and any(episodes_dir.rglob("*.parquet"))

        if is_valid:
            # Resume: load existing dataset and append new episodes.
            self._dataset = LeRobotDataset(
                repo_id=repo_id,
                root=ds_root,
            )
            self._dataset.start_image_writer(
                num_processes=image_writer_processes,
                num_threads=image_writer_threads,
            )
        else:
            # Clean up incomplete dataset if it exists.
            if ds_root is not None and ds_root.exists():
                shutil.rmtree(ds_root)

            # Fill in video.fps from dataset fps
            for feat in features.values():
                if feat.get("video.fps") is None and feat.get("dtype") == "video":
                    feat["video.fps"] = fps

            self._dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=fps,
                root=ds_root,
                robot_type=robot_type,
                features=features,
                use_videos=use_videos,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
            )
        self._camera_keys = [
            k for k in features if k.startswith("observation.images.")
        ]
        self._frame_count = 0

    @property
    def dataset(self) -> LeRobotDataset:
        return self._dataset

    @property
    def num_episodes(self) -> int:
        return self._dataset.num_episodes

    @property
    def frame_count(self) -> int:
        """Frames added in the current (unsaved) episode."""
        return self._frame_count

    def add_frame(
        self,
        observation: np.ndarray,
        action: np.ndarray,
        images: dict[str, np.ndarray],
        task: str = "",
    ) -> None:
        """Add one frame to the current episode.

        Args:
            observation: State vector (float32).
            action: Action vector (float32).
            images: Camera name -> RGB image (H, W, 3) uint8.
            task: Task description string.
        """
        frame: dict = {
            "observation.state": observation.astype(np.float32),
            "action": action.astype(np.float32),
        }
        for key in self._camera_keys:
            cam_name = key.split("observation.images.")[-1]
            img = images[cam_name]
            # LeRobot expects (C, H, W) uint8
            if img.ndim == 3 and img.shape[2] == 3:
                img = np.transpose(img, (2, 0, 1))
            frame[key] = img
        frame["task"] = task

        self._dataset.add_frame(frame)
        self._frame_count += 1

    def save_episode(self) -> None:
        """Finalize and write the current episode to disk."""
        self._dataset.save_episode()
        self._dataset.finalize()
        self._frame_count = 0

    def finalize(self) -> None:
        """Flush all pending metadata buffers and close the dataset writer.

        Must be called once after the final save_episode() to ensure
        meta/episodes/*.parquet is written to disk. Without this, LeRobot
        buffers episode metadata in memory (default batch size = 10) and the
        parquet file may never be created, causing the next run to treat the
        dataset as empty and wipe it.

        Also removes the temporary images/ directory left behind after video
        encoding (LeRobot writes PNG frames there during add_frame() and
        encodes them to MP4, but the directory itself is never cleaned up).
        """
        self._dataset.finalize()
        images_dir = Path(self._dataset.root) / "images"
        if images_dir.exists():
            shutil.rmtree(images_dir)

    def clear_episode(self) -> None:
        """Discard the current episode buffer without saving."""
        self._dataset.clear_episode_buffer()
        self._frame_count = 0
