#!/usr/bin/env python3
"""Isaac Sim ROS2 data recorder for Mobile AI platform.

Ported from: mobile_ai_isaac/mobile_ai_recorder/mobile_ai_recorder/recorder.py

This module provides ROS2 node-based recording of:
  - Joint states (sensors + commands)
  - Multi-camera RGB images (numpy arrays)
  - Camera intrinsics (optional)

Data is saved in Pickle format (intermediate) for later conversion to LeRobot datasets.

Usage:
  ros2 run trossen_ai_sim recorder_isaac
  Keyboard: r=start recording, s=stop & save, q=quit
"""

import os
import sys
import pickle
import threading
import select
import termios
import tty
from dataclasses import dataclass
from typing import Any, Dict, Optional, List
from collections import deque
from datetime import datetime

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from rclpy.exceptions import ParameterAlreadyDeclaredException

from sensor_msgs.msg import JointState, Image, CameraInfo


# ---------------- keyboard ----------------
def _getch_nonblocking(timeout_sec: float = 0.05) -> Optional[str]:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        r, _, _ = select.select([sys.stdin], [], [], timeout_sec)
        if r:
            return sys.stdin.read(1)
        return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


# ---------------- cache ----------------
@dataclass
class CachedMsg:
    stamp_ns: int
    msg: Any


def _stamp_to_ns(sec: int, nsec: int) -> int:
    return int(sec) * 1_000_000_000 + int(nsec)


def _msg_stamp_ns(node: Node, msg) -> Optional[int]:
    if hasattr(msg, "header") and hasattr(msg.header, "stamp"):
        s = int(msg.header.stamp.sec)
        ns = int(msg.header.stamp.nanosec)
        if s != 0 or ns != 0:
            return _stamp_to_ns(s, ns)
    return None


# ---------------- recorder ----------------
class MobileAIRgbRecorder(Node):
    def __init__(self):
        super().__init__("mobile_ai_recorder_rgb_numpy")

        today_str = datetime.now().strftime("%y%m%d")
        base_dir = os.path.expanduser(f"~/datasets/{today_str}")

        folder_idx = 1
        while True:
            output_path = os.path.join(base_dir, f"mobile_ai_recorder_{folder_idx}")
            if not os.path.exists(output_path):
                break
            folder_idx += 1

        self.declare_parameter("output_root", output_path)
        self.output_root = str(self.get_parameter("output_root").value)
        os.makedirs(self.output_root, exist_ok=True)

        try:
            self.declare_parameter("use_sim_time", True)
        except ParameterAlreadyDeclaredException:
            pass

        self.declare_parameter("episode_prefix", "episode_")
        self.declare_parameter("task", "mobile_ai_demo")
        self.declare_parameter("fps_hint", 30.0)

        self.declare_parameter("joint_states_topic", "/joint_states")
        self.declare_parameter("joint_command_topic", "/joint_command")
        self.declare_parameter("left_rgb_topic", "/lefthand/rgb")
        self.declare_parameter("right_rgb_topic", "/righthand/rgb")
        self.declare_parameter("high_rgb_topic", "/high/rgb")

        self.declare_parameter("store_camera_info", True)
        self.declare_parameter("left_info_topic", "/lefthand/camera_info")
        self.declare_parameter("right_info_topic", "/righthand/camera_info")
        self.declare_parameter("high_info_topic", "/high/camera_info")

        self.output_root = str(self.get_parameter("output_root").value)
        self.episode_prefix = str(self.get_parameter("episode_prefix").value)
        self.task = str(self.get_parameter("task").value)
        self.fps_hint = float(self.get_parameter("fps_hint").value)

        self.joint_states_topic = str(self.get_parameter("joint_states_topic").value)
        self.joint_command_topic = str(self.get_parameter("joint_command_topic").value)
        self.left_rgb_topic = str(self.get_parameter("left_rgb_topic").value)
        self.right_rgb_topic = str(self.get_parameter("right_rgb_topic").value)
        self.high_rgb_topic = str(self.get_parameter("high_rgb_topic").value)

        self.store_camera_info = bool(self.get_parameter("store_camera_info").value)
        self.left_info_topic = str(self.get_parameter("left_info_topic").value)
        self.right_info_topic = str(self.get_parameter("right_info_topic").value)
        self.high_info_topic = str(self.get_parameter("high_info_topic").value)

        self._frame_idx = 0
        self._frame_period_ns = int(round(1e9 / max(self.fps_hint, 1e-6)))

        best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            durability=DurabilityPolicy.VOLATILE,
        )
        reliable = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=50,
            durability=DurabilityPolicy.VOLATILE,
        )

        self._buf_lock = threading.Lock()

        self._buffer_len = max(int(self.fps_hint * 3), 32)
        self._buffers: Dict[str, deque] = {
            "joint_states": deque(maxlen=self._buffer_len),
            "joint_command": deque(maxlen=self._buffer_len),
            "left_rgb": deque(maxlen=self._buffer_len),
            "right_rgb": deque(maxlen=self._buffer_len),
            "high_rgb": deque(maxlen=self._buffer_len),
            "left_info": deque(maxlen=8),
            "right_info": deque(maxlen=8),
            "high_info": deque(maxlen=8),
        }

        self._dynamic_keys = [
            "joint_states",
            "joint_command",
            "left_rgb",
            "right_rgb",
            "high_rgb",
        ]

        self.create_subscription(JointState, self.joint_states_topic, self._on_joint_states, reliable)
        self.create_subscription(JointState, self.joint_command_topic, self._on_joint_command, reliable)

        self.create_subscription(Image, self.left_rgb_topic, self._on_left_rgb, best_effort)
        self.create_subscription(Image, self.right_rgb_topic, self._on_right_rgb, best_effort)
        self.create_subscription(Image, self.high_rgb_topic, self._on_high_rgb, best_effort)

        if self.store_camera_info:
            self.create_subscription(CameraInfo, self.left_info_topic, self._on_left_info, reliable)
            self.create_subscription(CameraInfo, self.right_info_topic, self._on_right_info, reliable)
            self.create_subscription(CameraInfo, self.high_info_topic, self._on_high_info, reliable)

        self._recording = False
        self._episode_idx = self._find_next_episode_index()
        self._frames: List[Dict[str, Any]] = []
        self._episode_start_ns: Optional[int] = None
        self._episode_end_ns: Optional[int] = None

        period = 1.0 / max(self.fps_hint, 1e-6)
        self.create_timer(period, self._on_timer)

        self._stop = False
        threading.Thread(target=self._keyboard_loop, daemon=True).start()

        self.get_logger().info(
            "\n[mobile_ai] RGB Recorder (NumPy, fps-grid)\n"
            "Keys: r=start, s=stop&save, q=quit\n"
            f"Topics: {self.left_rgb_topic}, {self.right_rgb_topic}, {self.high_rgb_topic}, "
            f"{self.joint_states_topic}, {self.joint_command_topic}\n"
            f"output_root={self.output_root} fps_hint={self.fps_hint} "
            f"use_sim_time={self.get_parameter('use_sim_time').value}\n"
        )

    # ---------- callbacks ----------
    def _append_if_valid(self, key: str, msg: Any):
        stamp_ns = _msg_stamp_ns(self, msg)
        if stamp_ns is None:
            return
        with self._buf_lock:
            self._buffers[key].append(CachedMsg(stamp_ns, msg))

    def _on_joint_states(self, msg: JointState):
        self._append_if_valid("joint_states", msg)

    def _on_joint_command(self, msg: JointState):
        self._append_if_valid("joint_command", msg)

    def _on_left_rgb(self, msg: Image):
        self._append_if_valid("left_rgb", msg)

    def _on_right_rgb(self, msg: Image):
        self._append_if_valid("right_rgb", msg)

    def _on_high_rgb(self, msg: Image):
        self._append_if_valid("high_rgb", msg)

    def _on_left_info(self, msg: CameraInfo):
        self._append_if_valid("left_info", msg)

    def _on_right_info(self, msg: CameraInfo):
        self._append_if_valid("right_info", msg)

    def _on_high_info(self, msg: CameraInfo):
        self._append_if_valid("high_info", msg)

    # ---------- helper ----------
    def _latest_before_or_at(self, key: str, target_ns: int) -> Optional[CachedMsg]:
        buf = self._buffers[key]
        chosen = None
        for item in buf:
            if item.stamp_ns <= target_ns:
                chosen = item
            else:
                break
        return chosen

    def _latest_common_ns(self) -> Optional[int]:
        required = ["joint_states", "left_rgb", "right_rgb", "high_rgb"]
        latests = []
        for k in required:
            if len(self._buffers[k]) == 0:
                return None
            latests.append(self._buffers[k][-1].stamp_ns)
        return min(latests)

    def _start_ready_ns(self) -> Optional[int]:
        required = ["joint_states", "left_rgb", "right_rgb", "high_rgb"]
        firsts = []
        for k in required:
            if len(self._buffers[k]) == 0:
                return None
            firsts.append(self._buffers[k][0].stamp_ns)
        return max(firsts)

    # ---------- timer sampling ----------
    def _on_timer(self):
        if not self._recording:
            return

        with self._buf_lock:
            if self._frame_idx == 0:
                self.get_logger().info(
                    f"buf sizes: js={len(self._buffers['joint_states'])}, "
                    f"jc={len(self._buffers['joint_command'])}, "
                    f"l={len(self._buffers['left_rgb'])}, "
                    f"r={len(self._buffers['right_rgb'])}, "
                    f"h={len(self._buffers['high_rgb'])}"
                )

        with self._buf_lock:
            latest_common_ns = self._latest_common_ns()
            if latest_common_ns is None:
                return

            if self._episode_start_ns is None:
                start_ns = self._start_ready_ns()
                if start_ns is None:
                    return
                self._episode_start_ns = start_ns
                self._frame_idx = 0

            while True:
                target_ns = self._episode_start_ns + self._frame_idx * self._frame_period_ns

                # 첫 프레임도 못 만든 상태에서 시작점이 너무 앞서 있으면 재정렬
                if target_ns > latest_common_ns:
                    if self._frame_idx == 0:
                        self._episode_start_ns = latest_common_ns
                    break

                frame = self._build_frame(target_ns)
                if frame is None:
                    if self._frame_idx == 0:
                        self._episode_start_ns = latest_common_ns
                    break

                self._frames.append(frame)
                self._frame_idx += 1

    # ---------- packers ----------
    def _pack_joint_state(self, msg: JointState) -> Dict[str, Any]:
        return {
            "stamp": (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec)),
            "name": list(msg.name),
            "position": list(msg.position) if msg.position else [],
            "velocity": list(msg.velocity) if msg.velocity else [],
            "effort": list(msg.effort) if msg.effort else [],
        }

    def _pack_camera_info(self, msg: CameraInfo) -> Dict[str, Any]:
        return {
            "stamp": (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec)),
            "width": int(msg.width),
            "height": int(msg.height),
            "k": list(msg.k),
            "p": list(msg.p),
            "d": list(msg.d),
            "distortion_model": str(msg.distortion_model),
        }

    def _decode_rgb_numpy(self, msg: Image) -> Dict[str, Any]:
        meta = {
            "stamp": (int(msg.header.stamp.sec), int(msg.header.stamp.nanosec)),
            "height": int(msg.height),
            "width": int(msg.width),
            "encoding": str(msg.encoding),
            "step": int(msg.step),
        }

        enc = msg.encoding.lower()
        if enc not in ("rgb8", "bgr8"):
            return {"meta": meta, "np": None, "raw": bytes(msg.data)}

        buf = np.frombuffer(msg.data, dtype=np.uint8)
        h, w, step = meta["height"], meta["width"], meta["step"]
        row_bytes = w * 3

        if step == row_bytes:
            arr = buf.reshape(h, w, 3)
        else:
            arr2 = buf.reshape(h, step)
            arr = arr2[:, :row_bytes].reshape(h, w, 3)

        return {"meta": meta, "np": arr, "raw": None}

    def _build_frame(self, target_ns: int) -> Optional[Dict[str, Any]]:
        stamp_sec = target_ns // 1_000_000_000
        stamp_nsec = target_ns % 1_000_000_000

        js_item = self._latest_before_or_at("joint_states", target_ns)
        left_item = self._latest_before_or_at("left_rgb", target_ns)
        right_item = self._latest_before_or_at("right_rgb", target_ns)
        high_item = self._latest_before_or_at("high_rgb", target_ns)
        jc_item = self._latest_before_or_at("joint_command", target_ns)

        if js_item is None or left_item is None or right_item is None or high_item is None:
            return None

        js = js_item.msg
        jc = jc_item.msg if jc_item is not None else None

        left_img = left_item.msg
        right_img = right_item.msg
        high_img = high_item.msg

        wheel_vel = None
        wheel_names = None
        if jc is not None and jc.velocity and len(jc.velocity) == len(jc.name):
            wheel_vel = np.asarray(jc.velocity, dtype=np.float32)
            wheel_names = list(jc.name)

        frame: Dict[str, Any] = {
            "stamp": (int(stamp_sec), int(stamp_nsec)),
            "t": float(target_ns) * 1e-9,
            "observations": {
                "joint_states": self._pack_joint_state(js),
                "images": {
                    "lefthand_rgb": self._decode_rgb_numpy(left_img),
                    "righthand_rgb": self._decode_rgb_numpy(right_img),
                    "high_rgb": self._decode_rgb_numpy(high_img),
                },
            },
            "actions": {
                "joint_command": self._pack_joint_state(jc) if jc is not None else None,
                "wheel_velocity": wheel_vel,
                "wheel_velocity_names": wheel_names,
            },
            "source_timestamps_ns": {
                "joint_states": js_item.stamp_ns,
                "joint_command": jc_item.stamp_ns if jc_item is not None else None,
                "left_rgb": left_item.stamp_ns,
                "right_rgb": right_item.stamp_ns,
                "high_rgb": high_item.stamp_ns,
            },
        }

        if self.store_camera_info:
            if len(self._buffers["left_info"]) > 0 and len(self._buffers["right_info"]) > 0 and len(self._buffers["high_info"]) > 0:
                frame["observations"]["camera_info"] = {
                    "lefthand": self._pack_camera_info(self._buffers["left_info"][-1].msg),
                    "righthand": self._pack_camera_info(self._buffers["right_info"][-1].msg),
                    "high": self._pack_camera_info(self._buffers["high_info"][-1].msg),
                }

        return frame

    # ---------- episode file ----------
    def _find_next_episode_index(self) -> int:
        idx = 0
        while True:
            p = os.path.join(self.output_root, f"{self.episode_prefix}{idx:06d}.pkl")
            if not os.path.exists(p):
                return idx
            idx += 1

    def start_episode(self):
        if self._recording:
            self.get_logger().warn("Already recording. Press 's' first.")
            return

        with self._buf_lock:
            self._frames = []
            self._episode_start_ns = None
            self._episode_end_ns = None
            self._frame_idx = 0

            # 동적 버퍼만 초기화
            # for k in self._dynamic_keys:
            #     self._buffers[k].clear()
        if not self._recording:
                self._recording = True
                self.get_logger().info(f"START episode {self._episode_idx}")

    def stop_and_save(self):
        if not self._recording:
            self.get_logger().warn("Not recording. Press 'r' first.")
            return

        with self._buf_lock:
            self._recording = False
            self._episode_end_ns = int(self.get_clock().now().nanoseconds)

            episode_idx = self._episode_idx
            start_ns = self._episode_start_ns
            end_ns = self._episode_end_ns
            frames = list(self._frames)

        out_path = self._save_episode(episode_idx, start_ns, end_ns, frames)
        self.get_logger().info(f"SAVED {out_path} ({len(frames)} frames)")
        self._episode_idx += 1

    def _save_episode(self, episode_idx: int, start_ns: Optional[int], end_ns: Optional[int], frames: List[Dict[str, Any]]) -> str:
        out_path = os.path.join(self.output_root, f"{self.episode_prefix}{episode_idx:06d}.pkl")
        payload = {
            "version": "mobile_ai_pkl_rgb_numpy_v1",
            "task": self.task,
            "topics": {
                "joint_states": self.joint_states_topic,
                "joint_command": self.joint_command_topic,
                "lefthand_rgb": self.left_rgb_topic,
                "righthand_rgb": self.right_rgb_topic,
                "high_rgb": self.high_rgb_topic,
                "lefthand_info": self.left_info_topic if self.store_camera_info else None,
                "righthand_info": self.right_info_topic if self.store_camera_info else None,
                "high_info": self.high_info_topic if self.store_camera_info else None,
            },
            "episode": {
                "index": episode_idx,
                "start_time_ns": start_ns,
                "end_time_ns": end_ns,
                "num_frames": len(frames),
            },
            "frames": frames,
        }
        with open(out_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return out_path

    # ---------- keyboard loop ----------
    def _keyboard_loop(self):
        self.get_logger().info("Keyboard: r=start, s=stop&save, q=quit")
        while rclpy.ok() and not self._stop:
            ch = _getch_nonblocking(0.05)
            if ch is None:
                continue
            if ch == "r":
                self.start_episode()
            elif ch == "s":
                self.stop_and_save()
            elif ch == "q":
                self._stop = True
                break
        self._recording = False


def main():
    rclpy.init()
    node = MobileAIRgbRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass

        try:
            rclpy.try_shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
