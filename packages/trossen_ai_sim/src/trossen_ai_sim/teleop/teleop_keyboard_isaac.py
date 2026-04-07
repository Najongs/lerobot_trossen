"""Keyboard teleoperation for Mobile AI Isaac Sim (pure Python, no ROS2).

Provides direct joint-position control for arms/grippers and
body-frame velocity control for the mobile base.

Usage:
    from trossen_ai_sim.teleop.teleop_keyboard_isaac import KeyboardMobileTeleop

    teleop = KeyboardMobileTeleop()
    teleop.init_from_qpos(sim.qpos)
    while sim.is_running():
        if not teleop.update():
            break
        sim.set_action(teleop.action)
        sim.step()

Keys:
    Base:
      i/k       forward / backward
      j/l       rotate left / right
      space     stop base

    Left arm (lowercase):
      q/a       joint 0  +/-
      w/s       joint 1  +/-
      e/d       joint 2  +/-
      r/f       joint 3  +/-
      t/g       joint 4  +/-
      y/h       joint 5  +/-

    Right arm (UPPERCASE):
      Q/A       joint 0  +/-
      W/S       joint 1  +/-
      E/D       joint 2  +/-
      R/F       joint 3  +/-
      T/G       joint 4  +/-
      Y/H       joint 5  +/-

    Gripper:
      z/x       left gripper  open / close
      c/v       right gripper open / close

    Other:
      p         print current joint values
      ESC       quit
"""

import select
import sys
import termios
import tty
from typing import Optional

import numpy as np

from trossen_ai_sim.core.constants import (
    BASE_ANG_SCALE,
    BASE_LIN_SCALE,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    MB_ACTION_DIM,
    MB_IDX_BASE,
    MB_IDX_LEFT_ARM,
    MB_IDX_LEFT_GRIP,
    MB_IDX_RIGHT_ARM,
    MB_IDX_RIGHT_GRIP,
)

ESC = "\x1b"

HELP = """
[keyboard_mobile_teleop] Controls:

  Base:     i/k=fwd/back  j/l=rotate  space=stop
  Left arm: q/a w/s e/d r/f t/g y/h  (joint 0-5  +/-)
  Right arm:Q/A W/S E/D R/F T/G Y/H  (joint 0-5  +/-)
  Gripper:  z/x=left open/close  c/v=right open/close
  Other:    p=print state  ESC=quit
"""


def _getch_nonblocking() -> Optional[str]:
    """Read one key without blocking. Returns None if no key is available.

    Requires the terminal to already be in raw mode (set by KeyboardMobileTeleop).
    """
    r, _, _ = select.select([sys.stdin], [], [], 0.0)
    if r:
        return sys.stdin.read(1)
    return None


class KeyboardMobileTeleop:
    """Pure-Python keyboard teleop controller for Mobile AI.

    Maintains internal joint state and outputs a 16-D action vector:
        [base_v (m/s), base_w (rad/s), left_arm(6), left_grip,
         right_arm(6), right_grip]
    """

    def __init__(
        self,
        arm_step: float = 0.01,
        gripper_step: float = 0.001,
        base_lin_vel: float = BASE_LIN_SCALE,
        base_ang_vel: float = BASE_ANG_SCALE,
    ):
        """
        Args:
            arm_step:      Joint position increment per keypress (rad).
            gripper_step:  Gripper position increment per keypress (m).
            base_lin_vel:  Linear speed magnitude when driving (m/s).
            base_ang_vel:  Angular speed magnitude when turning (rad/s).
        """
        self.arm_step = arm_step
        self.gripper_step = gripper_step
        self._base_lin_vel = base_lin_vel
        self._base_ang_vel = base_ang_vel

        # Joint state
        self._arm_left = np.zeros(6)
        self._arm_right = np.zeros(6)
        self._grip_left = GRIPPER_OPEN
        self._grip_right = GRIPPER_OPEN

        # Base velocity command (body frame)
        self._base_v = 0.0   # linear  (m/s)
        self._base_w = 0.0   # angular (rad/s)

        # Key maps: key -> (joint_index, sign)
        self._key_left = {
            "q": (0, +1), "a": (0, -1),
            "w": (1, +1), "s": (1, -1),
            "e": (2, +1), "d": (2, -1),
            "r": (3, +1), "f": (3, -1),
            "t": (4, +1), "g": (4, -1),
            "y": (5, +1), "h": (5, -1),
        }
        self._key_right = {
            "Q": (0, +1), "A": (0, -1),
            "W": (1, +1), "S": (1, -1),
            "E": (2, +1), "D": (2, -1),
            "R": (3, +1), "F": (3, -1),
            "T": (4, +1), "G": (4, -1),
            "Y": (5, +1), "H": (5, -1),
        }

        # Print help now (cooked mode) so \n works as normal newline
        print(HELP)

        self._fd = sys.stdin.fileno()
        self._old_term = termios.tcgetattr(self._fd)
        self._raw_mode_active = False

    # * ----- Properties -------------------------------------------------------

    @property
    def action(self) -> np.ndarray:
        """Current 16-D action vector (read-only copy)."""
        action = np.zeros(MB_ACTION_DIM)
        action[MB_IDX_BASE] = [self._base_v, self._base_w]
        action[MB_IDX_LEFT_ARM] = self._arm_left
        action[MB_IDX_LEFT_GRIP] = self._grip_left
        action[MB_IDX_RIGHT_ARM] = self._arm_right
        action[MB_IDX_RIGHT_GRIP] = self._grip_right
        return action

    # * ----- Public Methods ---------------------------------------------------

    def start(self) -> None:
        """Switch terminal to raw mode and flush stale input.

        Call this immediately before the main control loop, after all setup
        prints are done.  Raw mode is restored by cleanup().
        """
        import time
        tty.setraw(self._fd)
        self._raw_mode_active = True
        # Wait briefly for any terminal escape sequences triggered by the mode
        # switch (e.g. focus events), then discard them all.
        time.sleep(0.05)
        termios.tcflush(self._fd, termios.TCIFLUSH)

    def init_from_qpos(self, qpos: np.ndarray) -> None:
        """Initialize arm/gripper state from sim qpos.

        Args:
            qpos: 18-D sequential layout from IsaacMobileAISim.qpos:
                  [wheel_L, wheel_R, left_arm(6), left_grip_L, left_grip_R,
                   right_arm(6), right_grip_L, right_grip_R]
        """
        self._arm_left  = qpos[2:8].copy()
        self._grip_left  = float(qpos[8])
        self._arm_right = qpos[10:16].copy()
        self._grip_right = float(qpos[16])

    def update(self) -> bool:
        """Read keyboard and update joint state.

        Returns:
            False if the user pressed ESC (quit requested).
        """
        ch = _getch_nonblocking()
        if ch is None:
            return True

        if ch == ESC:
            self._base_v = 0.0
            self._base_w = 0.0
            return False

        # Base control
        if ch == "i":
            self._base_v = +self._base_lin_vel
            self._base_w = 0.0
        elif ch == "k":
            self._base_v = -self._base_lin_vel
            self._base_w = 0.0
        elif ch == "j":
            self._base_v = 0.0
            self._base_w = +self._base_ang_vel
        elif ch == "l":
            self._base_v = 0.0
            self._base_w = -self._base_ang_vel
        elif ch == " ":
            self._base_v = 0.0
            self._base_w = 0.0

        # Left arm
        elif ch in self._key_left:
            idx, sign = self._key_left[ch]
            self._arm_left[idx] += sign * self.arm_step

        # Right arm
        elif ch in self._key_right:
            idx, sign = self._key_right[ch]
            self._arm_right[idx] += sign * self.arm_step

        # Grippers
        elif ch == "z":
            self._grip_left = min(GRIPPER_OPEN,  self._grip_left  + self.gripper_step)
        elif ch == "x":
            self._grip_left = max(GRIPPER_CLOSE, self._grip_left  - self.gripper_step)
        elif ch == "c":
            self._grip_right = min(GRIPPER_OPEN,  self._grip_right + self.gripper_step)
        elif ch == "v":
            self._grip_right = max(GRIPPER_CLOSE, self._grip_right - self.gripper_step)

        # Debug
        elif ch == "p":
            self._print_state()

        return True

    def cleanup(self) -> None:
        """Restore terminal settings."""
        if self._raw_mode_active:
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old_term)
            self._raw_mode_active = False

    # * ----- Internal Methods -------------------------------------------------

    def _print_state(self) -> None:
        # Use \r\n because terminal is in raw mode (\n alone won't carriage-return)
        sys.stdout.write(
            f"\r\nbase v={self._base_v:.3f} w={self._base_w:.3f} | "
            f"L arm={np.round(self._arm_left, 3)} grip={self._grip_left:.4f} | "
            f"R arm={np.round(self._arm_right, 3)} grip={self._grip_right:.4f}\r\n"
        )
        sys.stdout.flush()
