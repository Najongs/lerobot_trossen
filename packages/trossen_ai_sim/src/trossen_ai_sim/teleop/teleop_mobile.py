"""Joystick + keyboard teleoperation for Trossen Mobile AI platform.

Reads pygame keyboard (base velocity) and pygame joystick (arm EE twist),
solves DLS-based inverse kinematics via Pinocchio, and outputs a 16-D action:

    action[0:2]   base velocity      [linear_vel, angular_vel]
    action[2:8]   left arm joints    [joint_0 .. joint_5]
    action[8]     left gripper       position (meters)
    action[9:15]  right arm joints   [joint_0 .. joint_5]
    action[15]    right gripper      position (meters)
"""

import numpy as np
import pygame

from icecream import ic

from trossen_ai_sim.core.constants import (
    ACTION_DIM,
    BASE_ANG_SCALE,
    BASE_LIN_SCALE,
    BASE_MUJOCO_DIM,
    BASE_SMOOTHING_ALPHA,
    CTRL_DT,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    IDX_BASE,
    IDX_LEFT_ARM,
    IDX_LEFT_GRIP,
    IDX_RIGHT_ARM,
    IDX_RIGHT_GRIP,
    IK_ANG_SCALE,
    IK_LIN_SCALE,
)
from trossen_ai_sim.core.ik import ArmIK


class TeleopController:
    """Keyboard + joystick teleoperation controller.

    Input:
    - Keyboard: arrow keys -> base velocity (linear + angular)
    - Joystick: dual sticks + buttons -> EE twist -> DLS IK -> arm joint positions

    Output: 16-D action vector accessible via ``action`` property.
    """

    # * ----- Constructor --------------------------------------------------------------------------
    def __init__(self):
        self._left_ik = ArmIK()
        self._right_ik = ArmIK()

        # Base velocity (exponentially smoothed)
        self._v_base = np.zeros(2)  # [linear, angular]

        # Gripper state
        self._gripper_left = GRIPPER_OPEN
        self._gripper_right = GRIPPER_OPEN

        # Sign toggle for joystick directions (SELECT button)
        self._sign_toggle = False

        # Pygame handles
        self._joy: pygame.joystick.JoystickType | None = None
        self._screen: pygame.Surface | None = None

        # EE twist commands (for debugging / logging)
        self._twist_left = np.zeros(6)
        self._twist_right = np.zeros(6)

        # Output action
        self._action = np.zeros(ACTION_DIM)

    # * ----- Getters ------------------------------------------------------------------------------
    @property
    def action(self) -> np.ndarray:
        """Current 16-D action vector (read-only copy)."""
        return self._action.copy()

    @property
    def base_velocity(self) -> np.ndarray:
        """Smoothed base velocity [linear, angular] (read-only copy)."""
        return self._v_base.copy()

    @property
    def joystick_connected(self) -> bool:
        return self._joy is not None

    @property
    def twist_left(self) -> np.ndarray:
        """Left arm EE twist [vx,vy,vz,wx,wy,wz] (read-only copy)."""
        return self._twist_left.copy()

    @property
    def twist_right(self) -> np.ndarray:
        """Right arm EE twist [vx,vy,vz,wx,wy,wz] (read-only copy)."""
        return self._twist_right.copy()

    # * ----- Methods (Public) ---------------------------------------------------------------------
    # Lifecycle
    def init(self) -> None:
        """Initialize pygame window and joystick."""
        pygame.init()
        pygame.joystick.init()
        self._screen = pygame.display.set_mode((300, 100))
        pygame.display.set_caption("Teleop Control")

        if pygame.joystick.get_count() > 0:
            self._joy = pygame.joystick.Joystick(0)
            self._joy.init()
            print(f"Joystick: {self._joy.get_name()}")
            print(f"  Axes: {self._joy.get_numaxes()}  "
                  f"Buttons: {self._joy.get_numbuttons()}  "
                  f"Hats: {self._joy.get_numhats()}")
        else:
            print("No joystick detected. Keyboard only (base control).")

    def cleanup(self) -> None:
        """Release pygame resources."""
        pygame.quit()

    # IK initialization
    def init_from_qpos(self, qpos: np.ndarray) -> None:
        """Initialize IK solvers from MuJoCo qpos.

        Args:
            qpos: full MuJoCo qpos (19-D: base(3) + left(8) + right(8))
        """
        q_left = qpos[BASE_MUJOCO_DIM:BASE_MUJOCO_DIM + 8].copy()
        q_right = qpos[BASE_MUJOCO_DIM + 8:BASE_MUJOCO_DIM + 16].copy()
        self._left_ik.init_from_joints(q_left)
        self._right_ik.init_from_joints(q_right)

    # Main update loop
    def update(self, qpos: np.ndarray, dt: float = CTRL_DT) -> bool:
        """Read inputs, solve IK, and update action.

        Args:
            qpos: current MuJoCo qpos (for IK feedback).
            dt:   control timestep.

        Returns:
            False if the user requested quit (ESC / window close).
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

        keys = pygame.key.get_pressed()
        if keys[pygame.K_ESCAPE]:
            return False

        self._update_base(keys)

        if self._joy is not None:
            self._update_arms(qpos, dt)

        self._draw_status()
        return True

    # * ----- Methods (Internal) -------------------------------------------------------------------
    # Base control
    def _update_base(self, keys: pygame.key.ScancodeWrapper) -> None:
        """Read keyboard and update base velocity with exponential smoothing."""
        v_raw = np.zeros(2)
        if keys[pygame.K_UP]:
            v_raw[0] = BASE_LIN_SCALE
        if keys[pygame.K_DOWN]:
            v_raw[0] = -1.0 * BASE_LIN_SCALE
        if keys[pygame.K_LEFT]:
            v_raw[1] = BASE_ANG_SCALE
        if keys[pygame.K_RIGHT]:
            v_raw[1] = -1.0 * BASE_ANG_SCALE

        alpha = BASE_SMOOTHING_ALPHA
        self._v_base = alpha * v_raw + (1.0 - alpha) * self._v_base
        self._action[IDX_BASE] = self._v_base

    # Arm IK control
    def _update_arms(self, qpos: np.ndarray, dt: float) -> None:
        """Read joystick, compute IK, and update arm/gripper action."""
        joy = self._joy

        n_axes = joy.get_numaxes()
        n_btns = joy.get_numbuttons()
        n_hats = joy.get_numhats()

        def axis(i: int) -> float:
            return joy.get_axis(i) if i < n_axes else 0.0

        def btn(i: int) -> int:
            return joy.get_button(i) if i < n_btns else 0

        def hat(i: int, axis: int) -> float:
            """Get hat value. axis: 0=x (left/right), 1=y (up/down)."""
            if i < n_hats:
                return float(joy.get_hat(i)[axis])
            return 0.0

        def signed(i: int) -> float:
            v = float(btn(i))
            return -v if self._sign_toggle else v

        def btn_pair(pos: int, neg: int) -> float:
            if btn(pos):
                return 1.0
            if btn(neg):
                return -1.0
            return 0.0

        # Sign toggle (SELECT = button 8)
        self._sign_toggle = btn(8) > 0

        # Left arm twist
        twist_left = np.array([
            -axis(1),          # LStickY -> vx
            -axis(0),          # LStickX -> vy
            hat(0, 1),         # D-PAD up/down (y-axis) -> vz
            -hat(0, 0),        # D-PAD left/right (x-axis) -> roll (inverted)
            signed(4),         # L1 -> pitch
            signed(10),        # L3 -> yaw
        ])
        twist_left[:3] *= IK_LIN_SCALE
        twist_left[3:] *= IK_ANG_SCALE

        # Right arm twist
        twist_right = np.array([
            -axis(2),          # RStickX -> vx
            -axis(3),          # RStickY -> vy
            btn_pair(0, 2),    # 1/3 -> vz
            btn_pair(3, 1),    # 4/2 -> roll
            signed(5),         # R1 -> pitch
            signed(11),        # R3 -> yaw
        ])
        twist_right[:3] *= IK_LIN_SCALE
        twist_right[3:] *= IK_ANG_SCALE

        # Store twist for debugging / logging
        self._twist_left = twist_left
        self._twist_right = twist_right

        # Gripper toggle (L2=btn6, R2=btn7 digital)
        self._gripper_left = GRIPPER_CLOSE if btn(6) else GRIPPER_OPEN
        self._gripper_right = GRIPPER_CLOSE if btn(7) else GRIPPER_OPEN

        # IK solve
        q_left = qpos[BASE_MUJOCO_DIM:BASE_MUJOCO_DIM + 8]
        q_right = qpos[BASE_MUJOCO_DIM + 8:BASE_MUJOCO_DIM + 16]

        q_left_des = self._left_ik.update(q_left, twist_left, dt)
        q_right_des = self._right_ik.update(q_right, twist_right, dt)

        # Pack action
        self._action[IDX_LEFT_ARM] = q_left_des
        self._action[IDX_LEFT_GRIP] = self._gripper_left
        self._action[IDX_RIGHT_ARM] = q_right_des
        self._action[IDX_RIGHT_GRIP] = self._gripper_right

    # UI
    def _draw_status(self) -> None:
        """Render status info on pygame window."""
        if self._screen is None:
            return
        self._screen.fill((30, 30, 30))
        font = pygame.font.SysFont("monospace", 14)
        lines = [
            f"Base: lin={self._v_base[0]:+.2f}  ang={self._v_base[1]:+.2f}",
            f"Grip L:{'CLS' if self._gripper_left < 0.03 else 'OPN'}"
            f"  R:{'CLS' if self._gripper_right < 0.03 else 'OPN'}",
            f"Joy:{'OK' if self._joy else 'N/A'}"
            f"  Sign:{'INV' if self._sign_toggle else 'NOR'}",
        ]
        for i, line in enumerate(lines):
            surf = font.render(line, True, (200, 200, 200))
            self._screen.blit(surf, (5, 5 + i * 20))
        pygame.display.flip()
