"""Joystick teleoperation for Trossen Stationary AI (bimanual) platform.

Reads pygame joystick (arm EE twist), solves DLS-based inverse kinematics
via Pinocchio, and outputs a 14-D action:

    action[0:6]   left arm joints    [joint_0 .. joint_5]
    action[6]     left gripper       position (meters)
    action[7:13]  right arm joints   [joint_0 .. joint_5]
    action[13]    right gripper      position (meters)
"""

import numpy as np
import pygame

from icecream import ic

from trossen_ai_sim.core.constants import (
    ST_ACTION_DIM,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    ST_IDX_LEFT_ARM,
    ST_IDX_LEFT_GRIP,
    ST_IDX_RIGHT_ARM,
    ST_IDX_RIGHT_GRIP,
    ST_SEQ_QPOS_LEFT_FULL,
    ST_SEQ_QPOS_RIGHT_FULL,
    IK_ANG_SCALE,
    IK_LIN_SCALE,
)
from trossen_ai_sim.core.ik import ArmIK


class StationaryTeleopController:
    """Joystick teleoperation controller for Stationary AI.

    Input:
    - Joystick: dual sticks + buttons -> EE twist -> DLS IK -> arm joint positions

    Output: 14-D action vector accessible via ``action`` property.
    """

    # * ----- Constructor --------------------------------------------------------------------------
    def __init__(self):
        self._left_ik = ArmIK()
        self._right_ik = ArmIK()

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
        self._action = np.zeros(ST_ACTION_DIM)

    # * ----- Getters ------------------------------------------------------------------------------
    @property
    def action(self) -> np.ndarray:
        """Current 14-D action vector (read-only copy)."""
        return self._action.copy()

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
        pygame.display.set_caption("Teleop Control (Stationary)")

        if pygame.joystick.get_count() > 0:
            self._joy = pygame.joystick.Joystick(0)
            self._joy.init()
            print(f"Joystick: {self._joy.get_name()}")
            print(f"  Axes: {self._joy.get_numaxes()}  "
                  f"Buttons: {self._joy.get_numbuttons()}  "
                  f"Hats: {self._joy.get_numhats()}")
        else:
            print("No joystick detected. Arms cannot be controlled.")

    def cleanup(self) -> None:
        """Release pygame resources."""
        pygame.quit()

    # IK initialization
    def init_from_qpos(self, qpos: np.ndarray) -> None:
        """Initialize IK solvers from MuJoCo qpos.

        Args:
            qpos: full MuJoCo qpos (16-D: left(8) + right(8), no base)
        """
        # q_left = qpos[0:8].copy()
        # q_right = qpos[8:16].copy()
        q_left = qpos[ST_SEQ_QPOS_LEFT_FULL].copy()
        q_right = qpos[ST_SEQ_QPOS_RIGHT_FULL].copy()
        self._left_ik.init_from_joints(q_left)
        self._right_ik.init_from_joints(q_right)

    # Main update loop
    def update(self, qpos: np.ndarray, dt: float) -> bool:
        """Read inputs, solve IK, and update action.

        Args:
            qpos: current sequential 16-D qpos (for IK feedback).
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

        if self._joy is not None:
            self._update_arms(qpos, dt)

        self._draw_status()
        return True

    # * ----- Methods (Internal) -------------------------------------------------------------------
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

        # IK solve (no base offset: qpos[0:8]=left, qpos[8:16]=right)
        # q_left = qpos[0:8]
        # q_right = qpos[8:16]
        q_left = qpos[ST_SEQ_QPOS_LEFT_FULL]
        q_right = qpos[ST_SEQ_QPOS_RIGHT_FULL]

        q_left_des = self._left_ik.update(q_left, twist_left, dt)
        q_right_des = self._right_ik.update(q_right, twist_right, dt)

        # Pack action
        self._action[ST_IDX_LEFT_ARM] = q_left_des
        self._action[ST_IDX_LEFT_GRIP] = self._gripper_left
        self._action[ST_IDX_RIGHT_ARM] = q_right_des
        self._action[ST_IDX_RIGHT_GRIP] = self._gripper_right

    # UI
    def _draw_status(self) -> None:
        """Render status info on pygame window."""
        if self._screen is None:
            return
        self._screen.fill((30, 30, 30))
        font = pygame.font.SysFont("monospace", 14)
        lines = [
            f"Grip L:{'CLS' if self._gripper_left < 0.03 else 'OPN'}"
            f"  R:{'CLS' if self._gripper_right < 0.03 else 'OPN'}",
            f"Joy:{'OK' if self._joy else 'N/A'}"
            f"  Sign:{'INV' if self._sign_toggle else 'NOR'}",
        ]
        for i, line in enumerate(lines):
            surf = font.render(line, True, (200, 200, 200))
            self._screen.blit(surf, (5, 5 + i * 20))
        pygame.display.flip()
