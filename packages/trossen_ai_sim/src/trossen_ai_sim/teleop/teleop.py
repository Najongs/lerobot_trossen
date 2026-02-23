"""Joystick + keyboard teleoperation for Trossen Mobile AI platform."""

import math
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import pinocchio as pin
import pygame
from evdev import InputDevice, ecodes, list_devices

from trossen_ai_sim.sim import (
    ACTION_DIM,
    ASSETS_DIR,
    BASE_MUJOCO_DIM,
    MUJOCO_DIM,
    MobileAISim,
)

# URDF path
URDF_PATH = str(ASSETS_DIR / "model" / "urdf" / "wxai_base.urdf")

# IK parameters (matching C++ mobile_aloha_teleop.cpp)
IK_DAMPING = 0.05
IK_SCALE = 1.0
LIN_SCALE = 0.1
ANG_SCALE = 0.2

# Base control parameters
BASE_LIN_SCALE = 0.5
BASE_ANG_SCALE = 0.3
BASE_ALPHA = 0.1  # Smoothing factor

# Gripper parameters (teleop side, different from sim.py)
GRIPPER_OPEN = 0.044
GRIPPER_CLOSE = 0.01


# ---------------------------------------------------------------------------
# Quaternion utilities (ported from C++ orientation_tools.hpp)
# ---------------------------------------------------------------------------

def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [x, y, z, w] to 3x3 rotation matrix."""
    n = np.linalg.norm(q)
    if n < 1e-10:
        return np.eye(3)
    q = q / n
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, yz, zx = x * y, y * z, z * x
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (zx + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (zx - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ])


def rotation_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to quaternion [x, y, z, w]."""
    # Using Shepperd's method
    tr = np.trace(R)
    if tr > 0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)


def quat_derivative(q: np.ndarray, omega_world: np.ndarray) -> np.ndarray:
    """Compute quaternion derivative from world-frame angular velocity.

    Matches C++ orientation_tools::quaternion_derivative:
    transforms omega from world to body frame, then computes dq/dt.
    q is [x, y, z, w].
    """
    q = q / np.linalg.norm(q)
    x, y, z, w = q

    # Quaternion multiplication matrix Q (4x4)
    Q = np.array([
        [w, -x, -y, -z],
        [x,  w, -z,  y],
        [y,  z,  w, -x],
        [z, -y,  x,  w],
    ])

    # Transform omega from world to body frame
    R_wb = quat_to_rotation(q)
    omega_b = R_wb.T @ omega_world

    omega_b_vec = np.array([0.0, omega_b[0], omega_b[1], omega_b[2]])
    q_dot = 0.5 * Q @ omega_b_vec

    # q_dot is [w_dot, x_dot, y_dot, z_dot] → return [x, y, z, w]
    return np.array([q_dot[1], q_dot[2], q_dot[3], q_dot[0]])


def integrate_quat(q: np.ndarray, omega: np.ndarray, dt: float) -> np.ndarray:
    """Integrate quaternion with angular velocity over dt.

    Matches C++ orientation_tools::get_new_quaternion.
    q is [x, y, z, w], omega is world-frame angular velocity.
    """
    dq = quat_derivative(q, omega)
    q_new = q + dq * dt
    n = np.linalg.norm(q_new)
    if n < 1e-10:
        return q
    return q_new / n


# ---------------------------------------------------------------------------
# IK solver
# ---------------------------------------------------------------------------

class ArmIK:
    """Pinocchio-based damped least-squares IK for one arm."""

    def __init__(self):
        self.model = pin.buildModelFromUrdf(URDF_PATH)
        self.data = self.model.createData()
        self.ee_frame_id = self.model.getFrameId("ee_gripper_link")

        # Joint configuration: 6 revolute + 2 prismatic (gripper)
        self.q = np.zeros(self.model.nq)

        # Desired EE pose
        self.p_des = np.zeros(3)
        self.R_des = np.eye(3)
        self.quat_des = np.array([0.0, 0.0, 0.0, 1.0])  # [x, y, z, w]

        # Current EE pose
        self.p_cur = np.zeros(3)
        self.R_cur = np.eye(3)

        self._initialized = False

    def init_from_observation(self, q_obs: np.ndarray):
        """Initialize from observed joint angles (8D: 6 joints + 2 gripper)."""
        self.q[:] = q_obs
        self._compute_fk()
        self.p_des = self.p_cur.copy()
        self.R_des = self.R_cur.copy()
        self.quat_des = rotation_to_quat(self.R_cur)
        self._initialized = True

    def _compute_fk(self):
        """Compute forward kinematics and update current EE pose."""
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        oMf = self.data.oMf[self.ee_frame_id]
        self.p_cur = oMf.translation.copy()
        self.R_cur = oMf.rotation.copy()

    def update(self, q_obs: np.ndarray, twist: np.ndarray, dt: float) -> np.ndarray:
        """Run one IK iteration.

        Args:
            q_obs: Current observed joint angles (8D).
            twist: Desired EE twist [vx, vy, vz, wx, wy, wz] (6D).
            dt: Time step.

        Returns:
            Desired joint angles (6D, excludes gripper).
        """
        self.q[:] = q_obs
        self._compute_fk()

        if not self._initialized:
            self.init_from_observation(q_obs)
            return self.q[:6].copy()

        # Integrate desired pose
        v = twist[:3]
        omega = twist[3:]
        self.p_des += v * dt
        self.quat_des = integrate_quat(self.quat_des, omega, dt)
        self.R_des = quat_to_rotation(self.quat_des)

        # Compute Jacobian (6x8, take first 6 columns for 6-DOF joints)
        pin.computeJointJacobians(self.model, self.data, self.q)
        J_full = pin.getFrameJacobian(
            self.model, self.data, self.ee_frame_id, pin.LOCAL_WORLD_ALIGNED
        )
        J = J_full[:, :6]

        # 6D error: [position_error; orientation_error]
        pos_error = self.p_des - self.p_cur

        q_current = rotation_to_quat(self.R_cur)
        q_desired = self.quat_des.copy()

        # q_error = q_desired * q_current^{-1}
        # quaternion inverse: conjugate for unit quaternion [x,y,z,w] → [-x,-y,-z,w]
        q_cur_inv = np.array(
            [-q_current[0], -q_current[1], -q_current[2], q_current[3]])
        q_error = _quat_multiply(q_desired, q_cur_inv)

        # Sign correction: ensure shortest path
        sign = math.copysign(1.0, q_error[3])
        ori_error = q_error[:3] * sign

        error = np.concatenate([pos_error, ori_error])

        # Damped Least-Squares
        damping_matrix = np.eye(6) * (IK_DAMPING ** 2)
        JJT = J @ J.T + damping_matrix
        delta_q = IK_SCALE * J.T @ np.linalg.solve(JJT, error)

        # Update desired joint positions
        q_des = self.q[:6] + delta_q
        return q_des


def _quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two quaternions [x, y, z, w]."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


# ---------------------------------------------------------------------------
# Evdev joystick reader (matches ROS2 joy node axes/button mapping)
# ---------------------------------------------------------------------------

class EvdevJoystick:
    """Read PS3/Xbox controller via evdev with ROS2 joy-compatible mapping.

    Provides 6 axes and buttons matching ROS2 joy node output:
      axes[0]=LStickX, axes[1]=LStickY, axes[2]=RStickX, axes[3]=RStickY,
      axes[4]=L2/LT, axes[5]=R2/RT
    Button indices match ROS2 joy node for PS3 controller.
    """

    # # evdev ABS codes → ROS2 joy axes index
    # _ABS_MAP = {
    #     ecodes.ABS_X: 0,    # Left stick X
    #     ecodes.ABS_Y: 1,    # Left stick Y
    #     ecodes.ABS_RX: 2,   # Right stick X (code 3)
    #     ecodes.ABS_RY: 3,   # Right stick Y (code 4)
    #     ecodes.ABS_Z: 4,    # L2 trigger (code 2)
    #     ecodes.ABS_RZ: 5,   # R2 trigger (code 5)
    # }

    # # evdev BTN codes → ROS2 joy buttons index
    # # Generic HID gamepad (BTN_TRIGGER=288 series) and
    # # standard gamepad (BTN_SOUTH=304 series) both supported.
    # _BTN_MAP = {
    #     # Generic HID gamepad (e.g. "USB Gamepad")
    #     ecodes.BTN_TRIGGER: 0,   # 1 (Cross/A)       code 288
    #     ecodes.BTN_THUMB: 1,     # 2 (Circle/B)      code 289
    #     ecodes.BTN_THUMB2: 2,    # 3 (Square/X)      code 290
    #     ecodes.BTN_TOP: 3,       # 4 (Triangle/Y)    code 291
    #     ecodes.BTN_TOP2: 4,      # L1 (LB)           code 292
    #     ecodes.BTN_PINKIE: 5,    # R1 (RB)           code 293
    #     ecodes.BTN_BASE: 6,      # L2 digital        code 294
    #     ecodes.BTN_BASE2: 7,     # R2 digital        code 295
    #     ecodes.BTN_BASE3: 8,     # SELECT            code 296
    #     ecodes.BTN_BASE4: 9,     # START             code 297
    #     ecodes.BTN_BASE5: 10,    # L3                code 298
    #     ecodes.BTN_BASE6: 11,    # R3                code 299
    #     # Standard gamepad (e.g. DualShock, Xbox)
    #     ecodes.BTN_SOUTH: 0,     # Cross/A           code 304
    #     ecodes.BTN_EAST: 1,      # Circle/B          code 305
    #     ecodes.BTN_WEST: 2,      # Square/X          code 308
    #     ecodes.BTN_NORTH: 3,     # Triangle/Y        code 307
    #     ecodes.BTN_TL: 4,        # L1 (LB)           code 310
    #     ecodes.BTN_TR: 5,        # R1 (RB)           code 311
    #     ecodes.BTN_TL2: 6,       # L2 digital        code 312
    #     ecodes.BTN_TR2: 7,       # R2 digital        code 313
    #     ecodes.BTN_SELECT: 8,    # SELECT            code 314
    #     ecodes.BTN_START: 9,     # START             code 315
    #     ecodes.BTN_THUMBL: 10,   # L3                code 317
    #     ecodes.BTN_THUMBR: 11,   # R3                code 318
    # }

    def __init__(self, device_path: str | None = None):
        self.dev: InputDevice | None = None
        self.axes = np.zeros(6)
        self.buttons = np.zeros(12, dtype=int)
        self.name = ""

        # Axis calibration: store min/max from absinfo
        self._abs_min = {}
        self._abs_max = {}

        if device_path:
            self._open(device_path)
        else:
            self._auto_detect()

    def _open(self, path: str):
        try:
            self.dev = InputDevice(path)
            self.name = self.dev.name
            self._read_absinfo()
            print(f"Joystick (evdev): {self.name}")
            print(f"  Device: {path}")
            print(
                f"  Axes: {len(self._abs_min)}, Buttons: {sum(1 for c in self._BTN_MAP if self.dev.absinfo(c) is not None or True)}")
        except (FileNotFoundError, PermissionError) as e:
            print(f"Failed to open {path}: {e}")
            self.dev = None

    def _auto_detect(self):
        """Find first device with both ABS and KEY capabilities."""
        for path in list_devices():
            try:
                dev = InputDevice(path)
                caps = dev.capabilities()
                has_abs = ecodes.EV_ABS in caps
                has_key = ecodes.EV_KEY in caps
                if has_abs and has_key:
                    abs_codes = [a[0] if isinstance(
                        a, tuple) else a for a in caps[ecodes.EV_ABS]]
                    # Must have at least sticks (ABS_X, ABS_Y)
                    if ecodes.ABS_X in abs_codes and ecodes.ABS_Y in abs_codes:
                        self.dev = dev
                        self.name = dev.name
                        self._read_absinfo()
                        n_axes = len(self._abs_min)
                        n_btns = sum(1 for c in caps.get(
                            ecodes.EV_KEY, []) if c in self._BTN_MAP)
                        print(f"Joystick (evdev): {self.name}")
                        print(f"  Device: {path}")
                        print(f"  Axes: {n_axes}, Buttons: {n_btns}")
                        return
            except (PermissionError, OSError):
                continue
        print("No joystick detected via evdev. Arm control disabled.")
        print("Use arrow keys for base control.")

    def _read_absinfo(self):
        """Read axis range information."""
        if not self.dev:
            return
        for abs_code, idx in self._ABS_MAP.items():
            info = self.dev.absinfo(abs_code)
            if info:
                self._abs_min[idx] = info.min
                self._abs_max[idx] = info.max

    def _normalize_axis(self, idx: int, raw: int) -> float:
        """Normalize axis value to [-1.0, 1.0] (sticks) or [0.0, 1.0] (triggers)."""
        if idx not in self._abs_min:
            return 0.0
        lo, hi = self._abs_min[idx], self._abs_max[idx]
        if hi == lo:
            return 0.0
        if idx >= 4:
            # Triggers: 0 to max → 0.0 to 1.0
            return float(raw - lo) / float(hi - lo)
        else:
            # Sticks: center-normalized to [-1.0, 1.0]
            mid = (lo + hi) / 2.0
            half = (hi - lo) / 2.0
            return float(raw - mid) / half

    def poll(self):
        """Read all pending events (non-blocking)."""
        if not self.dev:
            return
        try:
            while True:
                event = self.dev.read_one()
                if event is None:
                    break
                if event.type == ecodes.EV_ABS:
                    idx = self._ABS_MAP.get(event.code)
                    if idx is not None:
                        self.axes[idx] = self._normalize_axis(idx, event.value)
                elif event.type == ecodes.EV_KEY:
                    idx = self._BTN_MAP.get(event.code)
                    if idx is not None:
                        self.buttons[idx] = event.value
        except BlockingIOError:
            pass

    @property
    def connected(self) -> bool:
        return self.dev is not None

    def close(self):
        if self.dev:
            self.dev.close()
            self.dev = None


# ---------------------------------------------------------------------------
# Teleop controller
# ---------------------------------------------------------------------------

class TeleopController:
    """Joystick + keyboard teleoperation controller."""

    def __init__(self):
        # IK solvers
        self.left_ik = ArmIK()
        self.right_ik = ArmIK()

        # Base velocity (smoothed)
        self.v_base = np.zeros(2)  # [linear, angular]

        # Gripper state
        self.gripper_left = GRIPPER_OPEN
        self.gripper_right = GRIPPER_OPEN

        # Sign toggle (PS/Xbox button)
        self.sign_toggle = False

        # Joystick (evdev-based)
        self.joystick: EvdevJoystick | None = None

        # Action output
        self.action = np.zeros(ACTION_DIM)

    def init_pygame(self):
        """Initialize pygame for keyboard input and evdev for joystick."""
        pygame.init()
        self.screen = pygame.display.set_mode((300, 100))
        pygame.display.set_caption("Teleop Control")

        # Use evdev for joystick (not pygame.joystick)
        self.joystick = EvdevJoystick()
        if not self.joystick.connected:
            self.joystick = None

    def init_from_sim(self, sim: MobileAISim):
        """Initialize IK from simulation state."""
        sim.read()
        # Left arm joints: mujoco qpos indices 3..10 (6 joints + 2 gripper)
        q_left = sim.d.qpos[BASE_MUJOCO_DIM:BASE_MUJOCO_DIM + 8].copy()
        q_right = sim.d.qpos[BASE_MUJOCO_DIM + 8:BASE_MUJOCO_DIM + 16].copy()
        self.left_ik.init_from_observation(q_left)
        self.right_ik.init_from_observation(q_right)

    def read_inputs(self, dt: float):
        """Read keyboard and joystick inputs, update action."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

        # --- Keyboard: base control ---
        keys = pygame.key.get_pressed()
        v_raw = np.zeros(2)
        if keys[pygame.K_UP]:
            v_raw[0] = BASE_LIN_SCALE
        elif keys[pygame.K_DOWN]:
            v_raw[0] = -BASE_LIN_SCALE
        if keys[pygame.K_LEFT]:
            v_raw[1] = BASE_ANG_SCALE
        elif keys[pygame.K_RIGHT]:
            v_raw[1] = -BASE_ANG_SCALE

        # Smoothing
        self.v_base = BASE_ALPHA * v_raw + (1.0 - BASE_ALPHA) * self.v_base
        self.action[0] = self.v_base[0]
        self.action[1] = self.v_base[1]

        # --- Joystick: arm control (evdev, ROS2 joy-compatible) ---
        if self.joystick is None:
            return True

        js = self.joystick
        js.poll()

        # 6 axes: [LStickX, LStickY, RStickX, RStickY, L2, R2]
        axes = js.axes
        buttons = js.buttons  # 12 buttons matching ROS2 joy node indices

        def signed_btn(i: int) -> float:
            v = float(buttons[i])
            return -v if self.sign_toggle else v

        def btn_pair(pos: int, neg: int) -> float:
            if buttons[pos]:
                return 1.0
            if buttons[neg]:
                return -1.0
            return 0.0

        # Mapping matches C++ sub_joy_command exactly (ROS2 joy node indices).
        # evdev provides all 6 axes including L2(axes[4]) and R2(axes[5]).

        # Sign toggle (C++ buttons[8] = SELECT)
        self.sign_toggle = buttons[8] > 0

        # Left arm twist (C++ mapping 1:1)
        twist_left = np.zeros(6)
        twist_left[0] = axes[1]              # axes[1] LStickY → vx
        twist_left[1] = axes[0]              # axes[0] LStickX → vy
        twist_left[2] = axes[5]              # axes[5] R2/RT → vz
        twist_left[3] = -axes[4]             # axes[4] L2/LT → pitch (inverted)
        twist_left[4] = signed_btn(4)        # buttons[4] L1 → roll
        twist_left[5] = signed_btn(10)       # buttons[10] L3 → yaw
        twist_left[:3] *= LIN_SCALE
        twist_left[3:] *= ANG_SCALE

        # Right arm twist (C++ mapping 1:1)
        twist_right = np.zeros(6)
        twist_right[0] = axes[2]             # axes[2] RStickX → vx
        twist_right[1] = axes[3]             # axes[3] RStickY → vy
        twist_right[2] = btn_pair(0, 2)      # buttons[0,2] 1/3 → vz
        twist_right[3] = btn_pair(1, 3)      # buttons[1,3] 2/4 → pitch
        twist_right[4] = signed_btn(5)       # buttons[5] R1 → roll
        twist_right[5] = signed_btn(11)      # buttons[11] R3 → yaw
        twist_right[:3] *= LIN_SCALE
        twist_right[3:] *= ANG_SCALE

        # Gripper toggle (C++ buttons[6]=L2 digital, buttons[7]=R2 digital)
        self.gripper_left = GRIPPER_CLOSE if buttons[6] else GRIPPER_OPEN
        self.gripper_right = GRIPPER_CLOSE if buttons[7] else GRIPPER_OPEN

        # IK for both arms
        q_left_des = self.left_ik.update(self.left_ik.q, twist_left, dt)
        q_right_des = self.right_ik.update(self.right_ik.q, twist_right, dt)

        # Pack action: [base(2), left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]
        self.action[2:8] = q_left_des
        self.action[8] = self.gripper_left
        self.action[9:15] = q_right_des
        self.action[15] = self.gripper_right

        return True

    def update_from_sim(self, sim: MobileAISim):
        """Update IK state from simulation observation."""
        q_left = sim.d.qpos[BASE_MUJOCO_DIM:BASE_MUJOCO_DIM + 8].copy()
        q_right = sim.d.qpos[BASE_MUJOCO_DIM + 8:BASE_MUJOCO_DIM + 16].copy()
        self.left_ik.q[:] = q_left
        self.right_ik.q[:] = q_right

    def draw_status(self):
        """Draw status info on pygame window."""
        self.screen.fill((30, 30, 30))
        font = pygame.font.SysFont("monospace", 14)

        lines = [
            f"Base: lin={self.v_base[0]:+.2f}  ang={self.v_base[1]:+.2f}",
            f"Grip L: {'CLOSE' if self.gripper_left < 0.03 else 'OPEN'}  "
            f"R: {'CLOSE' if self.gripper_right < 0.03 else 'OPEN'}",
            f"Joy: {'Connected' if self.joystick else 'None'}  "
            f"Sign: {'INV' if self.sign_toggle else 'NOR'}",
        ]
        for i, line in enumerate(lines):
            surf = font.render(line, True, (200, 200, 200))
            self.screen.blit(surf, (5, 5 + i * 20))

        pygame.display.flip()

    def cleanup(self):
        """Clean up pygame and evdev."""
        if self.joystick:
            self.joystick.close()
        pygame.quit()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    debug = "--debug" in sys.argv

    print(f"MuJoCo version: {mujoco.__version__}")
    print(f"Pinocchio version: {pin.__version__}")

    sim = MobileAISim()

    # Reset to home keyframe
    key_id = mujoco.mj_name2id(sim.m, mujoco.mjtObj.mjOBJ_KEY, "home")
    mujoco.mj_resetDataKeyframe(sim.m, sim.d, key_id)
    mujoco.mj_forward(sim.m, sim.d)

    # Initialize teleop controller
    teleop = TeleopController()
    teleop.init_pygame()
    teleop.init_from_sim(sim)

    print("Teleop ready. Focus pygame window for input.")
    print("  Arrow keys: base control")
    print("  Joystick: arm control")
    print("  ESC or close window: quit")

    dt = sim.dt

    with mujoco.viewer.launch_passive(sim.m, sim.d) as viewer:
        try:
            while viewer.is_running():
                step_start = time.time()

                # Read inputs and compute IK
                if not teleop.read_inputs(dt):
                    break

                # Check ESC
                keys = pygame.key.get_pressed()
                if keys[pygame.K_ESCAPE]:
                    break

                # Debug: print joystick state
                if debug and teleop.joystick:
                    js = teleop.joystick
                    axes_str = [f"{js.axes[i]:+.2f}" for i in range(6)]
                    btns_str = [str(js.buttons[i]) for i in range(12)]
                    print(f"Axes: [{', '.join(axes_str)}]  Btns: [{', '.join(btns_str)}]",
                          end="\r")

                # Apply action to simulation
                sim.set_action(teleop.action)
                sim.step()

                # Update IK from new observation
                teleop.update_from_sim(sim)

                # Update display
                teleop.draw_status()
                viewer.sync()

                # Real-time synchronization
                elapsed = time.time() - step_start
                sleep_time = sim.m.opt.timestep - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
        finally:
            teleop.cleanup()


if __name__ == "__main__":
    main()
