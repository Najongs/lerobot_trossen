"""Isaac Sim simulation for Trossen Mobile AI platform.

IMPORTANT: SimulationApp must be created BEFORE importing this module.
All isaacsim imports are deferred to __init__ to enforce this constraint.

Example:
    from isaacsim import SimulationApp
    simulation_app = SimulationApp({"headless": False})

    from trossen_ai_sim.sim.isaac_mobile import IsaacMobileAISim
    sim = IsaacMobileAISim(simulation_app)
"""

import os

import numpy as np

from trossen_ai_sim.core.constants import (
    MB_ACTION_DIM,
    MB_CAMERA_NAMES,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    MB_IDX_BASE,
    MB_IDX_LEFT_ARM,
    MB_IDX_LEFT_GRIP,
    MB_IDX_RIGHT_ARM,
    MB_IDX_RIGHT_GRIP,
    MB_ISAAC_DEFAULT_DOF,
    MB_ISAAC_QPOS_LEFT_ARM,
    MB_ISAAC_QPOS_LEFT_GRIP_L,
    MB_ISAAC_QPOS_LEFT_GRIP_R,
    MB_ISAAC_QVEL_LEFT_WHEEL,
    MB_ISAAC_QPOS_RIGHT_ARM,
    MB_ISAAC_QPOS_RIGHT_GRIP_L,
    MB_ISAAC_QPOS_RIGHT_GRIP_R,
    MB_ISAAC_QVEL_RIGHT_WHEEL,
    MB_ISAAC_QPOS_ARM_SEQUENTIAL,
    LAB_KIM_ENV_PATH,
    MB_USD_PATH,
    WHEEL_RADIUS,
    WHEEL_TRACK,
)

# Scene prim paths
ROBOT_SCENE_PATH = "/World/mobile_ai"
ENVIRONMENT_PRIM_PATH = "/World/Environment"
CUBE_PRIM_PATH = "/World/Cube"

# Camera prim paths within the stage (USD camera names → scene prim paths)
MB_ISAAC_CAMERA_PATHS = {
    "cam_high": f"{ROBOT_SCENE_PATH}/cam_high_link/cam_high_color_frame/Camera_high",
    "cam_left_wrist": (
        f"{ROBOT_SCENE_PATH}/follower_left_camera_link"
        "/follower_left_camera_color_frame/Camera_follower_left"
    ),
    "cam_right_wrist": (
        f"{ROBOT_SCENE_PATH}/follower_right_camera_link"
        "/follower_right_camera_color_frame/Camera_follower_right"
    ),
}

# Default physics timestep (Isaac Sim default: 1/60)
DEFAULT_DT = 1.0 / 60.0

# Scene layout
ROBOT_POSITION = [1.7, 2.1, 0.2]
ROBOT_ORIENTATION = [0.7071068, 0.0, 0.0, -0.7071068]  # wxyz
CUBE_X_RANGE = [1.4, 2.3]
CUBE_Y_RANGE = [-1.5, -1.2]
CUBE_Z_HEIGHT = 1.0
CAMERA_EYE = [4.25852, 3.19759, 2.99563]
CAMERA_TARGET = [1.8, -1.35, 0.95]


class IsaacMobileAISim:
    """Isaac Sim wrapper for Trossen Mobile AI.

    Mirrors the IsaacStationaryAISim interface:
    - set_action(action)  : set 16-D action
    - step()              : physics step
    - render_cameras()    : dict[str, np.ndarray] (TODO: not yet implemented)
    - observation         : 16-D observation
    - qpos                : 18-D joint positions (sequential layout)
    - dt                  : simulation timestep
    - load_keyframe(name) : reset to default pose

    Action layout (16-D):
        [base_v (m/s), base_w (rad/s), left_arm(6), left_grip, right_arm(6), right_grip]

    qpos sequential layout (18-D):
        [left_wheel, right_wheel, left_arm(6), left_grip_L, left_grip_R,
         right_arm(6), right_grip_L, right_grip_R]
    """

    def __init__(
        self,
        simulation_app,
        mobile_ai_usd_path: str | None = None,
        env_usd_path: str | None = None,
    ):
        """Initialize Isaac Sim scene with Mobile AI robot and lab environment.

        Args:
            simulation_app: SimulationApp instance (must be created before import).
            mobile_ai_usd_path: Path to Mobile AI USD. Defaults to MB_USD_PATH.
            env_usd_path: Path to environment USD. Defaults to LAB_KIM_ENV_PATH.
        """
        # Lazy imports (must come after SimulationApp creation)
        import isaacsim.core.experimental.utils.stage as stage_utils
        import omni.timeline
        from isaacsim.core.experimental.materials import PreviewSurfaceMaterial
        from isaacsim.core.experimental.objects import Cube
        from isaacsim.core.experimental.prims import (
            Articulation,
            GeomPrim,
            RigidPrim,
            XformPrim,
        )
        from isaacsim.core.utils.viewports import set_camera_view

        self._app = simulation_app
        self._dt = DEFAULT_DT

        # Internal buffers
        self._action = np.zeros(MB_ACTION_DIM)
        self._observation = np.zeros(MB_ACTION_DIM)

        usd_path = str(mobile_ai_usd_path or MB_USD_PATH)
        env_path = str(env_usd_path or LAB_KIM_ENV_PATH)

        if not os.path.exists(usd_path):
            raise FileNotFoundError(f"Mobile AI USD not found: {usd_path}")
        if not os.path.exists(env_path):
            raise FileNotFoundError(f"Environment USD not found: {env_path}")

        # Setup stage
        simulation_app.update()
        stage_utils.create_new_stage(template="sunlight")
        stage_utils.add_reference_to_stage(
            usd_path=env_path, path=ENVIRONMENT_PRIM_PATH)
        stage_utils.add_reference_to_stage(
            usd_path=usd_path, path=ROBOT_SCENE_PATH)

        # Place robot
        robot_xform = XformPrim(ROBOT_SCENE_PATH)
        robot_xform.set_world_poses(
            positions=np.array([ROBOT_POSITION], dtype=np.float32),
            orientations=np.array([ROBOT_ORIENTATION], dtype=np.float32),
        )

        # Add task cube
        visual_material = PreviewSurfaceMaterial("/World/Looks/red")
        visual_material.set_input_values("diffuseColor", [1.0, 0.0, 0.0])
        random_x = float(np.random.uniform(*CUBE_X_RANGE))
        random_y = float(np.random.uniform(*CUBE_Y_RANGE))
        self._cube = Cube(
            paths=CUBE_PRIM_PATH,
            positions=np.array(
                [random_x, random_y, CUBE_Z_HEIGHT], dtype=np.float32),
            orientations=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            sizes=[1.0],
            scales=np.array([0.05, 0.05, 0.05], dtype=np.float32),
            reset_xform_op_properties=True,
        )
        GeomPrim(paths=self._cube.paths, apply_collision_apis=True)
        RigidPrim(paths=self._cube.paths)
        self._cube.apply_visual_materials(visual_material)

        set_camera_view(eye=CAMERA_EYE, target=CAMERA_TARGET)

        # Create articulation (direct control, no IK)
        self._articulation = Articulation(ROBOT_SCENE_PATH)

        # Start simulation
        omni.timeline.get_timeline_interface().play()
        simulation_app.update()

        # Set default pose
        default_dof = np.array([MB_ISAAC_DEFAULT_DOF])
        self._articulation.set_default_state(
            dof_positions=np.array(MB_ISAAC_DEFAULT_DOF))
        self._articulation.set_dof_positions(default_dof)
        self._articulation.set_dof_position_targets(default_dof)

        # Warm-up: let physics settle
        for _ in range(10):
            simulation_app.update()

        # Initialize robot cameras
        from isaacsim.sensors.camera import Camera

        self._cameras: dict[str, Camera] = {}
        for name in MB_CAMERA_NAMES:
            prim_path = MB_ISAAC_CAMERA_PATHS[name]
            cam = Camera(
                prim_path=prim_path,
                resolution=(CAMERA_WIDTH, CAMERA_HEIGHT),
            )
            cam.initialize()
            self._cameras[name] = cam
        simulation_app.update()

    # * ----- Properties -------------------------------------------------------

    @property
    def qpos(self) -> np.ndarray:
        """Current 18-D joint positions in sequential layout.

        Layout: [left_wheel, right_wheel, left_arm(6), left_grip_L, left_grip_R,
                 right_arm(6), right_grip_L, right_grip_R]
        """
        isaac_dof = self._articulation.get_dof_positions().numpy().flatten()
        return isaac_dof[MB_ISAAC_QPOS_ARM_SEQUENTIAL]

    @property
    def dt(self) -> float:
        """Physics timestep in seconds."""
        return self._dt

    @property
    def observation(self) -> np.ndarray:
        """Current 16-D observation (read-only copy)."""
        return self._observation.copy()

    # * ----- Public Methods ---------------------------------------------------

    def load_keyframe(self, name: str = "home") -> None:
        """Reset robot to default pose.

        Args:
            name: Ignored (kept for interface compatibility).
        """
        default_dof = np.array([MB_ISAAC_DEFAULT_DOF])
        self._articulation.set_dof_positions(default_dof)
        self._articulation.set_dof_position_targets(default_dof)
        self._app.update()

    def set_action(self, action: np.ndarray) -> None:
        """Set 16-D action from teleop controller."""
        self._action[:] = action

    def step(self) -> None:
        """Action -> DOF targets -> physics -> observation."""
        self._action_to_dof_targets()
        self._app.update()
        self._state_to_obs()

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render all robot cameras and return RGB images.

        Returns:
            dict mapping camera name → (H, W, 3) uint8 RGB array.
            If a camera frame is not yet available, it is omitted.
        """
        images: dict[str, np.ndarray] = {}
        for name, cam in self._cameras.items():
            rgba = cam.get_rgba()
            if rgba is not None and rgba.size > 0:
                images[name] = rgba[:, :, :3]
        return images

    # * ----- Internal Methods -------------------------------------------------

    def _action_to_dof_targets(self) -> None:
        """Convert 16-D action -> Isaac DOF targets.

        Action layout: [base_v, base_w, left_arm(6), left_grip, right_arm(6), right_grip]
        Isaac DOF layout (26 DOFs):
          [0-3]  caster swivel (passive, skip)
          [4]    left_wheel  (velocity-controlled)
          [5]    right_wheel (velocity-controlled)
          [6-9]  caster wheel (passive, skip)
          [10-21] arm joints  (position-controlled, interleaved L/R)
          [22-25] gripper     (position-controlled)

        Only arm/gripper DOFs receive position targets; only wheels receive
        velocity targets.  Passive caster joints are left untouched.
        """
        # --- Position targets: arms + grippers only ---
        pos_indices = (
            MB_ISAAC_QPOS_LEFT_ARM
            + MB_ISAAC_QPOS_RIGHT_ARM
            + [MB_ISAAC_QPOS_LEFT_GRIP_L, MB_ISAAC_QPOS_LEFT_GRIP_R,
               MB_ISAAC_QPOS_RIGHT_GRIP_L, MB_ISAAC_QPOS_RIGHT_GRIP_R]
        )
        pos_values = list(self._action[MB_IDX_LEFT_ARM])
        pos_values += list(self._action[MB_IDX_RIGHT_ARM])
        grip_left = float(self._action[MB_IDX_LEFT_GRIP])
        grip_right = float(self._action[MB_IDX_RIGHT_GRIP])
        pos_values += [grip_left, grip_left, grip_right, grip_right]

        pos_targets = np.zeros(26)
        for idx, val in zip(pos_indices, pos_values):
            pos_targets[idx] = val
        self._articulation.set_dof_position_targets(pos_targets.reshape(1, -1))

        # --- Velocity targets: wheels only ---
        v, w = float(self._action[MB_IDX_BASE][0]), float(
            self._action[MB_IDX_BASE][1])
        omega_left = (v - w * WHEEL_TRACK / 2.0) / WHEEL_RADIUS
        omega_right = (v + w * WHEEL_TRACK / 2.0) / WHEEL_RADIUS
        vel_targets = np.zeros(26)
        vel_targets[MB_ISAAC_QVEL_LEFT_WHEEL] = omega_left
        vel_targets[MB_ISAAC_QVEL_RIGHT_WHEEL] = omega_right
        self._articulation.set_dof_velocity_targets(vel_targets.reshape(1, -1))

    def _state_to_obs(self) -> None:
        """Convert Isaac state -> 16-D observation."""
        isaac_dof = self._articulation.get_dof_positions().numpy().flatten()

        # Left arm
        self._observation[MB_IDX_LEFT_ARM] = isaac_dof[MB_ISAAC_QPOS_LEFT_ARM]
        self._observation[MB_IDX_LEFT_GRIP] = (
            isaac_dof[MB_ISAAC_QPOS_LEFT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Right arm
        self._observation[MB_IDX_RIGHT_ARM] = isaac_dof[MB_ISAAC_QPOS_RIGHT_ARM]
        self._observation[MB_IDX_RIGHT_GRIP] = (
            isaac_dof[MB_ISAAC_QPOS_RIGHT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Base: wheel velocities → body-frame (v, w)
        isaac_vel = self._articulation.get_dof_velocities().numpy().flatten()
        omega_left = float(isaac_vel[MB_ISAAC_QVEL_LEFT_WHEEL])
        omega_right = float(isaac_vel[MB_ISAAC_QVEL_RIGHT_WHEEL])
        v = (omega_left + omega_right) * WHEEL_RADIUS / 2.0
        w = (omega_right - omega_left) * WHEEL_RADIUS / WHEEL_TRACK
        self._observation[MB_IDX_BASE] = [v, w]
