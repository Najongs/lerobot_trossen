"""Isaac Sim simulation for Trossen Stationary AI (bimanual) platform.

IMPORTANT: SimulationApp must be created BEFORE importing this module.
All isaacsim imports are deferred to __init__ to enforce this constraint.

Example:
    from isaacsim import SimulationApp
    simulation_app = SimulationApp({"headless": False})

    from trossen_ai_sim.sim.isaac_stationary import IsaacStationaryAI
    sim = IsaacStationaryAI(simulation_app)
"""

import numpy as np

from trossen_ai_sim.core.constants import (
    ST_ACTION_DIM,
    ST_CAMERA_NAMES,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    ST_IDX_LEFT_ARM,
    ST_IDX_LEFT_GRIP,
    ST_IDX_RIGHT_ARM,
    ST_IDX_RIGHT_GRIP,
    ST_ISAAC_QPOS_LEFT_ARM,
    ST_ISAAC_QPOS_LEFT_GRIP_L,
    ST_ISAAC_QPOS_RIGHT_ARM,
    ST_ISAAC_QPOS_RIGHT_GRIP_L,
    ST_ISAAC_QPOS_SEQUENTIAL,
    ST_ISAAC_CTRL_LEFT_ARM,
    ST_ISAAC_CTRL_RIGHT_ARM,
    ST_ISAAC_CTRL_LEFT_GRIP_L,
    ST_ISAAC_CTRL_LEFT_GRIP_R,
    ST_ISAAC_CTRL_RIGHT_GRIP_L,
    ST_ISAAC_CTRL_RIGHT_GRIP_R,
    ST_ISAAC_HOME_POSE,
    ST_USD_PATH,  # ? necessary
)

# Scene paths
ROBOT_SCENE_PATH = "/World/stationary_ai"  # ? necessary

# Default physics timestep (Isaac Sim default: 1/60)
DEFAULT_DT = 1.0 / 60.0


class IsaacStationaryAI:
    """Isaac Sim wrapper for Trossen Stationary AI.

    Handles:
    - 14-D action -> 14-D Isaac ctrl (1:1, gripper L/R linked by equality constraint)
    - 16-D Isaac qpos -> 14-D observation conversion
    - Camera rendering (4 cameras) # TODO: not yet implemented
    - Physics stepping
    """

    # * ----- Constructor --------------------------------------------------------------------------

    def __init__(self, simulation_app, usd_path: str | None = None):
        """Initialize Isaac Sim scene with Stationary AI robot.

        Args:
            simulation_app: SimulationApp instance (must be created before import).
            usd_path: Path to task USD file (contains robot + scene + objects at /World).
                      Defaults to ST_USD_PATH (robot-only, loaded at ROBOT_SCENE_PATH).
        """
        # Lazy imports (must come after SimulationApp creation)
        import isaacsim.core.experimental.utils.stage as stage_utils
        import omni.timeline
        from isaacsim.core.experimental.prims import Articulation

        self._app = simulation_app
        self._dt = DEFAULT_DT

        # Internal buffers
        self._action = np.zeros(ST_ACTION_DIM)
        self._observation = np.zeros(ST_ACTION_DIM)

        simulation_app.update()

        if usd_path is None:
            # Robot-only fallback: load robot USD directly at ROBOT_SCENE_PATH
            stage_utils.create_new_stage(template="sunlight")
            stage_utils.add_reference_to_stage(
                usd_path=str(ST_USD_PATH),
                path=ROBOT_SCENE_PATH,
            )
        else:
            # Task USD: full scene (robot + environment + objects) at /World
            # base.usda inside the task USD provides lighting — no template needed
            stage_utils.create_new_stage()
            stage_utils.add_reference_to_stage(
                usd_path=usd_path,
                path="/World",
            )

        # Create articulation (direct control, no IK — teleop handles IK)
        self._articulation = Articulation(ROBOT_SCENE_PATH)

        # Start simulation
        omni.timeline.get_timeline_interface().play()
        simulation_app.update()

        # Set default pose
        default_dof = np.array([ST_ISAAC_HOME_POSE])
        self._articulation.set_default_state(
            dof_positions=ST_ISAAC_HOME_POSE)
        self._articulation.set_dof_positions(default_dof)
        self._articulation.set_dof_position_targets(default_dof)

        # Warm-up: let physics settle
        for _ in range(10):
            simulation_app.update()

    # * ----- Getters ------------------------------------------------------------------------------

    @property
    def qpos(self) -> np.ndarray:
        """Current 16-D joint positions in sequential layout (teleop-compatible, matched to URDF).

        Layout: [left_arm(6), left_grip_L, left_grip_R,
                 right_arm(6), right_grip_L, right_grip_R]
        """
        isaac_qpos = self._articulation.get_dof_positions().numpy().flatten()
        return isaac_qpos[ST_ISAAC_QPOS_SEQUENTIAL]

    @property
    def dt(self) -> float:
        """Physics timestep in seconds."""
        return self._dt

    @property
    def observation(self) -> np.ndarray:
        """Current 14-D observation (read-only copy)."""
        return self._observation.copy()

    # * ----- Methods (Public) ---------------------------------------------------------------------

    def load_keyframe(self, name: str = "home") -> None:
        """Reset robot to default pose.

        Args:
            name: Ignored (Isaac has no keyframe concept). Kept for interface compat.
        """
        # TODO: set Isaac home pose
        default_dof = np.array([ST_ISAAC_HOME_POSE])
        self._articulation.set_dof_positions(default_dof)
        self._articulation.set_dof_position_targets(default_dof)
        self._app.update()

    def set_action(self, action: np.ndarray) -> None:
        """Set 14-D action from teleop controller."""
        self._action[:] = action

    def step(self) -> None:
        """Action -> ctrl -> physics -> observation."""
        self._action_to_ctrl()
        self._app.update()
        self._state_to_obs()

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render all cameras and return RGB images."""
        # TODO: Camera rendering not yet implemented. Returns empty dict.
        return {}

    # * ----- Methods (Private) --------------------------------------------------------------------

    def _action_to_ctrl(self) -> None:
        """Convert 14-D action -> 16-D Isaac ctrl.

        Action layout: [left_arm(6), left_grip(1), right_arm(6), right_grip(1)]
        Isaac layout:  [left_arm(6), right_arm(6), left_grip(2), right_grip(2)]
        Unlike MuJoCo, Gripper L/R carriages control command should be delivered by each in Isaac
        """
        isaac_ctrl = np.zeros(len(ST_ISAAC_HOME_POSE))

        # Left arm
        # for i, isaac_idx in enumerate(ST_ISAAC_CTRL_LEFT_ARM):
        #     isaac_ctrl[isaac_idx] = self._action[ST_IDX_LEFT_ARM][i]
        isaac_ctrl[ST_ISAAC_CTRL_LEFT_ARM] = self._action[ST_IDX_LEFT_ARM]

        # Left gripper (mirror to both fingers)
        grip_left = self._action[ST_IDX_LEFT_GRIP]
        isaac_ctrl[ST_ISAAC_CTRL_LEFT_GRIP_L] = isaac_ctrl[ST_ISAAC_CTRL_LEFT_GRIP_R] = grip_left

        # Right arm
        isaac_ctrl[ST_ISAAC_CTRL_RIGHT_ARM] = self._action[ST_IDX_RIGHT_ARM]

        # Right gripper (mirror to both fingers)
        grip_right = self._action[ST_IDX_RIGHT_GRIP]
        isaac_ctrl[ST_ISAAC_CTRL_RIGHT_GRIP_L] = isaac_ctrl[ST_ISAAC_CTRL_RIGHT_GRIP_R] = grip_right

        self._articulation.set_dof_position_targets(isaac_ctrl.reshape(1, -1))

    def _state_to_obs(self) -> None:
        """Convert Isaac state -> 14-D observation.

        Arms: joint positions pass-through
        Grippers: raw position -> normalized [0, 1]

        Isaac qpos layout:
            qpos[0, 2, 4, 6, 8, 10]  left arm joints
            qpos[1, 3, 5, 7, 9, 11]  right arm joints
            qpos[12:14]              left gripper pair 
            qpos[14:16]              right gripper pair
        """
        isaac_qpos = self._articulation.get_dof_positions().numpy().flatten()

        # Left arm
        self._observation[ST_IDX_LEFT_ARM] = isaac_qpos[ST_ISAAC_QPOS_LEFT_ARM]
        self._observation[ST_IDX_LEFT_GRIP] = (
            isaac_qpos[ST_ISAAC_QPOS_LEFT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Right arm
        self._observation[ST_IDX_RIGHT_ARM] = isaac_qpos[ST_ISAAC_QPOS_RIGHT_ARM]
        self._observation[ST_IDX_RIGHT_GRIP] = (
            isaac_qpos[ST_ISAAC_QPOS_RIGHT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)
