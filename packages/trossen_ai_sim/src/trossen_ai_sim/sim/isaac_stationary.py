"""Isaac Sim simulation for Trossen Stationary AI (bimanual) platform.

IMPORTANT: SimulationApp must be created BEFORE importing this module.
All isaacsim imports are deferred to __init__ to enforce this constraint.

Example:
    from isaacsim import SimulationApp
    simulation_app = SimulationApp({"headless": False})

    from trossen_ai_sim.sim.isaac_stationary import IsaacStationaryAISim
    sim = IsaacStationaryAISim(simulation_app)
"""

import numpy as np

from trossen_ai_sim.core.constants import (
    GRIPPER_CLOSE,
    GRIPPER_OPEN,
    ST_ACTION_DIM,
    ST_ISAAC_DEFAULT_DOF,
    ST_ISAAC_IDX_LEFT_ARM,
    ST_ISAAC_IDX_LEFT_GRIP_L,
    ST_ISAAC_IDX_LEFT_GRIP_R,
    ST_ISAAC_IDX_RIGHT_ARM,
    ST_ISAAC_IDX_RIGHT_GRIP_L,
    ST_ISAAC_IDX_RIGHT_GRIP_R,
    ST_ISAAC_TO_SEQUENTIAL,
    ST_IDX_LEFT_ARM,
    ST_IDX_LEFT_GRIP,
    ST_IDX_RIGHT_ARM,
    ST_IDX_RIGHT_GRIP,
    ST_USD_PATH,
)

# Scene paths
ROBOT_SCENE_PATH = "/World/stationary_ai"

# Default physics timestep (Isaac Sim default: 1/60)
DEFAULT_DT = 1.0 / 60.0


class IsaacStationaryAISim:
    """Isaac Sim wrapper for Trossen Stationary AI.

    Mirrors the StationaryAISim (MuJoCo) interface:
    - set_action(action)  : set 14-D action
    - step()              : physics step
    - render_cameras()    : dict[str, np.ndarray] (TODO: not yet implemented)
    - observation         : 14-D observation
    - qpos                : 16-D joint positions (sequential layout)
    - dt                  : simulation timestep
    - load_keyframe(name) : reset to default pose
    """

    def __init__(self, simulation_app, usd_path: str | None = None):
        """Initialize Isaac Sim scene with Stationary AI robot.

        Args:
            simulation_app: SimulationApp instance (must be created before import).
            usd_path: Path to robot USD file. Defaults to ST_USD_PATH.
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

        # Setup scene
        usd_path = usd_path or str(ST_USD_PATH)
        simulation_app.update()

        stage_utils.create_new_stage(template="sunlight")
        stage_utils.add_reference_to_stage(
            usd_path=usd_path,
            path=ROBOT_SCENE_PATH,
        )

        # Create articulation (direct control, no IK — teleop handles IK)
        self._articulation = Articulation(ROBOT_SCENE_PATH)

        # Start simulation
        omni.timeline.get_timeline_interface().play()
        simulation_app.update()

        # Set default pose
        default_dof = np.array([ST_ISAAC_DEFAULT_DOF])
        self._articulation.set_default_state(dof_positions=ST_ISAAC_DEFAULT_DOF)
        self._articulation.set_dof_positions(default_dof)
        self._articulation.set_dof_position_targets(default_dof)

        # Warm-up: let physics settle
        for _ in range(10):
            simulation_app.update()

    # * ----- Properties -------------------------------------------------------

    @property
    def qpos(self) -> np.ndarray:
        """Current 16-D joint positions in sequential layout (teleop-compatible).

        Layout: [left_arm(6), left_grip_L, left_grip_R,
                 right_arm(6), right_grip_L, right_grip_R]
        """
        isaac_dof = self._articulation.get_dof_positions().numpy().flatten()
        return isaac_dof[ST_ISAAC_TO_SEQUENTIAL]

    @property
    def dt(self) -> float:
        """Physics timestep in seconds."""
        return self._dt

    @property
    def observation(self) -> np.ndarray:
        """Current 14-D observation (read-only copy)."""
        return self._observation.copy()

    # * ----- Public Methods ---------------------------------------------------

    def load_keyframe(self, name: str = "home") -> None:
        """Reset robot to default pose.

        Args:
            name: Ignored (Isaac has no keyframe concept). Kept for interface compat.
        """
        default_dof = np.array([ST_ISAAC_DEFAULT_DOF])
        self._articulation.set_dof_positions(default_dof)
        self._articulation.set_dof_position_targets(default_dof)
        self._app.update()

    def set_action(self, action: np.ndarray) -> None:
        """Set 14-D action from teleop controller."""
        self._action[:] = action

    def step(self) -> None:
        """Action -> DOF targets -> physics -> observation."""
        self._action_to_dof_targets()
        self._app.update()
        self._state_to_obs()

    def render_cameras(self) -> dict[str, np.ndarray]:
        """Render all cameras and return RGB images.

        TODO: Camera rendering not yet implemented. Returns empty dict.
        """
        return {}

    # * ----- Internal Methods -------------------------------------------------

    def _action_to_dof_targets(self) -> None:
        """Convert 14-D action -> Isaac DOF position targets.

        Action layout: [left_arm(6), left_grip(1), right_arm(6), right_grip(1)]
        Isaac DOF layout: interleaved arms + gripper block
        """
        targets = np.zeros(16)

        # Left arm
        for i, isaac_idx in enumerate(ST_ISAAC_IDX_LEFT_ARM):
            targets[isaac_idx] = self._action[ST_IDX_LEFT_ARM][i]

        # Left gripper (mirror to both fingers)
        grip_left = self._action[ST_IDX_LEFT_GRIP]
        targets[ST_ISAAC_IDX_LEFT_GRIP_L] = grip_left
        targets[ST_ISAAC_IDX_LEFT_GRIP_R] = grip_left

        # Right arm
        for i, isaac_idx in enumerate(ST_ISAAC_IDX_RIGHT_ARM):
            targets[isaac_idx] = self._action[ST_IDX_RIGHT_ARM][i]

        # Right gripper (mirror to both fingers)
        grip_right = self._action[ST_IDX_RIGHT_GRIP]
        targets[ST_ISAAC_IDX_RIGHT_GRIP_L] = grip_right
        targets[ST_ISAAC_IDX_RIGHT_GRIP_R] = grip_right

        self._articulation.set_dof_position_targets(targets.reshape(1, -1))

    def _state_to_obs(self) -> None:
        """Convert Isaac state -> 14-D observation.

        Arms: joint positions pass-through
        Grippers: raw position -> normalized [0, 1]
        """
        isaac_dof = self._articulation.get_dof_positions().numpy().flatten()

        # Left arm
        self._observation[ST_IDX_LEFT_ARM] = isaac_dof[ST_ISAAC_IDX_LEFT_ARM]
        self._observation[ST_IDX_LEFT_GRIP] = (
            isaac_dof[ST_ISAAC_IDX_LEFT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)

        # Right arm
        self._observation[ST_IDX_RIGHT_ARM] = isaac_dof[ST_ISAAC_IDX_RIGHT_ARM]
        self._observation[ST_IDX_RIGHT_GRIP] = (
            isaac_dof[ST_ISAAC_IDX_RIGHT_GRIP_L] - GRIPPER_CLOSE
        ) / (GRIPPER_OPEN - GRIPPER_CLOSE)
