"""LeRobot env plugin for gym_trossen_ai.

Registers TrossenAiEnv as a LeRobot env type ("trossen_ai") so that
lerobot_eval can discover and instantiate it via:

    --env.type=trossen_ai
    --env.task=StationaryAiTransferCube-v0
    --env.discover_packages_path=gym_trossen_ai.lerobot_plugin
"""

from dataclasses import dataclass, field

from lerobot.envs.configs import EnvConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

from trossen_ai_sim.core.constants import ST_ACTION_DIM, CAMERA_HEIGHT, CAMERA_WIDTH


@EnvConfig.register_subclass("trossen_ai")
@dataclass
class TrossenAiEnvConfig(EnvConfig):
    task: str = "StationaryAiTransferCube-v0"
    fps: int = 50
    episode_length: int = 1000
    obs_type: str = "pixels_agent_pos"
    observation_height: int = CAMERA_HEIGHT
    observation_width: int = CAMERA_WIDTH
    render_mode: str = "rgb_array"
    features: dict[str, PolicyFeature] = field(
        default_factory=lambda: {
            ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(ST_ACTION_DIM,)),
        }
    )
    features_map: dict[str, str] = field(
        default_factory=lambda: {
            ACTION: ACTION,
            "agent_pos": OBS_STATE,
            "pixels/cam_high": f"{OBS_IMAGES}.cam_high",
            "pixels/cam_low": f"{OBS_IMAGES}.cam_low",
            "pixels/cam_left_wrist": f"{OBS_IMAGES}.cam_left_wrist",
            "pixels/cam_right_wrist": f"{OBS_IMAGES}.cam_right_wrist",
        }
    )

    def __post_init__(self):
        h, w = self.observation_height, self.observation_width
        self.features["agent_pos"] = PolicyFeature(
            type=FeatureType.STATE, shape=(ST_ACTION_DIM,)
        )
        for cam in ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist"):
            self.features[f"pixels/{cam}"] = PolicyFeature(
                type=FeatureType.VISUAL, shape=(h, w, 3)
            )

    @property
    def gym_kwargs(self) -> dict:
        return {
            "obs_type": self.obs_type,
            "render_mode": self.render_mode,
        }
