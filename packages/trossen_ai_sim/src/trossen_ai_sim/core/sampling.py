import numpy as np

from trossen_ai_sim.core.orientation import euler_to_quat


def sample_pose(cfg) -> np.ndarray:
    """Sample object pose from config. Returns 3-D position + quaternion"""
    def _sample(field, default=0.0):
        val = getattr(cfg, field, default)
        if hasattr(val, '__len__'):
            return float(np.random.uniform(*val))
        return float(val)

    x, y, z = _sample("x"), _sample("y"), _sample("z")
    rpy = [_sample("roll"), _sample("pitch"), _sample("yaw")]

    # euler (intrinsic ZYX) → quaternion [x, y, z, w]
    qx, qy, qz, qw = euler_to_quat(rpy)
    return np.array([x, y, z, qx, qy, qz, qw], dtype=np.float32)

# TODO: add more sampling functions e.g. color, size, light, ...
