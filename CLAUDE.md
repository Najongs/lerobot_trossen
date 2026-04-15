# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build System

This is a **uv workspace** with Python 3.11. The workspace has two member packages under `packages/`:
- `trossen-ai-sim` — core simulation, teleop, and data recording
- `gym-trossen-ai` — Gymnasium environments for policy evaluation

```bash
# Install all dependencies
uv sync

# Install with dev/test extras
uv sync --extra dev --extra test
```

## Common Commands

```bash
# Teleoperation (MuJoCo)
uv run scripts/teleop_mujoco.py                                        # Stationary AI (default)
uv run scripts/teleop_mujoco.py tasks=mobile_transfer_cube             # Mobile AI

# Teleoperation + data collection (MuJoCo)
uv run scripts/teleop_mujoco.py record.enabled=true
uv run scripts/teleop_mujoco.py tasks=mobile_transfer_cube record.enabled=true

# Teleoperation (Isaac Sim)
uv run scripts/teleop_isaac.py                                         # Stationary AI (default)
uv run scripts/teleop_isaac.py tasks=mobile_transfer_cube              # Mobile AI

# Dataset sync with HuggingFace Hub
# Note: root must be the dataset directory itself (data/<hf-user>/<dataset>)
uv run scripts/push_dataset.py --repo-id <hf-user>/<dataset> --root data/<hf-user>/<dataset>
uv run scripts/pull_dataset.py --repo-id <hf-user>/<dataset> --root data/<hf-user>/<dataset>

# Policy training (via LeRobot)
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=act \
  --dataset.repo_id=<hf-user>/<dataset> \
  --output_dir=outputs/train

# Policy evaluation
uv run python -m lerobot.scripts.lerobot_eval \
  --policy.path=outputs/train/.../checkpoints/last/pretrained_model \
  --env.type=gym_manipulator \
  --env.name=gym_trossen_ai/StationaryAI-v0
```

## Running Tests

```bash
# Run all tests from the repo root
uv run pytest tests/

# Run a single test file
uv run pytest tests/test_gym_mobile.py

# Run a single test
uv run pytest tests/test_gym_mobile.py::test_name -v
```

## Architecture Overview

### Data Flow (3-Stage Pipeline)

```
Teleop (human control) → LeRobot Dataset (parquet + MP4) → HuggingFace Hub
                                                               ↓
Policy evaluation ← lerobot_eval ← Training (ACT/PI0/Diffusion) ← lerobot_train
```

### Platform Conventions

Two robot platforms with distinct action/observation dimensions:

| Platform      | Action Dim                          | MuJoCo Ctrl Dim | Cameras                          |
| ------------- | ----------------------------------- | --------------- | -------------------------------- |
| Mobile AI     | 16D (2 base + 6+1 left + 6+1 right) | 19D             | 3 (top, left wrist, right wrist) |
| Stationary AI | 14D (6+1 left + 6+1 right)          | 17D             | 4                                |

**Naming convention in `constants.py`:** Mobile AI uses bare names (`MB_ACTION_DIM`, `IDX_*`, `MJ_IDX_*`); Stationary AI uses `ST_` prefix (`ST_ACTION_DIM`, `ST_IDX_*`, `ST_MJ_IDX_*`).

### Package: `trossen_ai_sim`

Source root: `packages/trossen_ai_sim/src/trossen_ai_sim/`

- **`core/constants.py`** — Central hub: action/state dimensions, joint index slices, camera params, file paths. **Always check here first** when working with action vectors or joint indices.
- **`core/sampling.py`** — Task-agnostic sampling functions (`sample_pose`). Reads euler angles from Hydra task config, outputs `[x, y, z, qx, qy, qz, qw]` (Pinocchio convention).
- **`core/orientation.py`** — Quaternion/rotation utilities. All quaternions use `[x, y, z, w]` (Pinocchio/ROS convention).
- **`core/ik.py`** — Inverse kinematics via Pinocchio (uses URDF at `assets/urdf/wxai_base.urdf`)
- **`core/base_kinematics.py`** — Body-to-world transforms for the mobile base
- **`sim/mujoco_mobile.py`** — `MuJoCoMobileAI`: converts 16D actions → 19D MuJoCo ctrl, renders cameras
- **`sim/mujoco_stationary.py`** — `MuJoCoStationaryAI`: fixed-base variant. Exposes `set_object_pose(name, pose)`.
- **`sim/isaac_*.py`** — Isaac Sim variants (requires `isaacsim==5.1.0` from NVIDIA PyPI). Exposes `set_object_pose(name, pose)`.
- **`teleop/teleop_mobile.py`** — `MobileTeleopController`: PS3 gamepad + keyboard → action vectors
- **`data/recorder.py`** — Wraps `LeRobotDataset` for trajectory recording; `make_features()` builds the feature schema

### Package: `gym_trossen_ai`

Source root: `packages/gym_trossen_ai/src/gym_trossen_ai/`

- **`env.py`** — `MobileAiEnv` and `StationaryAiEnv` (Gymnasium-compliant). Observation types: `pixels`, `state`, `pixels_agent_pos`, `pixels_agent_pos_base_vel`. Wraps `dm_control` physics underneath.
- **`tasks/sim_mobile.py`** — Transfer cube task for Mobile AI; defines `BOX_POSE` and reward
- **`tasks/sim_stationary.py`** — Transfer cube task for Stationary AI

Registered Gymnasium environments:
- `gym_trossen_ai/MobileAiTransferCube-v0`
- `gym_trossen_ai/StationaryAiTransferCube-v0`

### Assets

- `assets/tasks/` — Task MJCF/USD files (robot + scene + objects). Object names here must match YAML task config keys.
- `assets/robots/` — Robot MJCF/USD models (mobile_ai, stationary_ai, wxai)
- `assets/scenes/` — Background scene files (lighting, floor)
- `assets/urdf/` — URDF for Pinocchio IK (not used by MuJoCo directly)

### LeRobot Integration

LeRobot (`==0.4.1`) is installed in the main workspace alongside Isaac Sim. `0.4.1` is the last version that is compatible with `numpy==1.26.0` constraint in Isaac Sim 5.1.0. Dataset storage format is LeRobot v2 (Parquet for states/actions, MP4 for images). Datasets live in `data/` (git-ignored) and are synced to HuggingFace Hub.

### Isaac Sim Notes

Isaac Sim (`isaacsim==5.1.0`) is installed from the NVIDIA PyPI index (`https://pypi.nvidia.com`). Linux-only. Key dependency constraints imposed by Isaac Sim:
- `numpy==1.26.0` — pinned via `tool.uv.override-dependencies`
- `opencv-python-headless` → overridden to `opencv-python` to preserve GUI support

### Control Timing

`GYM_DT = 0.02s` (50 Hz control loop). This differs from MuJoCo's internal physics timestep (`model.opt.timestep`).
