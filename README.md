# Trossen AI Simulation Pipeline

Simulation pipeline for Trossen AI platforms — data collection, policy training, and evaluation, written purely in Python.

## Pipeline Overview

```
[1] Data Collection          [2] Training              [3] Evaluation
(Local, MuJoCo teleop)      (Local GPU / Colab)       (Local, Gymnasium)

teleop scripts               LeRobot CLI               gym-trossen-ai
    |                            |                          |
    v                            v                          v
LeRobot Dataset  --push-->  PI0/ACT training  --pull-->  Policy evaluation
(data/)          to Hub     (HF Hub)          from Hub   (sim environment)
```

## Repo Structure

```
|- assets
  |- materials                # texture files
  |- meshes                   # mesh files
  |- mjcf                     # XML files for MuJoCo
  |- urdf                     # URDF files for Pinocchio, ...
  |- usd                      # USD files for Isaac Sim
|- data                       # LeRobot datasets (.gitignore, push to HuggingFace Hub)
  |- mobile_ai_teleop
  |- stationary_ai_teleop
|- docs
|- packages
  |- gym_trossen_ai           # Gymnasium environment for policy evaluation
    |- src/gym_trossen_ai
      |- tasks
        |- sim_mobile.py
        |- sim_stationary.py
      |- __init__.py
      |- env.py
      |- utils.py
    |- pyproject.toml
  |- trossen_ai_sim           # Core simulation, teleop, and data recording
    |- src/trossen_ai_sim
      |- core
        |- base_kinematics.py
        |- constants.py
        |- ik.py
        |- orientation.py
      |- data
        |- recorder.py
      |- sim
        |- mujoco_mobile.py
        |- mujoco_stationary.py
      |- teleop
        |- teleop_mobile.py
        |- teleop_stationary.py
    |- pyproject.toml
|- scripts
  |- push_dataset.py
  |- teleop_mujoco_mobile.py
  |- teleop_mujoco_stationary.py
|- tests
|- .gitignore
|- pyproject.toml
|- README.md
|- uv.lock
```

## Prerequisites

- Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Enroll your SSH key for GitHub account

## Build and Run

```bash
$ cd ~/<your-project-workspace>
$ git clone git@github.com:jwhong1209/trossen-ai-simulation.git

$ cd trossen-ai-simulation
$ uv sync
```

> [!NOTE]
> You don't need to explicitly activate `venv` when you use `uv`, but if you want:
> ```bash
> source .venv/bin/activate
> ```

## 1. Teleoperation & Data Collection

> [!NOTE]
> Currently, PS3 controller is used for teleoperation. Turn on the ANALOG button.

### Teleop Only

```bash
# Mobile AI
uv run scripts/teleop_mujoco_mobile.py

# Stationary AI
uv run scripts/teleop_mujoco_stationary.py
```

### Teleop + Recording (LeRobot Dataset)

```bash
# Mobile AI
uv run scripts/teleop_mujoco_mobile.py --record

# Stationary AI
uv run scripts/teleop_mujoco_stationary.py --record
```

Datasets are saved to `data/` in [LeRobot](https://github.com/huggingface/lerobot) format (parquet + mp4).

### Push Dataset to HuggingFace Hub

```bash
uv run scripts/push_dataset.py \
  --repo-id <hf-username>/<dataset-name> \
  --root data/<dataset-dir>
```

### Visualize Dataset (Local)

```bash
# Requires: pip install rerun-sdk
uv run python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id <dataset-name> \
  --root data/<dataset-dir> \
  --episode-index 0 \
  --display-compressed-images 0
```

## 2. Training

Policy training uses the [LeRobot](https://github.com/huggingface/lerobot) framework. PI0, ACT, Diffusion Policy, and other models are supported out of the box.

```bash
# ACT (lightweight, ~10M params, 12GB VRAM sufficient)
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=act \
  --dataset.repo_id=stationary_ai_teleop \
  --dataset.root=data/stationary_ai_teleop

# PI0 (~3B params, 40GB VRAM recommended — use Colab A100)
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=pi0 \
  --dataset.repo_id=stationary_ai_teleop \
  --dataset.root=data/stationary_ai_teleop
```

> [!TIP]
> For PI0 training, upload dataset to HuggingFace Hub first and use Google Colab (A100 GPU).
> ACT is recommended for initial pipeline validation on local hardware.

## 3. Evaluation

Policy evaluation uses the `gym-trossen-ai` Gymnasium environment.

```bash
uv run python -m lerobot.scripts.lerobot_eval \
  --policy.path=outputs/train/.../checkpoints/last/pretrained_model \
  --env.type=gym_manipulator \
  --env.name=gym_trossen_ai/StationaryAI-v0
```

## Supported Platforms

| Platform | Action Dim | Cameras | Description |
|---|---|---|---|
| Mobile AI | 16D (base + arms + grippers) | 3 (top, left wrist, right wrist) | Mobile base with bimanual arms |
| Stationary AI | 14D (arms + grippers) | 4 (top, bottom, left wrist, right wrist) | Fixed-base bimanual arms |

## Documentation

See [docs/](docs/) for detailed guides:
- [LeRobot & HuggingFace Hub Guide](docs/lerobot_huggingface_guide.md)
- [Training & Evaluation Workflow](docs/training_evaluation_workflow.md)
- [Policy Pipeline Workflow](docs/policy_pipeline_workflow.md)
