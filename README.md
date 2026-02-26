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
First login to HuggingFace Hub
```bash
uv run huggingface-cli login
```

```bash
uv run scripts/push_dataset.py \
  --repo-id <hf-username>/<dataset-name> \
  --root data/<dataset-dir>
```

For example,
```bash
uv run scripts/push_dataset.py \
  --repo-id jwhong1209/trossen-stationary-ai-teleop \
  --root data/stationary_ai_teleop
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

For example,
```bash
uv run python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id stationary_ai_teleop \
  --root data/stationary_ai_teleop \
  --episode-index 9 \
  --display-compressed-images 0
```

## 2. Training

Policy training uses the [LeRobot](https://github.com/huggingface/lerobot) framework. PI0, ACT, Diffusion Policy, and other models are supported out of the box.

```bash
# ACT (lightweight, ~10M params)
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=act \
  --policy.repo_id=<hf-username>/act-stationary-ai \
  --dataset.repo_id=<hf-username>/<dataset-name> \
  --output_dir=outputs/act_stationary

# PI0 (~3B params, 40GB+ VRAM recommended — use Colab A100)
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=pi0 \
  --policy.repo_id=<hf-username>/pi0-stationary-ai \
  --dataset.repo_id=<hf-username>/<dataset-name> \
  --output_dir=outputs/pi0_stationary
```

> [!IMPORTANT]
> - `--policy.repo_id` is required (used as the Hub model name after training).
> - `--dataset.repo_id` should match the Hub dataset name (e.g., `jwhong1209/trossen-stationary-ai-teleop`).
> - To use a local dataset instead of Hub, add `--dataset.root=data/<dataset-dir>`.

> [!TIP]
> **VRAM requirements**: ACT with 4 cameras at 480x640 needs ~12GB VRAM at default settings.
> If you encounter CUDA OOM on smaller GPUs (e.g., 6GB), try reducing batch size:
> ```bash
> --batch_size=4    # default is 8
> ```
> For PI0 training, upload dataset to HuggingFace Hub first and use Google Colab (A100 GPU).
> ACT is recommended for initial pipeline validation on local hardware.


>[!warning] When GPU out-of-memory happens,
```bash
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 536, in <module>
    main()
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 532, in main
    train()
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/lerobot/configs/parser.py", line 233, in wrapper_inner
    response = fn(cfg, *args, **kwargs)
               ^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 403, in train
    train_tracker, output_dict = update_policy(
                                 ^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 115, in update_policy
    loss, output_dict = policy.forward(batch)
                        ^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py", line 142, in forward
    actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)
                                              ^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1751, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1762, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py", line 491, in forward
    encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1751, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1762, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py", line 527, in forward
    x = layer(x, pos_embed=pos_embed, key_padding_mask=key_padding_mask)
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1751, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1762, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py", line 555, in forward
    x = self.self_attn(q, k, value=x, key_padding_mask=key_padding_mask)
        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1751, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1762, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/modules/activation.py", line 1373, in forward
    attn_output, attn_output_weights = F.multi_head_attention_forward(
                                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/kiro-mobile-ai-sim/.venv/lib/python3.12/site-packages/torch/nn/functional.py", line 6373, in multi_head_attention_forward
    attn_output_weights = torch.bmm(q_scaled, k.transpose(-2, -1))
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 354.00 MiB. GPU 0 has a total capacity of 5.67 GiB of which 158.94 MiB is free. Including non-PyTorch memory, this process has 5.48 GiB memory in use. Of the allocated memory 5.26 GiB is allocated by PyTorch, and 81.53 MiB is reserved by PyTorch but unallocated. If reserved but unallocated memory is large try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to avoid fragmentation.  See documentation for Memory Management  (https://pytorch.org/docs/stable/notes/cuda.html#environment-variables)
```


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
