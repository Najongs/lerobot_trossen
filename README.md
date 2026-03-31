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

## Repo Tree

```
├── .github
├── assets
│   ├── materials                         # texture files
│   ├── meshes                            # STL mesh files
│   ├── robots
│   │   ├── mobile_ai                     # Mobile AI MJCF + USD
│   │   ├── stationary_ai                 # Stationary AI MJCF + USD
│   │   └── wxai                          # wxAI arm URDF + USD
│   ├── scenes                            # background scene files (MJCF + USD)
│   └── tasks                             # task files (robot + objects + cameras)
│       ├── mobile_transfer_cube.xml
│       ├── stationary_transfer_cube.usd
│       └── stationary_transfer_cube.xml
├── configs
│   ├── tasks
│   │   ├── mobile_transfer_cube.yaml
│   │   └── stationary_transfer_cube.yaml
│   └── config.yaml                       # default task & dataset settings
├── data                                  # LeRobot datasets (.gitignore, push to HuggingFace Hub)
├── docs                                  # guides and troubleshooting notes
├── packages
│   ├── gym_trossen_ai                    # Gymnasium environment for policy evaluation
│   │   └── src
│   │       └── gym_trossen_ai
│   │           ├── tasks
│   │           │   ├── sim_mobile.py
│   │           │   └── sim_stationary.py
│   │           └── env.py
│   └── trossen_ai_sim                    # core simulation, teleop, and data recording
│       └── src
│           └── trossen_ai_sim
│               ├── core
│               │   ├── base_kinematics.py
│               │   ├── constants.py      # action/state dims, joint indices, camera params
│               │   └── ik.py
│               ├── data
│               │   └── recorder.py       # LeRobot dataset recorder
│               ├── sim
│               │   ├── isaac_mobile.py
│               │   ├── isaac_stationary.py
│               │   ├── mujoco_mobile.py
│               │   └── mujoco_stationary.py
│               └── teleop
│                   ├── teleop_mobile.py
│                   └── teleop_stationary.py
├── scripts
│   ├── pull_dataset.py
│   ├── push_dataset.py
│   ├── teleop_isaac.py                   # Isaac Sim teleop (Mobile + Stationary)
│   └── teleop_mujoco.py                  # MuJoCo teleop (Mobile + Stationary)
├── tests
├── .gitattributes
├── .gitignore
├── CLAUDE.md
├── README.md
├── pyproject.toml
└── uv.lock
```

## Prerequisites
>[!note]
> Due to `glibc` version dependency of Isaac Sim, `uv sync` works on Ubuntu 22.04

- Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Install FFmpeg (required by `torchcodec` for video decoding during training)
  ```bash
  sudo apt update && sudo apt install -y ffmpeg
  ```
- Install [HuggingFace Hub](https://huggingface.co/docs/huggingface_hub/ko/quick-start) and login with your personal token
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
# Stationary AI (default)
# Stationary AI (default)
uv run scripts/teleop_mujoco.py

# Mobile AI
uv run scripts/teleop_mujoco.py tasks=mobile_transfer_cube
# Mobile AI
uv run scripts/teleop_mujoco.py tasks=mobile_transfer_cube
```

### Teleop + Recording (LeRobot Dataset)

```bash
# Stationary AI
uv run scripts/teleop_mujoco.py record.enabled=true

# Mobile AI
uv run scripts/teleop_mujoco.py tasks=mobile_transfer_cube record.enabled=true
uv run scripts/teleop_mujoco.py record.enabled=true

# Mobile AI
uv run scripts/teleop_mujoco.py tasks=mobile_transfer_cube record.enabled=true
```

Datasets are saved to `data/` in [LeRobot](https://github.com/huggingface/lerobot) format (parquet + mp4).

### Push Dataset to HuggingFace Hub
#### Login
First login to HuggingFace Hub
```bash
uv run huggingface-cli login
```

You may ignore the following warning:
```bash
Cannot authenticate through git-credential as no helper is defined on your machine.
You might have to re-authenticate when pushing to the Hugging Face Hub.
Run the following command in your terminal in case you want to set the 'store' credential helper as default.

git config --global credential.helper store

Read https://git-scm.com/book/en/v2/Git-Tools-Credential-Storage for more details.
```

#### Push
```bash
uv run scripts/push_dataset.py \
  --repo-id <hf-username>/<dataset-name> \
  --root data/<hf-username>/<dataset-name>
```

For example,
```bash
uv run scripts/push_dataset.py \
  --repo-id jwhong1209/stationary_transfer_cube \
  --root data/jwhong1209/stationary_transfer_cube
```

> [!WARNING]
> **Pushing after re-collecting data**
>
> `push_to_hub()` uploads local files but does **not** delete remote files that no longer exist locally.
>
> - **Appending episodes** (resume recording → push): safe. Episode indices continue from where they left off, and the full updated dataset is uploaded correctly.
> - **Replacing the dataset** (delete local → re-collect → push): unsafe. The new episodes start from index 0, but old episode files remain on the Hub — resulting in a corrupted mixed dataset.
>
> To fully replace a dataset on the Hub, delete the remote repo first:
> ```bash
> uv run huggingface-cli repo delete <hf-username>/<dataset-name> --type dataset
> ```
> Or use a new `--repo-id` (e.g. append `_v2`).

### Pull Dataset from HuggingFace Hub (Optional)

```bash
uv run scripts/pull_dataset.py \
  --repo-id <hf-username>/<dataset-name> \
  --root data/<hf-username>/<dataset-name>
```

For example,
```bash
uv run scripts/pull_dataset.py \
  --repo-id jwhong1209/stationary_transfer_cube \
  --root data/jwhong1209/stationary_transfer_cube
```

> [!NOTE]
> Training (`lerobot_train`) downloads Hub datasets automatically via `--dataset.repo_id`.
> This script is only needed when you want to download a dataset to a specific local path.

### Visualize Dataset (Local)

```bash
uv run python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id <hf-username>/<dataset-name> \
  --root data/<hf-username>/<dataset-name> \
  --episode-index 0
```

For example,
```bash
uv run python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id jwhong1209/stationary_transfer_cube \
  --root data/jwhong1209/stationary_transfer_cube \
  --episode-index 0
```

Or, once you upload dataset to huggingface hub repo, you may visualize the remote dataset
```bash
uv run python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id jwhong1209/stationary_transfer_cube \
  --episode-index 0
```

### LeRobotDataset Tools 
```bash
# 로컬 데이터셋에서 episode 삭제 (원본 수정)
uv run lerobot-edit-dataset \
  --repo_id jwhong1209/stationary_transfer_cube \
  --root data/jwhong1209/stationary_transfer_cube \
  --operation.type delete_episodes \
  --operation.episode_indices "[0]"

# 새 데이터셋으로 저장 (원본 보존)
uv run lerobot-edit-dataset \
  --repo_id jwhong1209/stationary_transfer_cube \
  --root data/jwhong1209/stationary_transfer_cube \
  --new_repo_id jwhong1209/stationary_transfer_cube_v2 \
  --operation.type delete_episodes \
  --operation.episode_indices "[0, 2, 5]"
```

### LeRobotDataset Tools 
```bash
# 로컬 데이터셋에서 episode 삭제 (원본 수정)
uv run lerobot-edit-dataset \
  --repo_id jwhong1209/stationary_ai_teleop \
  --root data \
  --operation.type delete_episodes \
  --operation.episode_indices "[0, 2, 5]"

# 새 데이터셋으로 저장 (원본 보존)
uv run lerobot-edit-dataset \
  --repo_id jwhong1209/stationary_ai_teleop \
  --root data \
  --new_repo_id jwhong1209/stationary_ai_teleop_v2 \
  --operation.type delete_episodes \
  --operation.episode_indices "[0, 2, 5]"
```

## 2. Training

Policy training uses the [LeRobot](https://github.com/huggingface/lerobot) framework. PI0, ACT, Diffusion Policy, and other models are supported out of the box.

```bash
# ACT (lightweight, ~10M params)
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=act \
  --policy.repo_id=<hf-username>/<dataset-name> \
  --dataset.repo_id=<hf-username>/<dataset-name> \
  --output_dir=outputs/<dataset-name>
```

For example,
```bash
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=act \
  --policy.repo_id=jwhong1209/stationary_transfer_cube_act \
  --dataset.repo_id=jwhong1209/stationary_transfer_cube \
  --output_dir=outputs/stationary_transfer_cube_act \
  --steps=6000
```

>[!tip]
> You don't necessarily pull datasets from HuggingFace Hub in your local directory.
>[!tip]
> You don't necessarily pull datasets from HuggingFace Hub in your local directory.

When training starts, you may confirm the following lines in your terminal
```bash
$ uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=act \
  --policy.repo_id=jwhong1209/stationary_transfer_cube_act \
  --dataset.repo_id=jwhong1209/stationary_transfer_cube \
  --output_dir=outputs/act_stationary_act \
  --steps=6000
WARNING:lerobot.configs.policies:Device 'None' is not available. Switching to 'cuda'.
INFO 2026-02-26 20:57:47 ot_train.py:195 {'batch_size': 8,
 'checkpoint_path': None,
 'dataset': {'episodes': None,
             'image_transforms': {'enable': False,
                                  'max_num_transforms': 3,
                                  'random_order': False,
                                  'tfs': {'affine': {'kwargs': {'degrees': [-5.0,
                                                                            5.0],
                                                                'translate': [0.05,
                                                                              0.05]},
                                                     'type': 'RandomAffine',
                                                     'weight': 1.0},
                                          'brightness': {'kwargs': {'brightness': [0.8,
                                                                                   1.2]},
                                                         'type': 'ColorJitter',
                                                         'weight': 1.0},
                                          'contrast': {'kwargs': {'contrast': [0.8,
                                                                               1.2]},
                                                       'type': 'ColorJitter',
                                                       'weight': 1.0},
                                          'hue': {'kwargs': {'hue': [-0.05,
                                                                     0.05]},
                                                  'type': 'ColorJitter',
                                                  'weight': 1.0},
                                          'saturation': {'kwargs': {'saturation': [0.5,
                                                                                   1.5]},
                                                         'type': 'ColorJitter',
                                                         'weight': 1.0},
                                          'sharpness': {'kwargs': {'sharpness': [0.5,
                                                                                 1.5]},
                                                        'type': 'SharpnessJitter',
                                                        'weight': 1.0}}},
             'repo_id': 'jwhong1209/stationary_transfer_cube',
             'revision': None,
             'root': None,
             'streaming': False,
             'use_imagenet_stats': True,
             'video_backend': 'torchcodec'},
 'env': None,
 'eval': {'batch_size': 50, 'n_episodes': 50, 'use_async_envs': False},
 'eval_freq': 20000,
 'job_name': 'act',
 'log_freq': 200,
 'num_workers': 4,
 'optimizer': {'betas': [0.9, 0.999],
               'eps': 1e-08,
               'grad_clip_norm': 10.0,
               'lr': 1e-05,
               'type': 'adamw',
               'weight_decay': 0.0001},
 'output_dir': 'outputs/act_stationary',
 'peft': None,
 'policy': {'chunk_size': 100,
            'device': 'cuda',
            'dim_feedforward': 3200,
            'dim_model': 512,
            'dropout': 0.1,
            'feedforward_activation': 'relu',
            'input_features': {},
            'kl_weight': 10.0,
            'latent_dim': 32,
            'license': None,
            'n_action_steps': 100,
            'n_decoder_layers': 1,
            'n_encoder_layers': 4,
            'n_heads': 8,
            'n_obs_steps': 1,
            'n_vae_encoder_layers': 4,
            'normalization_mapping': {'ACTION': <NormalizationMode.MEAN_STD: 'MEAN_STD'>,
                                      'STATE': <NormalizationMode.MEAN_STD: 'MEAN_STD'>,
                                      'VISUAL': <NormalizationMode.MEAN_STD: 'MEAN_STD'>},
            'optimizer_lr': 1e-05,
            'optimizer_lr_backbone': 1e-05,
            'optimizer_weight_decay': 0.0001,
            'output_features': {},
            'pre_norm': False,
            'pretrained_backbone_weights': 'ResNet18_Weights.IMAGENET1K_V1',
            'pretrained_path': None,
            'private': None,
            'push_to_hub': True,
            'replace_final_stride_with_dilation': False,
            'repo_id': 'jwhong1209/stationary_transfer_cube_act',
            'tags': None,
            'temporal_ensemble_coeff': None,
            'type': 'act',
            'use_amp': False,
            'use_peft': False,
            'use_vae': True,
            'vision_backbone': 'resnet18'},
 'rabc_epsilon': 1e-06,
 'rabc_head_mode': 'sparse',
 'rabc_kappa': 0.01,
 'rabc_progress_path': None,
 'rename_map': {},
 'resume': False,
 'save_checkpoint': True,
 'save_freq': 20000,
 'scheduler': None,
 'seed': 1000,
 'steps': 6000,
 'tolerance_s': 0.0001,
 'use_policy_training_preset': True,
 'use_rabc': False,
 'wandb': {'disable_artifact': False,
           'enable': False,
           'entity': None,
           'mode': None,
           'notes': None,
           'project': 'lerobot',
           'run_id': None}}
INFO 2026-02-26 20:57:47 ot_train.py:203 Logs will be saved locally.
INFO 2026-02-26 20:57:47 ot_train.py:215 Creating dataset
INFO 2026-02-26 20:57:47 ot_train.py:233 Creating policy
INFO 2026-02-26 20:57:48 ot_train.py:288 Creating optimizer and scheduler
INFO 2026-02-26 20:57:48 ot_train.py:323 Output dir: outputs/act_stationary
INFO 2026-02-26 20:57:48 ot_train.py:330 cfg.steps=6000 (6K)
INFO 2026-02-26 20:57:48 ot_train.py:331 dataset.num_frames=7248 (7K)
INFO 2026-02-26 20:57:48 ot_train.py:332 dataset.num_episodes=10
INFO 2026-02-26 20:57:48 ot_train.py:335 Effective batch size: 8 x 1 = 8
INFO 2026-02-26 20:57:48 ot_train.py:336 num_learnable_params=51613582 (52M)
INFO 2026-02-26 20:57:48 ot_train.py:337 num_total_params=51613582 (52M)
INFO 2026-02-26 20:57:48 ot_train.py:393 Start offline training on a fixed dataset, with effective batch size: 8
INFO 2026-02-26 20:59:47 ot_train.py:423 step:200 smpl:2K ep:2 epch:0.22 loss:7.400 grdn:160.037 lr:1.0e-05 updt_s:0.585 data_s:0.012
INFO 2026-02-26 21:01:45 ot_train.py:423 step:400 smpl:3K ep:4 epch:0.44 loss:3.077 grdn:88.455 lr:1.0e-05 updt_s:0.581 data_s:0.009
INFO 2026-02-26 21:03:42 ot_train.py:423 step:600 smpl:5K ep:7 epch:0.66 loss:2.538 grdn:76.842 lr:1.0e-05 updt_s:0.577 data_s:0.009
INFO 2026-02-26 21:05:41 ot_train.py:423 step:800 smpl:6K ep:9 epch:0.88 loss:2.227 grdn:69.182 lr:1.0e-05 updt_s:0.587 data_s:0.009
INFO 2026-02-26 21:07:43 ot_train.py:423 step:1K smpl:8K ep:11 epch:1.10 loss:2.016 grdn:64.689 lr:1.0e-05 updt_s:0.594 data_s:0.011
INFO 2026-02-26 21:09:42 ot_train.py:423 step:1K smpl:10K ep:13 epch:1.32 loss:1.815 grdn:59.718 lr:1.0e-05 updt_s:0.586 data_s:0.009
INFO 2026-02-26 21:11:40 ot_train.py:423 step:1K smpl:11K ep:15 epch:1.55 loss:1.682 grdn:58.235 lr:1.0e-05 updt_s:0.584 data_s:0.009
INFO 2026-02-26 21:13:39 ot_train.py:423 step:2K smpl:13K ep:18 epch:1.77 loss:1.533 grdn:54.973 lr:1.0e-05 updt_s:0.586 data_s:0.009

# ...

INFO 2026-02-26 21:57:22 ot_train.py:423 step:6K smpl:48K ep:66 epch:6.62 loss:0.270 grdn:20.240 lr:1.0e-05 updt_s:0.586 data_s:0.009
INFO 2026-02-26 21:57:22 ot_train.py:443 Checkpoint policy after step 6000
INFO 2026-02-26 21:57:23 ot_train.py:514 End of training
Processing Files (1 / 1)      : 100%|███████████████████████████████████████|  207MB /  207MB, 9.64MB/s  
New Data Upload               : 100%|███████████████████████████████████████|  207MB /  207MB, 9.64MB/s  
  ...-ai-act/model.safetensors: 100%|███████████████████████████████████████|  207MB /  207MB            
INFO 2026-02-26 21:57:46 etrained.py:246 Model pushed to https://huggingface.co/jwhong1209/stationary_transfer_cube_act
Processing Files (1 / 1)      : 100%|███████████████████████████████████████| 10.5kB / 10.5kB, 17.4kB/s  
New Data Upload               : 100%|███████████████████████████████████████| 10.5kB / 10.5kB, 17.4kB/s  
  ...zer_processor.safetensors: 100%|███████████████████████████████████████| 10.5kB / 10.5kB            
Processing Files (1 / 1)      : 100%|███████████████████████████████████████| 10.5kB / 10.5kB,  0.00B/s  
New Data Upload               : |                                           |  0.00B /  0.00B,  0.00B/s  
  ...zer_processor.safetensors: 100%|███████████████████████████████████████| 10.5kB / 10.5kB 
```



- (Optional) You may check GPU resource status online

```bash
$ watch -n 1 nvidia-smi
Every 1.0s: nvidia-smi                                                                                                                                                 kirojwhong-MS-7D99: Thu Feb 26 20:59:45 2026

Thu Feb 26 20:59:45 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 570.211.01             Driver Version: 570.211.01     CUDA Version: 12.8     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 3060        Off |   00000000:01:00.0  On |                  N/A |
| 53%   69C    P0            156W /  170W |    9941MiB /  12288MiB |     99%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            2199      G   /usr/lib/xorg/Xorg                      210MiB |
|    0   N/A  N/A            2368      G   /usr/bin/gnome-shell                     42MiB |
|    0   N/A  N/A            4284      G   ...rack-uuid=3190708988185955192         29MiB |
|    0   N/A  N/A            5137      G   /snap/obsidian/56/obsidian               67MiB |
|    0   N/A  N/A            7668      G   ...aFmgk/usr/share/cursor/cursor         83MiB |
|    0   N/A  N/A           11967      C   ...-simulation/.venv/bin/python3       9464MiB |
+-----------------------------------------------------------------------------------------+
```


```bash
# PI0 (~3B params, 40GB+ VRAM recommended — use Colab A100)
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=pi0 \
  --policy.repo_id=<hf-username>/pi0-stationary-ai \
  --dataset.repo_id=<hf-username>/<dataset-name> \
  --output_dir=outputs/pi0_stationary
```

> [!IMPORTANT]
> - `--policy.repo_id` is required (used as the Hub model name after training).
> - `--dataset.repo_id` should match the Hub dataset name (e.g., `jwhong1209/stationary_transfer_cube`).
> - To use a local dataset instead of Hub, add `--dataset.root=data/<dataset-dir>`.

> [!TIP]
> **VRAM requirements**: ACT with 4 cameras at 480x640 needs ~12GB VRAM at default settings.
> If you encounter CUDA OOM on smaller GPUs (e.g., 6GB), try reducing batch size:
> ```bash
> --batch_size=4    # default is 8
> ```
> For PI0 training, upload dataset to HuggingFace Hub first and use Google Colab (A100 GPU).
> ACT is recommended for initial pipeline validation on local hardware.
>
> **Training time estimate**: Default `steps=100000` takes ~16 hours on RTX 3060. For quick iterations, use `--steps=6000` (~1 hour, ~7 epochs on 10 episodes).
>
> **GPU monitoring**: Use `watch -n 1 nvidia-smi` to monitor GPU usage, memory, and temperature in real time.


## 3. Evaluation

Policy evaluation uses the `gym-trossen-ai` Gymnasium environment.

If you have checkpoints at your local repo,

```bash
$ uv run python -m lerobot.scripts.lerobot_eval \
  --policy.path=outputs/stationary_transfer_cube_act/checkpoints/last/pretrained_model \
  --env.type=trossen_ai \
  --env.task=StationaryAiTransferCube-v0 \
  --env.discover_packages_path=gym_trossen_ai.lerobot_plugin \
  --eval.n_episodes=1 \
  --eval.batch_size=1
```

Or, you may eval the trained model pushed at HuggingFace Hub

```bash
uv run python -m lerobot.scripts.lerobot_eval \
  --policy.path=jwhong1209/stationary_transfer_cube_act \
  --env.type=trossen_ai \
  --env.task=StationaryAiTransferCube-v0 \
  --env.discover_packages_path=gym_trossen_ai.lerobot_plugin \
  --eval.n_episodes=1 \
  --eval.batch_size=1
```

## Supported Platforms

| Platform      | Action Dim                   | Cameras                                  | Description                    |
| ------------- | ---------------------------- | ---------------------------------------- | ------------------------------ |
| Mobile AI     | 16D (base + arms + grippers) | 3 (top, left wrist, right wrist)         | Mobile base with bimanual arms |
| Stationary AI | 14D (arms + grippers)        | 4 (top, bottom, left wrist, right wrist) | Fixed-base bimanual arms       |

## Documentation

See [docs/](docs/) for detailed guides:
- [LeRobot & HuggingFace Hub Guide](docs/lerobot_huggingface_guide.md)
- [Training & Evaluation Workflow](docs/training_evaluation_workflow.md)
- [Policy Pipeline Workflow](docs/policy_pipeline_workflow.md)



# Troubleshooting 

## Isaac Sim Startup Warnings

**`pkg_resources is deprecated`** — ignorable
```bash
2026-04-15T11:03:21Z [23,447ms] [Error] [omni.kit.app._impl] [py stderr]: /home/kiro-jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.11/site-packages/pygame/pkgdata.py:25: UserWarning: pkg_resources is deprecated as an API. See https://setuptools.pypa.io/en/latest/pkg_resources.html. The pkg_resources package is slated for removal as early as 2025-11-30. Refrain from using this package or pin to Setuptools<81.
  from pkg_resources import resource_stream, resource_exists
```

pygame uses a deprecated setuptools API internally. No functional impact.


**`PhysX foundLostAggregatePairsCapacity`** — fixed in task USD (24f1b12)
```bash
2026-04-15T11:03:22Z [24,466ms] [Error] [omni.physx.plugin] PhysX error: The application needs to increase PxGpuDynamicsMemoryConfig::foundLostAggregatePairsCapacity to 3419, otherwise, the simulation will miss interactions, FILE /builds/omniverse/physics/physx/source/gpubroadphase/src/PxgAABBManager.cpp, LINE 1273
```

This is a GPU memory pool configuration issue, not a GPU performance issue. PhysX allocates a fixed-size buffer for collision pair tracking at startup; if the default is too small, physics interactions are silently dropped.

The fix is applied directly in the task USD (`assets/tasks/stationary_transfer_cube.usd`) via `PhysxSceneAPI`:

```usda
def PhysicsScene "PhysicsScene" (
    prepend apiSchemas = ["PhysxSceneAPI"]
) {
    uint physxScene:gpuFoundLostAggregatePairsCapacity = 8192
}
```

If this warning reappears after adding a new task USD, add the same `PhysxSceneAPI` block to the new file's `PhysicsScene`.

> [!NOTE]
> Isaac Sim occasionally prints internal messages tagged `[Error]` via stderr.
> Only the `pkg_resources` deprecation above is truly ignorable.


## Out-of-Memory

### Eval OOM (`CUDA out of memory` during `select_action`)

The default `eval.batch_size=50` runs 50 environments in parallel. With 4 cameras at 480×640, the ACT encoder attention matrix alone requires:

```
50 (batch) × 8 (heads) × 1201² (tokens) × 4 bytes ≈ 2.15 GiB
```

This exceeds available VRAM on GPUs with less than ~12 GB, even when the model itself fits in memory.

**Fix:** add `--eval.batch_size=1` to the eval command:

```bash
uv run python -m lerobot.scripts.lerobot_eval \
  --policy.path=outputs/stationary_transfer_cube_act/checkpoints/last/pretrained_model \
  --env.type=trossen_ai \
  --env.task=StationaryAiTransferCube-v0 \
  --env.discover_packages_path=gym_trossen_ai.lerobot_plugin \
  --eval.n_episodes=10 \
  --eval.batch_size=1
```

### Training OOM

```bash
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 536, in <module>
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 536, in <module>
    main()
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 532, in main
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 532, in main
    train()
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/configs/parser.py", line 233, in wrapper_inner
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/configs/parser.py", line 233, in wrapper_inner
    response = fn(cfg, *args, **kwargs)
               ^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 403, in train
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 403, in train
    train_tracker, output_dict = update_policy(
                                 ^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 115, in update_policy
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/scripts/lerobot_train.py", line 115, in update_policy
    loss, output_dict = policy.forward(batch)
                        ^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py", line 142, in forward
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py", line 142, in forward
    actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)
                                              ^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1751, in _wrapped_call_impl
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1751, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1762, in _call_impl
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1762, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py", line 491, in forward
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py", line 491, in forward
    encoder_out = self.encoder(encoder_in_tokens, pos_embed=encoder_in_pos_embed)
                  ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  # ...
  File "/home/jwhong/project_ws/trossoen-ai-simulation/.venv/lib/python3.12/site-packages/torch/nn/modules/activation.py", line 1373, in forward
    attn_output, attn_output_weights = F.multi_head_attention_forward(
                                       ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/torch/nn/functional.py", line 6373, in multi_head_attention_forward
  File "/home/jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.12/site-packages/torch/nn/functional.py", line 6373, in multi_head_attention_forward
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

| Platform      | Action Dim                   | Cameras                                  | Description                    |
| ------------- | ---------------------------- | ---------------------------------------- | ------------------------------ |
| Mobile AI     | 16D (base + arms + grippers) | 3 (top, left wrist, right wrist)         | Mobile base with bimanual arms |
| Stationary AI | 14D (arms + grippers)        | 4 (top, bottom, left wrist, right wrist) | Fixed-base bimanual arms       |

## Documentation

See [docs/](docs/) for detailed guides:
- [LeRobot & HuggingFace Hub Guide](docs/lerobot_huggingface_guide.md)
- [Training & Evaluation Workflow](docs/training_evaluation_workflow.md)
- [Policy Pipeline Workflow](docs/policy_pipeline_workflow.md)



# Troubleshooting

## Isaac Sim Startup Warnings

아래 메시지들은 Isaac Sim 실행 시 항상 출력되는 **무시 가능한 경고**다.

**`pkg_resources is deprecated`**
```
[Error] [omni.kit.app._impl] [py stderr]: UserWarning: pkg_resources is deprecated as an API.
  from pkg_resources import resource_stream, resource_exists
```
pygame이 setuptools의 구버전 API를 사용해서 발생. pygame 내부 문제로 동작에 영향 없음.

**`PhysX foundLostAggregatePairsCapacity`**
```
[Error] [omni.physx.plugin] PhysX error: The application needs to increase
PxGpuDynamicsMemoryConfig::foundLostAggregatePairsCapacity to 3413
```
GPU 물리 메모리 버퍼 크기 관련 경고. teleop 동작에 실질적 영향 없음.

> [!NOTE]
> Isaac Sim은 내부 경고를 `[Error]` 태그로 stderr에 출력하는 경우가 있다. 스크립트가 정상 실행 중이라면 무시해도 된다.

## Out-of-Memory

## FFmpeg
```bash
INFO 2026-02-26 20:49:53 ot_train.py:393 Start offline training on a fixed dataset, with effective batch size: 8
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  
  ...

  File "/home/kiro-jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.11/site-packages/torch/_utils.py", line 750, in reraise
    raise exception
RuntimeError: Caught RuntimeError in DataLoader worker process 0.
Original Traceback (most recent call last):
  File "/home/kiro-jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.11/site-packages/torch/utils/data/_utils/worker.py", line 349, in _worker_loop
    data = fetcher.fetch(index)  # type: ignore[possibly-undefined]
           ^^^^^^^^^^^^^^^^^^^^
  ...

  File "/home/kiro-jwhong/project_ws/trossen-ai-simulation/.venv/lib/python3.11/site-packages/torchcodec/_core/ops.py", line 69, in load_torchcodec_shared_libraries
    raise RuntimeError(
RuntimeError: Could not load libtorchcodec. Likely causes:
          1. FFmpeg is not properly installed in your environment. We support
             versions 4, 5, 6 and 7.
          2. The PyTorch version (2.7.1+cu126) is not compatible with
             this version of TorchCodec. Refer to the version compatibility
             table:
             https://github.com/pytorch/torchcodec?tab=readme-ov-file#installing-torchcodec.
          3. Another runtime dependency; see exceptions below.
        The following exceptions were raised as we tried to load libtorchcodec:
        
[start of libtorchcodec loading traceback]
FFmpeg version 7: libavutil.so.59: cannot open shared object file: No such file or directory
FFmpeg version 6: libavutil.so.58: cannot open shared object file: No such file or directory
FFmpeg version 5: libavutil.so.57: cannot open shared object file: No such file or directory
FFmpeg version 4: libavdevice.so.58: cannot open shared object file: No such file or directory
[end of libtorchcodec loading traceback].
```

```bash
sudo apt update && sudo apt install -y ffmpeg
```

## version conflicts
If any of above CLI commands don't work, remove `.venv` and `uv sync` again.

```bash
rm -rf .venv/
uv sync
```