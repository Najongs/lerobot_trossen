# Repo 통합 구성 방향

Trossen Mobile AI 플랫폼의 시뮬레이션(MuJoCo, Isaac Sim)과 HW 제어를 하나의 프로젝트로 통합하기 위한 repo 구성 방향.

## 1. 현재 Repo 구조 및 역할

### 1.1 5개 Repo 현황

```
┌─ Simulation ──────────────────────────────────────────────────────────┐
│                                                                       │
│  trossen-ai-simulation         MuJoCo teleop + LeRobot 데이터 수집       │
│  ├─ ROS2 C++ (MuJoCo sim, teleop)                                    │
│  ├─ Pure Python (standalone sim, teleop)                              │
│  └─ LeRobot v3.0 recorder                                           │
│                                                                       │
│  gym-mobile-aloha            Gymnasium 환경 (policy 평가용)            │
│  ├─ MuJoCo + dm-control 기반                                         │
│  └─ gym.register("gym_mobile_aloha/...")                             │
│                                                                       │
│  trossen_ai_isaac            Isaac Sim/Lab 환경 + RL                  │
│  ├─ USD assets, demo scripts                                         │
│  ├─ Isaac Lab manager-based env (Reach, Lift)                        │
│  └─ 단일 팔 teleop만 지원 (Mobile AI teleop 미구현)                   │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘

┌─ HW + Framework ──────────────────────────────────────────────────────┐
│                                                                       │
│  lerobot_trossen              LeRobot HW 플러그인                     │
│  ├─ lerobot_robot_trossen     (Robot: trossen_arm + trossen_slate)   │
│  └─ lerobot_teleoperator_trossen (Teleop: leader arm mirroring)      │
│                                                                       │
│  lerobot (upstream)           프레임워크 본체                          │
│  ├─ Robot / Teleoperator / Camera ABC                                │
│  ├─ LeRobotDataset (v3.0)                                           │
│  ├─ Policy (ACT, PI0, Diffusion, ...)                                │
│  └─ CLI (lerobot-record, lerobot-train, lerobot-eval, ...)          │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘
```

### 1.2 Repo 간 관계

```
lerobot (upstream)
  │
  ├── lerobot_trossen (HW 플러그인, BYO plugin system)
  │     ├── trossen_arm (TCP/IP arm driver)
  │     └── trossen_slate (USB base driver)
  │
  ├── trossen-ai-simulation (Sim, ROS2 + Pure Python)
  │     ├── MuJoCo MJCF models
  │     └── Pinocchio IK
  │
  ├── gym-mobile-aloha (Gymnasium env)
  │     └── MuJoCo + dm-control
  │
  └── trossen_ai_isaac (Isaac Sim/Lab)
        ├── USD assets
        └── Isaac Lab DifferentialIK
```

### 1.3 공통 Action Space (16D)

모든 repo에서 동일한 convention:

```
[0]      base linear velocity    m/s
[1]      base angular velocity   rad/s
[2:8]    left arm joints         rad (6 DOF)
[8]      left gripper            m (0.01~0.044)
[9:15]   right arm joints        rad (6 DOF)
[15]     right gripper           m (0.01~0.044)
```

## 2. 통합 설계 원칙

### 2.1 LeRobot 플러그인 시스템 활용

LeRobot v0.4+의 BYO (Bring Your Own) 플러그인 시스템을 통합의 핵심 메커니즘으로 활용:

```
패키지 네이밍 컨벤션 (자동 발견):
  lerobot_robot_*         → RobotConfig 자동 등록
  lerobot_teleoperator_*  → TeleoperatorConfig 자동 등록
  lerobot_camera_*        → CameraConfig 자동 등록
  lerobot_policy_*        → PreTrainedConfig 자동 등록

발견 메커니즘:
  importlib.metadata.distributions()로 설치된 패키지 스캔
  → import 시 @register_subclass 데코레이터가 등록
  → CLI에서 --robot.type=my_name 으로 사용 가능
```

### 2.2 Feature Name 통일

HW와 Sim 간 데이터 호환의 핵심. lerobot_trossen의 naming을 기준으로 통일:

```python
# lerobot_trossen (HW)의 feature names — 이것이 기준
action_features = {
    "left_joint_0.pos": float,          # rad
    "left_joint_1.pos": float,
    "left_joint_2.pos": float,
    "left_joint_3.pos": float,
    "left_joint_4.pos": float,
    "left_joint_5.pos": float,
    "left_left_carriage_joint.pos": float,  # meters (gripper)
    "right_joint_0.pos": float,
    "right_joint_1.pos": float,
    "right_joint_2.pos": float,
    "right_joint_3.pos": float,
    "right_joint_4.pos": float,
    "right_joint_5.pos": float,
    "right_left_carriage_joint.pos": float,
    "x.vel": float,                     # m/s (base linear)
    "theta.vel": float,                 # rad/s (base angular)
}

# Sim 플러그인도 동일한 이름을 사용해야 함
# → 동일한 policy가 HW와 Sim 양쪽에서 동작
```

### 2.3 Sim과 HW의 분리 개발, 나중에 통합

HW 쪽 repo 구조가 미확정이므로:

- Sim 관련 코드를 **독립 repo로 먼저 구축**
- Feature name과 데이터 포맷을 HW와 맞춰놓으면, 추후 어떤 방식으로든 통합 가능

## 3. 통합 Repo 구조

### 3.1 Sim 전용 Repo (현재 구축 대상)

```
kiro-mobile-ai/                          # 새 repo (uv workspace)
├── pyproject.toml                       # workspace root
├── uv.lock
│
├── packages/
│   │
│   │  ── Core ─────────────────────────────────────────
│   │
│   ├── kiro-core/                       # 공통 타입, 상수, IK
│   │   ├── pyproject.toml               # deps: numpy, pinocchio
│   │   └── src/kiro_core/
│   │       ├── constants.py             # MB_ACTION_DIM=16, joint names/limits
│   │       ├── types.py                 # Action, Observation dataclass
│   │       ├── ik.py                    # Pinocchio damped LS IK solver
│   │       └── base_kinematics.py       # Unicycle model (v,w) ↔ (vx,vy,wz)
│   │
│   │  ── Sim Backends ─────────────────────────────────
│   │
│   ├── kiro-sim-mujoco/                 # MuJoCo simulation
│   │   ├── pyproject.toml               # deps: mujoco>=3.0, kiro-core
│   │   └── src/kiro_sim_mujoco/
│   │       ├── sim.py                   # MuJoCoMobileAI
│   │       └── cameras.py
│   │
│   ├── kiro-sim-isaac/                  # Isaac Sim simulation
│   │   ├── pyproject.toml               # deps: kiro-core (Isaac는 시스템 의존)
│   │   └── src/kiro_sim_isaac/
│   │       ├── sim.py                   # IsaacMobileAI
│   │       └── cameras.py
│   │
│   │  ── Teleop ───────────────────────────────────────
│   │
│   ├── kiro-teleop/                     # 입력 장치
│   │   ├── pyproject.toml               # deps: pygame, evdev, kiro-core
│   │   └── src/kiro_teleop/
│   │       ├── keyboard.py              # pygame 키보드 (base velocity)
│   │       ├── joystick.py              # evdev 조이스틱 (EE twist)
│   │       └── interface.py             # TeleopDevice ABC
│   │
│   │  ── Gymnasium ────────────────────────────────────
│   │
│   ├── kiro-gym/                        # Gymnasium 환경
│   │   ├── pyproject.toml               # deps: gymnasium, kiro-sim-mujoco
│   │   └── src/gym_kiro/               # gym_ 접두사 (LeRobot 호환)
│   │       ├── __init__.py              # gym.register("gym_kiro/MobileAI-v0")
│   │       └── env.py                   # MobileAIEnv
│   │
│   │  ── Data ─────────────────────────────────────────
│   │
│   └── kiro-data/                       # LeRobot 포맷 데이터 수집
│       ├── pyproject.toml               # deps: pyarrow, kiro-core
│       └── src/kiro_data/
│           ├── recorder.py              # LeRobot v3.0 writer
│           └── schema.py               # 스키마 정의
│
├── assets/
│   ├── mjcf/                            # MuJoCo 모델 (← trossen-ai-simulation)
│   ├── usd/                             # Isaac USD (← trossen_ai_isaac)
│   └── urdf/                            # IK용 URDF (공용)
│
└── scripts/
    ├── teleop_mujoco.py                 # MuJoCo teleop + 데이터 수집
    ├── teleop_isaac.py                  # Isaac teleop + 데이터 수집
    └── evaluate_policy.py               # gym env에서 policy 평가
```

### 3.2 코드 이식 소스 매핑

| 대상 패키지     | 이식 소스             | 주요 파일                                  |
| --------------- | --------------------- | ------------------------------------------ |
| kiro-core       | trossen-ai-simulation | `common/`, `teleop.py`의 ArmIK, constants  |
| kiro-sim-mujoco | trossen-ai-simulation | `src/mobile_ai_sim/sim.py`                 |
| kiro-sim-isaac  | trossen_ai_isaac      | `scripts/controller.py` 기반으로 새로 구현 |
| kiro-teleop     | trossen-ai-simulation | `src/mobile_ai_sim/teleop.py`의 input 부분 |
| kiro-gym        | gym-mobile-aloha      | `gym_mobile_aloha/env.py`                  |
| kiro-data       | trossen-ai-simulation | `scripts/record_lerobot.py`                |
| assets/mjcf     | trossen-ai-simulation | `assets/model/`                            |
| assets/usd      | trossen_ai_isaac      | `assets/robots/`                           |
| assets/urdf     | trossen-ai-simulation | `assets/model/urdf/`                       |

### 3.3 패키지 의존성 관계

```
kiro-core  ←─────────────────────────────────────────┐
  │                                                    │
  ├── kiro-sim-mujoco (kiro-core + mujoco)             │
  │     │                                              │
  │     └── kiro-gym (kiro-sim-mujoco + gymnasium)     │
  │                                                    │
  ├── kiro-sim-isaac (kiro-core)                       │
  │                                                    │
  ├── kiro-teleop (kiro-core + pygame + evdev)         │
  │                                                    │
  └── kiro-data (kiro-core + pyarrow) ─────────────────┘
```

## 4. HW 통합 방향 (추후)

### 4.1 세 가지 통합 옵션

HW repo 구조가 확정되면, 다음 중 하나로 통합:

#### 옵션 A: lerobot_trossen workspace에 합류

kiro 패키지들을 lerobot_trossen의 workspace member로 추가:

```
lerobot_trossen/                         # 기존 repo에 추가
├── pyproject.toml                       # workspace members 확장
├── packages/
│   ├── lerobot_robot_trossen/           # 기존 HW robot (그대로)
│   ├── lerobot_teleoperator_trossen/    # 기존 HW teleop (그대로)
│   ├── lerobot_robot_kiro/              # ★ Sim robot wrapper
│   ├── lerobot_teleoperator_kiro/       # ★ Sim teleop wrapper
│   ├── kiro-core/                       # ★ 공통 코드
│   ├── kiro-sim-mujoco/                 # ★ MuJoCo backend
│   └── ...
```

- 장점: 단일 repo에서 HW/Sim 전체 관리, `uv sync` 한 번으로 전체 설치
- 단점: lerobot_trossen의 ownership/권한 필요

#### 옵션 B: LeRobot 플러그인으로 독립 제공

kiro repo에 LeRobot 플러그인 패키지만 추가:

```
kiro-mobile-ai/                          # 현재 repo에 추가
├── packages/
│   ├── ...                              # 기존 kiro 패키지들
│   ├── lerobot-robot-kiro/              # ★ LeRobot Robot 플러그인
│   │   └── src/lerobot_robot_kiro/
│   │       ├── mujoco_robot.py          # @RobotConfig.register_subclass("kiro_mujoco")
│   │       └── isaac_robot.py           # @RobotConfig.register_subclass("kiro_isaac")
│   └── lerobot-teleoperator-kiro/       # ★ LeRobot Teleoperator 플러그인
│       └── src/lerobot_teleoperator_kiro/
│           ├── gamepad_teleop.py        # @TeleoperatorConfig.register_subclass("kiro_gamepad")
│           └── keyboard_teleop.py       # @TeleoperatorConfig.register_subclass("kiro_keyboard")
```

- 장점: 독립적 개발, lerobot_trossen과 무관하게 동작
- 단점: 두 repo 별도 설치 필요

#### 옵션 C: 독립 유지 + 상호 dependency

```
kiro-mobile-ai/
  └── optional dependency: lerobot_trossen

lerobot_trossen/
  └── optional dependency: kiro-mobile-ai
```

- 장점: 각 팀 독립 개발
- 단점: 통합 환경 설정이 번거로움

### 4.2 옵션 선택 기준

| 기준                              | 옵션 A | 옵션 B | 옵션 C |
| --------------------------------- | ------ | ------ | ------ |
| HW 팀이 lerobot_trossen 사용 확정 | ★ 최적 | 가능   | 가능   |
| HW 팀이 lerobot 직접 사용         | 불가   | ★ 최적 | 가능   |
| HW repo 구조 미정                 | 불가   | 가능   | ★ 최적 |

현재 상황에서는 **옵션 B 또는 C로 시작**하고, HW 쪽이 확정되면 옵션 A로 전환 가능.

### 4.3 어떤 옵션이든 공통 요구사항

- **Feature name 통일**: `left_joint_0.pos`, `x.vel` 등 lerobot_trossen과 동일한 naming
- **단위 통일**: rad (arm joints), m (gripper), m/s (base linear), rad/s (base angular)
- **데이터 포맷**: LeRobot v3.0 (parquet + mp4)
- **카메라 이름**: `top_cam` (또는 `cam_high`), `cam_left_wrist`, `cam_right_wrist`

## 5. 통합 시 데이터 흐름

### 5.1 LeRobot CLI 기반 통합 워크플로우

LeRobot 플러그인이 구현되면, 동일한 CLI로 HW/Sim 전환 가능:

```bash
# ① MuJoCo Sim teleop + 데이터 수집
uv run lerobot-record \
  --robot.type=kiro_mujoco \
  --teleop.type=kiro_gamepad \
  --dataset.repo_id=user/sim_data

# ② 실제 HW teleop + 데이터 수집
uv run lerobot-record \
  --robot.type=mobileai_robot \
  --teleop.type=mobileai_leader_teleop \
  --dataset.repo_id=user/hw_data

# ③ 학습 (동일한 CLI, 데이터 소스만 다름)
uv run lerobot-train \
  --dataset.repo_id=user/sim_data \
  --policy.type=pi0

# ④ Gymnasium 환경에서 policy 평가
uv run lerobot-eval \
  --env.type=kiro \
  --env.task=MobileAI-v0 \
  --policy.path=outputs/train/pi0/

# ⑤ 학습된 policy를 실제 HW에서 실행
uv run lerobot-record \
  --robot.type=mobileai_robot \
  --policy.path=outputs/train/pi0/ \
  --dataset.repo_id=user/hw_eval
```

### 5.2 Standalone 워크플로우 (LeRobot 없이)

LeRobot을 설치하지 않은 환경에서도 시뮬레이션 + 데이터 수집 가능:

```bash
# MuJoCo teleop + LeRobot 포맷 데이터 수집
python scripts/teleop_mujoco.py \
  --task "pick up the red cube" \
  --output ./datasets/sim_data

# Isaac Sim teleop (Isaac 자체 Python 환경)
~/isaacsim/python.sh scripts/teleop_isaac.py \
  --task "pick up the red cube" \
  --output ./datasets/isaac_data
```

### 5.3 Cross-over 워크플로우

물리 leader arm과 sim robot을 연결하는 것도 가능 (feature name이 동일하므로):

```bash
# 물리 leader arm → MuJoCo sim follower
uv run lerobot-record \
  --robot.type=kiro_mujoco \
  --teleop.type=mobileai_leader_teleop \
  --dataset.repo_id=user/cross_data
```

이 경우 IK가 개입하지 않아 joint trajectory 분포가 HW 데이터와 동일해지는 장점이 있음.

## 6. 마이그레이션 우선순위

| 순서 | 작업                            | 소스                                      | 비고                                      |
| ---- | ------------------------------- | ----------------------------------------- | ----------------------------------------- |
| 1    | uv workspace 초기화 + kiro-core | trossen-ai-simulation의 Python 코드       | types, constants, IK, base kinematics     |
| 2    | kiro-teleop                     | trossen-ai-simulation의 teleop.py         | keyboard, joystick (ROS2 의존 제거)       |
| 3    | kiro-sim-mujoco                 | trossen-ai-simulation의 sim.py            | MuJoCo sim backend                        |
| 4    | kiro-data                       | trossen-ai-simulation의 record_lerobot.py | LeRobot v3.0 writer                       |
| 5    | kiro-gym                        | gym-mobile-aloha                          | Gymnasium 환경 이식                       |
| 6    | kiro-sim-isaac                  | trossen_ai_isaac 기반                     | Mobile AI teleop 새로 구현 (가장 큰 작업) |
| 7    | LeRobot 플러그인                | 새로 구현                                 | HW 통합 확정 후                           |

### 6.1 리스크 평가

| 작업 | 리스크   | 이유                                                      |
| ---- | -------- | --------------------------------------------------------- |
| 1~4  | 낮음     | 기존 trossen-ai-simulation의 Python 코드 재배치           |
| 5    | 낮음     | gym-mobile-aloha의 이식                                   |
| 6    | **높음** | Mobile AI에 대한 Isaac teleop이 없어서 새로 구현 필요     |
| 7    | 중간     | LeRobot 플러그인 인터페이스 구현 (Robot/Teleoperator ABC) |
