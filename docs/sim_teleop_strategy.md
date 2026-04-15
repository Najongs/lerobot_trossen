# Simulation Teleop 활용 전략

Trossen Mobile AI 플랫폼의 시뮬레이션 teleop 파이프라인 구축 및 데이터 활용 전략.

## 1. 프로젝트 목표

- 키보드/조이스틱으로 Mobile AI를 조작하여 MuJoCo 및 Isaac Sim에서 LeRobot 포맷의 데이터를 수집
- 수집된 시뮬레이션 데이터와 실제 HW 데이터를 활용하여 PI0 등의 policy를 학습
- 학습된 policy를 Gymnasium 환경에서 평가하고, 최종적으로 실제 HW에 배포

## 2. 기존 Repo 분석

### 2.1 관련 Repo 현황

| Repo                      | 역할                                      | 핵심 의존                               | Action Space             |
| ------------------------- | ----------------------------------------- | --------------------------------------- | ------------------------ |
| **trossen-ai-simulation** | MuJoCo teleop + LeRobot 데이터 수집       | ROS2, MuJoCo, Pinocchio                 | 16D                      |
| **gym-mobile-aloha**      | Gymnasium 환경 (policy 평가용)            | MuJoCo, dm-control, gymnasium           | 16D                      |
| **trossen_ai_isaac**      | Isaac Sim/Lab 환경 + RL 학습              | Isaac Sim 5.1, Isaac Lab                | 단일 팔 6D만 teleop 지원 |
| **lerobot_trossen**       | LeRobot용 Trossen HW 플러그인             | trossen_arm, trossen_slate, lerobot≥0.4 | 16D                      |
| **lerobot** (upstream)    | 프레임워크 본체 (학습, 데이터, HW 추상화) | PyTorch, HF Hub, draccus                | -                        |

### 2.2 공통 Action Space (16D)

모든 repo에서 동일한 16D action convention을 사용:

```
action[0]    : base linear velocity (body frame, m/s)
action[1]    : base angular velocity (body frame, rad/s)
action[2:8]  : left arm joint positions (rad) - 6 DOF
action[8]    : left gripper position (m, 0.01~0.044)
action[9:15] : right arm joint positions (rad) - 6 DOF
action[15]   : right gripper position (m, 0.01~0.044)
```

### 2.3 Teleop 파이프라인 비교

#### HW Teleop (lerobot_trossen)

Leader arm의 gravity compensation 모드에서 사람이 직접 관절을 움직이고, encoder 값을 읽어 follower에 전달하는 **joint-space mirroring** 방식. IK가 개입하지 않음.

```
사람 손 → leader arm 물리 관절 → encoder
→ get_all_positions() → 실제 joint position
→ follower arm에 set_all_positions()
```

- base velocity: robot의 odometry를 passive recording (shared state)

#### Sim Teleop (trossen-ai-simulation)

키보드로 base velocity, 조이스틱으로 EE twist를 입력하고 IK solver로 joint position을 계산:

```
키보드 화살표 → base (v_linear, w_angular)
조이스틱 L/R  → EE twist (6D per arm)
→ Pinocchio Jacobian + Damped Least-Squares IK
→ joint position targets
→ MuJoCo actuator
```

- IK 파라미터: `IK_DAMPING=0.05`, `IK_SCALE=1.0`, 500Hz

#### Isaac Sim Teleop (trossen_ai_isaac)

현재 단일 팔 WXAI만 teleop 지원. Mobile AI에 대한 teleop 미구현.

```
Se3Keyboard/Gamepad/SpaceMouse → 6D tensor
→ DifferentialInverseKinematicsActionCfg (Isaac Lab 빌트인)
→ Damped Least-Squares IK
→ joint position targets
```

- Mobile base + bimanual 동시 teleop 환경 없음 → 새로 구현 필요

## 3. Teleop 방식 차이와 Policy 학습 영향

### 3.1 Joint Trajectory 분포 차이

HW와 Sim의 teleop 방식이 다르기 때문에, 같은 EE 궤적을 의도하더라도 joint-space trajectory의 분포가 다를 수 있음:

| 특성                  | HW (leader arm)             | Sim (joystick + IK)           |
| --------------------- | --------------------------- | ----------------------------- |
| 입력 modality         | 관절 직접 조작              | task-space twist → IK 변환    |
| 조작 특성             | 사람 팔의 자연스러운 움직임 | joystick 제어의 불연속적 입력 |
| Redundancy resolution | 사람이 무의식적으로 결정    | IK solver의 DLS 특성에 의존   |
| Singularity 처리      | 사람이 자연스럽게 피함      | damping으로 속도 감소         |

### 3.2 IK Solver 통일이 필요한가?

**불필요함.** Policy는 joint-space에서 학습하며, IK는 데이터 수집 시에만 사용됨. IK solver 차이보다 입력 modality 차이(leader arm vs joystick)와 물리/시각 sim gap이 훨씬 지배적.

맞춰야 할 것은 IK solver가 아니라 **feature name과 단위**:

```python
# HW와 Sim 모두 동일한 feature name을 사용해야 함
features = {
    "left_joint_0.pos": float,     # rad
    "left_joint_1.pos": float,     # rad
    ...
    "left_left_carriage_joint.pos": float,  # meters (0.01~0.044)
    "right_joint_0.pos": float,
    ...
    "right_left_carriage_joint.pos": float,
    "x.vel": float,                # m/s
    "theta.vel": float,            # rad/s
}
```

## 4. Sim 데이터 활용 전략

### 4.1 전략 비교

#### 전략 1: Sim Pretrain → HW Finetune (추천)

```
Phase 1: Sim 데이터(대량, 다양한 환경)로 PI0 pretrain
Phase 2: HW 데이터(소량, 실제 환경)로 finetune
```

- Sim 데이터의 joint trajectory 분포가 달라도, visual representation과 task structure 학습에 효과적
- Finetune 단계에서 HW 특유의 dynamics에 적응
- PI0 같은 VLA 모델의 pretrained vision encoder와 자연스럽게 결합

#### 전략 2: Co-training (혼합 학습)

```
하나의 학습에 Sim + HW 데이터를 혼합
→ dataset weighting으로 비율 조정 (예: Sim 70% + HW 30%)
```

- Joint trajectory 분포 차이가 noise로 작용할 수 있음
- PI0는 flow matching 기반이라 multi-modal distribution 모델링에 유리
- 잘 되면 가장 좋은 성능, 안 되면 전략 1로 fallback

#### 전략 3: Sim을 환경 diversity 및 augmentation 용도로 활용

Sim 데이터의 주된 가치는 **환경 다양성**:

```
Sim에서 randomize 가능한 요소:
  - 객체 위치/크기/색상/텍스처
  - 조명 방향/강도
  - 테이블 높이/재질
  - 카메라 각도 미세 변화
  - 배경 텍스처
```

활용 방식:

- **Sim teleop + 환경 randomization**: 다양한 환경 설정에서 teleop 데이터 대량 수집
- **HW trajectory replay + visual augmentation**: HW에서 수집한 joint trajectory를 sim에서 replay하면서 시각적 요소만 randomize → joint trajectory 분포 차이 문제를 완전히 회피 (단, 객체 위치가 바뀌면 trajectory가 유효하지 않을 수 있는 한계)

### 4.2 실행 계획

```
1단계 (현재):
  - Sim teleop (키보드+조이스틱) 파이프라인 구축
  - 다양한 환경 설정으로 sim 데이터 대량 수집

2단계 (HW 준비 후):
  - HW teleop으로 실제 데이터 소량 수집
  - Sim pretrain → HW finetune 실험 (전략 1)

3단계 (결과 기반):
  - Co-training 실험 (전략 2)
  - 필요 시 HW trajectory를 sim에서 visual augmentation (전략 3)
```

### 4.3 벤치마크 계획

| 실험                         | 학습 데이터   | 평가 환경 | 목적                 |
| ---------------------------- | ------------- | --------- | -------------------- |
| ① HW only                    | HW 데이터     | 실제 HW   | baseline             |
| ② Sim pretrain → HW finetune | Sim → HW      | 실제 HW   | sim 데이터 가치 검증 |
| ③ Co-training                | Sim + HW 혼합 | 실제 HW   | 혼합 학습 효과       |

## 5. 통합 Repo 구조

### 5.1 설계 원칙

- **새 repo로 시작**: HW 쪽 코드 구조가 미확정이므로, sim 관련 코드를 독립적으로 구축
- **uv workspace**: pure Python 프로젝트로 패키지 분리
- **LeRobot 호환**: feature name과 데이터 포맷을 lerobot_trossen과 통일하여 추후 통합 용이하게 함
- **Isaac Sim 별도 진입점**: Isaac Sim은 자체 Python 런타임 필요

### 5.2 프로젝트 구조

```
kiro-mobile-ai/                          # 새 repo (uv workspace)
├── pyproject.toml
├── uv.lock
│
├── packages/
│   ├── kiro-core/                       # 공통 타입, 상수, IK
│   │   ├── pyproject.toml               # deps: numpy, pinocchio
│   │   └── src/kiro_core/
│   │       ├── constants.py             # MB_ACTION_DIM=16, joint names/limits
│   │       ├── types.py                 # Action, Observation
│   │       ├── ik.py                    # Pinocchio damped LS IK
│   │       └── base_kinematics.py       # (v,w) ↔ (vx,vy,wz)
│   │
│   ├── kiro-sim-mujoco/                 # MuJoCo simulation backend
│   │   ├── pyproject.toml               # deps: mujoco>=3.0, kiro-core
│   │   └── src/kiro_sim_mujoco/
│   │       ├── sim.py                   # MuJoCoMobileAI
│   │       └── cameras.py
│   │
│   ├── kiro-sim-isaac/                  # Isaac Sim simulation backend
│   │   ├── pyproject.toml               # deps: kiro-core
│   │   └── src/kiro_sim_isaac/
│   │       ├── sim.py                   # IsaacMobileAI
│   │       └── cameras.py
│   │
│   ├── kiro-teleop/                     # 입력 장치 (keyboard, gamepad)
│   │   ├── pyproject.toml               # deps: pygame, evdev, kiro-core
│   │   └── src/kiro_teleop/
│   │       ├── keyboard.py
│   │       ├── joystick.py
│   │       └── interface.py             # TeleopDevice ABC
│   │
│   ├── kiro-gym/                        # Gymnasium 환경 (policy 평가용)
│   │   ├── pyproject.toml               # deps: gymnasium, kiro-sim-mujoco
│   │   └── src/gym_kiro/
│   │       ├── __init__.py              # gym.register(...)
│   │       └── env.py
│   │
│   └── kiro-data/                       # LeRobot 포맷 데이터 수집
│       ├── pyproject.toml               # deps: pyarrow, kiro-core
│       └── src/kiro_data/
│           ├── recorder.py              # LeRobot v3.0 writer
│           └── schema.py
│
├── assets/
│   ├── mjcf/                            # MuJoCo 모델
│   ├── usd/                             # Isaac USD
│   └── urdf/                            # IK용 URDF
│
└── scripts/
    ├── teleop_mujoco.py                 # MuJoCo teleop + 데이터 수집
    ├── teleop_isaac.py                  # Isaac teleop + 데이터 수집
    └── evaluate_policy.py               # gym env에서 policy 평가
```

### 5.3 HW 통합 방향

HW repo 구조가 확정되면 다음 중 하나로 통합:

- **lerobot_trossen에 통합**: kiro 패키지들을 workspace member로 추가
- **LeRobot 플러그인으로 제공**: `lerobot_robot_kiro`, `lerobot_teleoperator_kiro` wrapper 추가
- **독립 유지**: HW repo를 dependency로 설치하여 사용

어떤 방향이든 **feature name과 단위의 통일**이 보장되면 데이터 호환성이 유지됨.

## 6. 주요 기술적 고려사항

### 6.1 MuJoCo 모델 구조

```
Mobile AI (MuJoCo): 19 DOF control space
  - Base: 3 actuators (vx_world, vy_world, wz) — velocity control
  - Left arm: 6 actuators (joint position) + 2 gripper fingers (mirrored)
  - Right arm: 6 actuators (joint position) + 2 gripper fingers (mirrored)

Action (16D) → MuJoCo control (19D) 변환:
  - Base: body frame (v,w) → world frame (vx,vy,wz) using measured yaw
  - Gripper: single value → mirrored to both fingers
```

### 6.2 Isaac Sim 모델 구조

```
Mobile AI (Isaac): 26 DOF articulation
  - Caster/swivel: 8 passive joints (indices 0-3, 6-9)
  - Drive wheels: 2 (indices 4-5) — velocity target
  - Arms: 12 interleaved (indices 10-21) — position target
  - Grippers: 4 (indices 22-25)

Isaac IK:
  - Floating base로 인해 Jacobian에 6 DOF 추가
  - arm joint에 대한 Jacobian만 추출 (indices + 6 offset)
  - Mobile AI에 대한 teleop 환경 새로 구현 필요
```

### 6.3 Base Velocity 변환

```
Body frame → World frame (MuJoCo control):
  vx_world = v_body * cos(θ_measured)
  vy_world = v_body * sin(θ_measured)
  wz_world = w_body

World frame → Body frame (observation):
  v_body = vx_world * cos(θ) + vy_world * sin(θ)
  w_body = wz_world

주의: measured yaw (MuJoCo의 d->qpos[2])를 사용해야 drift 방지
```

### 6.4 카메라 구성

| 카메라          | 해상도  | 위치             | 용도                    |
| --------------- | ------- | ---------------- | ----------------------- |
| top_cam         | 320x180 | mobile base 상단 | 전체 workspace 관찰     |
| cam_left_wrist  | 320x180 | left link_6      | left gripper 근접 관찰  |
| cam_right_wrist | 320x180 | right link_6     | right gripper 근접 관찰 |
