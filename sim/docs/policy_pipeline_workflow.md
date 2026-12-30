# Stationary AI → Mobile AI: End-to-End Policy Pipeline Workflow

## Context

Stationary AI 플랫폼에서 먼저 전체 파이프라인(데이터 수집 → 학습 → 추론 검증)을 검증한 뒤, Mobile AI로 확장한다. Stationary AI는 base 이동 없이 bimanual 양팔 제어만 다루므로 파이프라인 검증에 적합하고, OpenPI에 이미 ALOHA bimanual checkpoint가 있어 비교/참조가 가능하다.

### 파이프라인 개요

```
[Phase 1]         [Phase 2]         [Phase 3]         [Phase 4]
 Teleop 환경  →   데이터 수집    →   PI0 학습     →   Sim 추론 평가
 구축              (LeRobot)         (OpenPI)          (OpenPI 서버
                                                       + Gym 클라이언트)

                           [Phase 5]              [Phase 6]
                            Mobile AI  →           HW 통합
                            확장                    (실제 로봇)
```

### 프레임워크 역할 분담

| 역할                   | 프레임워크         | 설명                                          |
| ---------------------- | ------------------ | --------------------------------------------- |
| 데이터 수집 + 저장     | **LeRobot**        | teleop 녹화, LeRobotDataset (parquet + video) |
| 학습 (PI0 fine-tuning) | **OpenPI**         | JAX 기반 학습, checkpoint 관리                |
| 추론 서빙              | **OpenPI**         | WebSocket 서버-클라이언트 아키텍처            |
| Sim 평가               | **gym_trossen_ai** | Gymnasium 환경에서 policy rollout             |

---

## Phase 1: Stationary AI 데이터 수집 환경 구축

### 1.1 Constants 추가

파일: `packages/trossen_ai_sim/src/trossen_ai_sim/core/constants.py`

기존 mobile 상수 아래에 stationary 전용 섹션 추가:

- `ST_ACTION_DIM = 14` (6+1+6+1, base 없음)
- `ST_MUJOCO_DIM = 16` (6+2+6+2)
- `ST_CAMERA_NAMES = ["top_cam", "bottom_cam", "cam_left_wrist", "cam_right_wrist"]` (4개)
- `ST_IDX_*` action 인덱스 슬라이스 (0-based, base offset 없음)
- `ST_MJ_IDX_*` MuJoCo ctrl 인덱스 슬라이스
- `ST_JOINT_NAMES` (14개 joint names)

공유 상수 (GRIPPER_OPEN/CLOSE, IK params, JOINT_LIMITS, CAMERA_WIDTH/HEIGHT/FPS)는 그대로 재사용.

### 1.2 MuJoCoStationaryAI 클래스

파일: `packages/trossen_ai_sim/src/trossen_ai_sim/sim/mujoco_stationary.py`

MobileAISim과 동일한 인터페이스, base 로직 제거:

- 14-D action → 16-D MuJoCo ctrl 변환 (arms direct, gripper → mirrored pair)
- qpos 읽기: index 0부터 시작 (base offset 없음)
- 카메라 4개 렌더링 (ST_CAMERA_NAMES)
- body_to_world / world_to_body 불필요

### 1.3 StationaryTeleopController 클래스

파일: `packages/trossen_ai_sim/src/trossen_ai_sim/teleop/teleop_stationary.py`

TeleopController에서 base 키보드 제어 제거:

- 14-D action 출력 (arm + gripper only)
- 조이스틱 IK 제어는 동일 (ArmIK 재사용)
- qpos offset: base 없으므로 qpos[0:8]=left, qpos[8:16]=right
- `_update_base()` 제거

### 1.4 Teleop 메인 스크립트

파일: `scripts/teleop_mujoco_stationary.py`

`teleop_mujoco_mobile.py`와 동일 구조, 차이점:

- MuJoCoStationaryAI + StationaryTeleopController 사용
- 카메라 4개 뷰포트 (2x2 그리드)
- `--record` 옵션으로 LeRobot 데이터셋 녹화
- 기본 repo-id: `trossen/stationary_ai_teleop`
- Recorder features: state_dim=14, action_dim=14, camera_names=4개
- 고정 카메라 뷰어 (base 추적 불필요)

### 1.5 MJCF keyframe name 추가

파일: `assets/mjcf/stationary_ai/stationary_ai_transfer_cube.xml`

```xml
<key name="home" qpos="0 0 0 0 0 0 0 0  0 0 0 0 0 0 0 0  0.15 0.0 0.05 1 0 0 0"/>
```

### 검증 방법

```bash
# 1. Teleop 동작 확인
python scripts/teleop_mujoco_stationary.py

# 2. 녹화 + 데이터셋 검증
python scripts/teleop_mujoco_stationary.py --record --task "transfer_cube"
uv run lerobot-dataset-viz \
  --repo-id trossen/stationary_ai_teleop \
  --root data \
  --episode-index 0 \
  --display-compressed-images False
```

---

## Phase 2: 데이터 수집

### 2.1 Task 정의

- Transfer cube task: 한쪽 팔에서 다른 쪽 팔로 큐브 전달
- **성공 에피소드만 수집** (PI0는 imitation learning → 성공 데모만 학습)

### 2.2 데이터 수집 실행

```bash
python scripts/teleop_mujoco_stationary.py --record --task "transfer_cube"
```

- 최소 **50+ 에피소드** 권장 (PI0 fine-tuning 기준)
- 에피소드 길이는 가변 (PI0는 frame-by-frame 학습이므로 문제없음)
- Ctrl+C로 에피소드 종료 → 재실행 시 자동 누적

### 2.3 데이터셋 검증

```bash
uv run lerobot-dataset-viz \
  --repo-id trossen/stationary_ai_teleop \
  --root data \
  --episode-index 0 \
  --display-compressed-images False
```

### 2.4 (선택) HuggingFace Hub 업로드

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset(
    repo_id="trossen/stationary_ai_teleop",
    root="data/trossen/stationary_ai_teleop",
)
dataset.push_to_hub(push_videos=True, private=False, license="apache-2.0")
```

---

## Phase 3: OpenPI PI0 학습 (Fine-tuning)

### 3.1 Training Config 추가

OpenPI repo: `src/openpi/training/config.py`

기존 `pi0_aloha_sim` config를 참조하여 stationary AI config 등록:

```python
pi0_stationary_ai_sim = TrainConfig(
    ...
    data=LeRobotAlohaDataConfig(
        repo_id="trossen/stationary_ai_teleop",
        root="<path_to_dataset>",
        ...
    ),
    ...
)
```

- Base model: `pi0_base` checkpoint (사전학습된 범용 로봇 모델)
- Action dim: 14 (stationary bimanual)
- Camera mapping: 4개 카메라 → PI0 내부 이미지 키 매핑

### 3.2 Policy Transform 작성

OpenPI repo: `src/openpi/policies/stationary_ai_policy.py`

기존 `aloha_policy.py` 참조:

- `StationaryAIInputs`: 카메라 4개 → PI0 이미지 키 매핑, state 14-D 변환
- `StationaryAIOutputs`: PI0 출력 → 14-D action 변환
- ALOHA와의 차이: base velocity 없음, 카메라 4개 (ALOHA는 1~4개)

### 3.3 Fine-tuning 실행

```bash
cd /path/to/openpi
uv run scripts/train.py --config pi0_stationary_ai_sim
```

- Checkpoint 저장 경로 확인 (기본: `~/.cache/openpi/checkpoints/`)
- 학습 progress 모니터링 (loss, step count)
- 기본 20,000 steps (pi0_aloha_sim 기준)

---

## Phase 4: 추론 서버 + Sim 평가

### 4.1 OpenPI 추론 서버

```bash
cd /path/to/openpi
uv run scripts/serve_policy.py \
  --policy.config pi0_stationary_ai_sim \
  --policy.dir <checkpoint_path> \
  --port 8000
```

서버는 WebSocket으로 observation을 받아 action을 반환.

### 4.2 Sim 클라이언트

두 가지 옵션:

**옵션 A: Gym 환경 확장** (장기적으로 권장)
- `gym_trossen_ai`에 `StationaryAiEnv` 추가
- dm-control 기반 step loop
- `render_mode="human"` 지원 (OpenCV 실시간 시각화)

**옵션 B: 독립 eval 스크립트** (빠르게 검증 가능)
- OpenPI `examples/aloha_sim/` 패턴 참조
- `openpi_client.WebsocketClientPolicy`로 서버 연결
- `ActionChunkBroker`로 action chunking 처리
- StationaryAISim으로 sim 실행 + MuJoCo viewer 렌더링

### 4.3 평가 실행

```bash
# Terminal 1: 추론 서버
uv run scripts/serve_policy.py --env STATIONARY_AI_SIM --port 8000

# Terminal 2: Sim 클라이언트
python scripts/eval_stationary.py --host 0.0.0.0 --port 8000
```

### 4.4 평가 지표

- Task 성공률 (reward threshold 기반)
- 에피소드 길이 분포
- 정성적 평가: 시각적으로 policy rollout 확인

---

## Phase 5: Mobile AI로 확장

Phase 1-4가 stationary에서 검증되면, 동일한 패턴으로 mobile AI에 적용.

### 5.1 데이터 수집
- 기존 `teleop_mujoco_mobile.py --record` 사용 (이미 구현됨)
- 50+ 에피소드 수집

### 5.2 Mobile AI Policy Transform
- `mobile_ai_policy.py` 작성
- 16-D action (2 base + 14 arm/grip)
- 3 카메라 매핑

### 5.3 Training Config
- `pi0_mobile_ai_sim` config 추가
- Base model: `pi0_base` 또는 stationary에서 fine-tuned checkpoint

### 5.4 Fine-tuning + 평가
- Phase 3-4와 동일한 프로세스
- `gym_trossen_ai/MobileAiEnv`로 sim 평가

---

## Phase 6: HW 인터페이스 통합

Sim에서 검증된 policy를 실제 로봇에 배포.

### 6.1 Real Robot Environment
- `openpi_client.runtime.Environment` 인터페이스 구현
- 실제 카메라 스트림 → observation 변환
- action → 로봇 모터 명령 변환

### 6.2 배포 아키텍처
- OpenPI 추론 서버 (GPU 머신) + 로봇 클라이언트 (로봇 PC)
- WebSocket 통신으로 분리

---

## 작업 우선순위 요약

| 순서  | 작업                                 | 의존성  | 예상 난이도 |
| ----- | ------------------------------------ | ------- | ----------- |
| **1** | Phase 1: Stationary teleop 환경 구축 | 없음    | 중          |
| **2** | Phase 2: 데이터 수집 (50+ 에피소드)  | Phase 1 | 저 (수작업) |
| **3** | Phase 3: OpenPI fine-tuning          | Phase 2 | 상          |
| **4** | Phase 4: Sim 추론 평가               | Phase 3 | 중          |
| **5** | Phase 5: Mobile AI 확장              | Phase 4 | 중          |
| **6** | Phase 6: HW 통합                     | Phase 5 | 상          |

## 핵심 파일 목록

### Phase 1 — 생성/수정 (trossen-ai-simulation repo)

| 파일                                                        | 작업                              |
| ----------------------------------------------------------- | --------------------------------- |
| `core/constants.py`                                         | ST_* 상수 추가                    |
| `sim/mujoco_stationary.py`                                  | MuJoCoStationaryAI 클래스         |
| `teleop/teleop_stationary.py`                               | StationaryTeleopController 클래스 |
| `scripts/teleop_mujoco_stationary.py`                       | 메인 teleop 스크립트              |
| `assets/mjcf/stationary_ai/stationary_ai_transfer_cube.xml` | keyframe name 추가                |

### Phase 3-4 — 생성/수정 (openpi repo)

| 파일                                          | 작업                       |
| --------------------------------------------- | -------------------------- |
| `src/openpi/policies/stationary_ai_policy.py` | input/output transforms    |
| `src/openpi/training/config.py`               | training config 추가       |
| `scripts/serve_policy.py`                     | STATIONARY_AI_SIM env 등록 |
| `examples/stationary_ai_sim/`                 | sim client + eval 스크립트 |

### 재사용 (변경 없음)

| 파일                  | 용도                     |
| --------------------- | ------------------------ |
| `core/ik.py`          | ArmIK (Pinocchio DLS IK) |
| `core/orientation.py` | 쿼터니언 유틸            |
| `data/recorder.py`    | LeRobot Recorder         |

## Mobile vs Stationary 비교

|                   | Mobile AI                        | Stationary AI                            |
| ----------------- | -------------------------------- | ---------------------------------------- |
| Action dim        | 16 (2 base + 14 arm/grip)        | 14 (arm/grip only)                       |
| MuJoCo ctrl dim   | 19 (3 base + 16 arm/grip)        | 16 (arm/grip only)                       |
| Qpos offset       | base=qpos[0:3], arms=qpos[3:]    | arms=qpos[0:]                            |
| Cameras           | 3 (top, left_wrist, right_wrist) | 4 (top, bottom, left_wrist, right_wrist) |
| Base kinematics   | body_to_world / world_to_body    | 없음                                     |
| Teleop base input | 키보드 화살표                    | 없음                                     |
