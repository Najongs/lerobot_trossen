# Trossen AI Sim 프로젝트 현황

## 1. 프로젝트 목표

C++ ROS2 기반 Trossen Mobile AI 시뮬레이션을 **순수 Python 패키지**로 마이그레이션하여,
시뮬레이션 teleop 데이터 수집 → PI0 모델 학습 → gym 환경 평가 파이프라인을 구축한다.

## 2. 프로젝트 구조

```
trossen-ai-simulation/                         # uv workspace root
├── pyproject.toml                          # workspace 설정 + lerobot 의존성
├── assets/
│   ├── mjcf/mobile_ai/                     # MuJoCo MJCF 모델
│   ├── usd/                                # Isaac Sim USD
│   └── urdf/                               # IK용 URDF
│
├── packages/
│   ├── trossen_ai_sim/                     # 시뮬레이션 코어 패키지
│   │   ├── pyproject.toml
│   │   └── src/trossen_ai_sim/
│   │       ├── core/
│   │       │   ├── constants.py            ✅ 완료
│   │       │   ├── base_kinematics.py      ✅ 완료
│   │       │   ├── ik.py                   ✅ 완료
│   │       │   └── orientation.py          ✅ 완료
│   │       ├── teleop/
│   │       │   ├── __init__.py             ✅ 완료
│   │       │   └── teleop_mobile.py        ✅ 완료
│   │       ├── sim/
│   │       │   └── mujoco_mobile.py        ✅ 완료
│   │       └── data/
│   │           ├── __init__.py             ✅ 완료
│   │           └── recorder.py             ✅ 완료
│   │
│   └── gym_trossen_ai/                     # Gymnasium 환경 패키지
│       ├── pyproject.toml
│       ├── LICENSE                         ✅ Apache 2.0 (gym-aloha 유래)
│       └── src/gym_trossen_ai/
│           ├── __init__.py                 ✅ 완료 (MobileAi/StationaryAi 환경 등록)
│           ├── env.py                      ✅ 완료 (MobileAiEnv, StationaryAiEnv)
│           ├── utils.py                    ✅ 완료 (sample_box_pose, sample_stationary_box_pose)
│           ├── tasks/
│           │   ├── sim_mobile.py           ✅ 완료
│           │   └── sim_stationary.py       ✅ 완료
│           └── lerobot_plugin/
│               └── __init__.py             ✅ 완료 (TrossenAiEnv EnvConfig)
│
├── scripts/
│   └── teleop_mujoco_mobile.py             ✅ 완료 (teleop + recording)
│
├── data/                                   # 녹화 데이터셋 저장 경로
│
└── tests/
    ├── test_gym.py                         ✅ 동작 확인
    └── test_teleop.py                      ✅ 동작 확인
```

## 3. 패키지 의존성

```
trossen_ai_sim (mujoco, pinocchio, pygame, opencv-python, numpy, icecream)
      ↑
gym_trossen_ai (gymnasium, dm-control, trossen-ai-sim)

Root workspace:
  lerobot >= 0.4.3 (LeRobot 데이터셋 + 학습 프레임워크)
```

## 4. 완료된 작업

| #   | 작업                            | 설명                                                     |
| --- | ------------------------------- | -------------------------------------------------------- |
| 1   | core/constants.py               | C++ 파라미터 통합, joint limits, gripper 정규화          |
| 2   | core/base_kinematics.py         | body↔world 속도 변환 (unicycle 모델)                     |
| 3   | core/ik.py + orientation.py     | Pinocchio 기반 damped LS IK 솔버, 쿼터니언 유틸          |
| 4   | gym_trossen_ai 패키지           | gym-aloha → Trossen AI 마이그레이션 완료                 |
| 5   | uv workspace 설정               | root pyproject.toml + 패키지별 pyproject.toml            |
| 6   | MJCF asset 경로 정리            | meshdir/texturedir 상대경로 수정                         |
| 7   | test_gym.py                     | 시뮬레이션 정상 동작 확인                                |
| 8   | teleop/teleop_mobile.py         | pygame 키보드(base) + 조이스틱(arm) 텔레옵 컨트롤러      |
| 9   | sim/mujoco_mobile.py            | MuJoCo 시뮬레이터 래퍼 (action↔ctrl 변환, 카메라 렌더링) |
| 10  | data/recorder.py                | LeRobot 데이터셋 레코더 (플랫폼-독립적 인터페이스)       |
| 11  | scripts/teleop_mujoco_mobile.py | teleop + sim + viewer + OpenCV viewport + recording 통합 |
| 12  | 타임스텝 통합                   | SIM_DT/CTRL_DT 분리 → model.opt.timestep 단일 소스       |
| 13  | MuJoCo viewer 설정              | UI 패널 비활성화, FREE 카메라 base 추적                  |
| 14  | OpenCV 카메라 viewport          | 3대 카메라 30FPS 렌더링, 0.5x 축소 표시                  |
| 15  | 그리퍼 미러링 버그 수정         | GRIP_R에 음수값 전달하던 문제 → 양쪽 모두 양수값         |
| 16  | Ctrl+C graceful 종료            | signal handler로 save_episode() 완료 보장                |

## 5. 완료된 TODO (이전)

| #   | 작업                       | 설명                                             | 상태   |
| --- | -------------------------- | ------------------------------------------------ | ------ |
| 1   | LeRobot ACT 학습 테스트    | 녹화 데이터로 lerobot_train 실행 검증 (6K 스텝)  | ✅ 완료 |
| 2   | LeRobot 평가 연동          | gym_trossen_ai + lerobot_eval 플러그인 통합      | ✅ 완료 |
| 3   | Stationary AI 텔레옵       | 고정형 로봇 teleop + 데이터 수집 + HF Hub 업로드 | ✅ 완료 |
| 4   | StationaryAiEnv 구현       | Gymnasium 환경 등록, obs/action space, reward    | ✅ 완료 |
| 5   | LeRobot EnvConfig 플러그인 | `trossen_ai` EnvConfig 서브클래스 등록           | ✅ 완료 |

## 6. 남은 TODO

### 즉시 (이번 주)

| #   | 작업                 | 설명                                                 | 우선순위 |
| --- | -------------------- | ---------------------------------------------------- | -------- |
| 1   | ACT 100K 스텝 본학습 | 기존 데이터셋으로 100K 스텝 학습 (~16시간, RTX 3060) | **높음** |
| 2   | 100K 학습 후 eval    | eval 영상으로 로봇 행동 확인, 성공률 측정            | **높음** |

### 단기 (결과 보고 후)

| #   | 작업                   | 설명                                                                | 우선순위 |
| --- | ---------------------- | ------------------------------------------------------------------- | -------- |
| 3   | 학습 결과 분석 및 판단 | 성공률 기반으로 다음 행동 결정 (데이터 추가 or 하이퍼파라미터 조정) | 높음     |
| 4   | 에피소드 추가 수집     | 성공률 부족 시 50→100+ 에피소드로 데이터 확장                       | 조건부   |
| 5   | 멀티 에피소드 녹화     | 에피소드 간 리셋 + 연속 녹화 지원 (현재: 단일 에피소드)             | 중간     |

### 중기 (ACT 파이프라인 안정화 후)

| #   | 작업                   | 설명                                                  | 우선순위 |
| --- | ---------------------- | ----------------------------------------------------- | -------- |
| 6   | PI0 학습               | Colab A100에서 PI0 학습 (3B 파라미터, VRAM 40GB 필요) | 중간     |
| 7   | Mobile AI eval 지원    | MobileAiEnv용 lerobot_plugin 추가 (base_vel 포함)     | 중간     |
| 8   | GitHub 워크플로우 정비 | PR 템플릿, CI 기본 설정 (.github/)                    | 낮음     |
| 9   | MJCF 시각적 개선       | material 시스템 활용, 불필요한 rgba 하드코딩 제거     | 낮음     |

## 6. Troubleshooting 기록

### 6.1 LeRobot import 경로 (v0.4.3)

**문제**: `from lerobot.common.datasets.lerobot_dataset import LeRobotDataset` → `ModuleNotFoundError`

**원인**: LeRobot v0.4.3에서 패키지 구조가 변경됨. `lerobot.common` prefix가 제거됨.

**해결**: `from lerobot.datasets.lerobot_dataset import LeRobotDataset`

### 6.2 opencv-python-headless 충돌

**문제**: `cv2.imshow` / `cv2.resize` 호출 시 `AttributeError` 또는 `The function is not implemented` 에러.

**원인**: `lerobot`이 `opencv-python-headless`를 의존성으로 설치하는데, 이 패키지는 GUI 기능(imshow 등)이 없음. `opencv-python`과 `opencv-python-headless`가 동시 설치되면 headless가 우선 로드됨.

**해결**: root `pyproject.toml`에 uv override 추가:
```toml
[tool.uv]
override-dependencies = ["opencv-python-headless ; sys_platform == 'never'"]
```
이렇게 하면 `opencv-python-headless`가 절대 설치되지 않고, `trossen-ai-sim`의 `opencv-python` 의존성만 사용됨.

### 6.3 numpy 버전 불일치로 cv2 모듈 깨짐

**문제**: `cv2.resize` → `AttributeError`, `cv2.__file__` → `None` (빈 namespace package로 로드됨)

**원인**: `uv sync` 과정에서 numpy 버전이 변경되면서 cv2 바이너리 호환이 깨짐.

**해결**: `uv pip install --reinstall opencv-python` (numpy도 함께 재설치됨)

### 6.4 LeRobotDataset.create() FileExistsError

**문제**: `FileExistsError: File exists: 'data/trossen/mobile_ai_teleop'`

**원인**: LeRobot `create()`는 `exist_ok=False`로 디렉토리를 생성하므로, 이전 실행에서 남은 (불완전한) 데이터셋 디렉토리가 있으면 에러 발생.

**해결**: `recorder.py`에서 `create()` 호출 전 기존 디렉토리를 `shutil.rmtree()`로 삭제.
> 주의: 이 방식은 기존 데이터를 날리므로, 추후 멀티 에피소드 지원 시 기존 데이터셋에 append하는 방식으로 변경 필요.

### 6.5 LeRobot root 경로 혼동

**문제**: `LeRobotDataset.create(root="data")` → `data/` 자체가 데이터셋 루트가 됨.

**원인**: LeRobot API에서 `root`는 데이터셋 디렉토리 **그 자체**이지, 상위 디렉토리가 아님. `root=None`이면 `~/.cache/huggingface/lerobot/{repo_id}` 사용.

**해결**: `recorder.py`에서 `ds_root = Path(root) / repo_id`로 조합하여 전달.

### 6.6 Ctrl+C 시 save_episode() 중단

**문제**: Ctrl+C → finally 블록의 `save_episode()` 실행 중 `KeyboardInterrupt` 재발생 → 데이터 저장 실패.

**해결**: `signal.SIGINT` 핸들러로 첫 번째 Ctrl+C는 `stop_requested` 플래그만 설정. 루프가 자연스럽게 종료된 후 `finally`에서 `save_episode()` 완료. 두 번째 Ctrl+C는 강제 종료.

### 6.7 Qt 폰트 경고 (무해)

**증상**: `QFontDatabase: Cannot find font directory ... cv2/qt/fonts`

**원인**: OpenCV Qt 백엔드가 폰트 디렉토리를 찾지 못함. GUI 기능에는 영향 없음.

**조치**: 무시 가능.

## 7. 주요 설계 결정 사항

### 7.1 타임스텝

- `model.opt.timestep` (0.002s)이 **단일 소스**. 별도의 SIM_DT/CTRL_DT 없음.
- `GYM_DT = 0.02` (constants.py)는 gym 환경 전용 (env.step() 당 10 물리 스텝).
- teleop 스크립트는 매 물리 스텝마다 teleop.update() + sim.step() 호출.

### 7.2 실시간 동기화

- 누적 시간 비교 방식: `sim_time` (누적) vs `wall_elapsed` (time.time() - wall_start).
- sim이 wall-clock보다 앞서면 sleep, 뒤처지면 자동 catch-up.

### 7.3 카메라 렌더링 + 녹화

- 카메라는 30FPS 간격 (`cam_interval = round(1/(30*0.002)) = 17` 스텝)으로 렌더링.
- **1회 렌더링으로 viewport 표시 + recording 동시 수행** (해상도 손실 없음).
- Viewport: 0.5x 축소 (OpenCV resize), Recording: 원본 해상도 (640x480).

### 7.4 Recorder 설계

- 플랫폼 독립적: `make_features(state_dim, action_dim, camera_names)`로 features 정의.
- Mobile AI, Stationary AI 등 다양한 플랫폼에서 동일한 `Recorder` 클래스 재사용.
- LeRobot `add_frame()` → `save_episode()` API를 그대로 래핑.

## 8. 파이프라인 활용 방안: LeRobot vs OpenPI

### 8.1 두 프레임워크의 역할

|               | **LeRobot**                     | **OpenPI**                                |
| ------------- | ------------------------------- | ----------------------------------------- |
| 핵심 역할     | **학습 + 평가** 프레임워크      | **추론 서빙** 프레임워크                  |
| PI0 구현      | PyTorch (학습 + 추론)           | JAX (추론 특화)                           |
| gym 환경 사용 | 학습 중/후 rollout 평가에 사용  | 클라이언트에서 env 실행, 서버에 추론 요청 |
| 데이터 흐름   | 오프라인 데이터셋으로 직접 학습 | 학습된 체크포인트를 로드하여 서빙         |
| 아키텍처      | 단일 프로세스                   | WebSocket 서버-클라이언트 분리            |

### 8.2 전체 파이프라인

```
[1. 데이터 수집]  trossen_ai_sim (teleop + recorder)
                      │
                      ▼  LeRobot 데이터셋 (parquet + mp4)
[2. 학습]         LeRobot PI0 학습 (PyTorch)
                      │
                      ▼  학습된 체크포인트
[3. 평가]         LeRobot이 gym_trossen_ai로 rollout 평가
                      │
                      ▼  성공률, 보상 메트릭
[4. 배포 (옵션)]  OpenPI 서버에 체크포인트 로드 → 실제 로봇 서빙
```

### 8.3 사용법

**데이터 수집 (현재 동작)**:
```bash
# 텔레옵만
python scripts/teleop_mujoco_mobile.py

# 텔레옵 + LeRobot 녹화
python scripts/teleop_mujoco_mobile.py --record --task "transfer_cube"

# 옵션
#   --repo-id trossen/mobile_ai_teleop  (데이터셋 이름)
#   --root data                          (저장 경로)
```

**학습 (LeRobot)**:
```bash
uv run lerobot-train \
  --dataset.repo_id=trossen/mobile_ai_teleop \
  --policy.type=pi0
```

**평가 (LeRobot + gym)**:
```bash
uv run lerobot-eval \
  --env.type=trossen_ai \
  --env.task=MobileAiTransferCube-v0 \
  --policy.path=outputs/train/pi0/
```

## 9. Action Space (16D, 공통)

```
[0]      base linear velocity    m/s
[1]      base angular velocity   rad/s
[2:8]    left arm joints         rad (6 DOF)
[8]      left gripper            normalized [0, 1] (0=close, 1=open)
[9:15]   right arm joints        rad (6 DOF)
[15]     right gripper           normalized [0, 1] (0=close, 1=open)
```
