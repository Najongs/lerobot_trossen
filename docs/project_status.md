# Trossen AI Sim 프로젝트 현황

## 1. 프로젝트 목표

C++ ROS2 기반 Trossen Mobile AI 시뮬레이션을 **순수 Python 패키지**로 마이그레이션하여,
시뮬레이션 teleop 데이터 수집 → PI0 모델 학습 → gym 환경 평가 파이프라인을 구축한다.

## 2. 프로젝트 구조

```
kiro-mobile-ai-sim/                         # uv workspace root
├── pyproject.toml                          # workspace 설정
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
│   │       ├── teleop/                     ⏳ TODO
│   │       │   ├── keyboard.py
│   │       │   ├── joystick.py
│   │       │   └── interface.py
│   │       ├── sim/                        ⏳ TODO
│   │       │   └── mujoco_sim.py
│   │       └── data/                       ⏳ TODO
│   │           └── recorder.py
│   │
│   └── gym_trossen_ai/                     # Gymnasium 환경 패키지
│       ├── pyproject.toml
│       ├── LICENSE                         ✅ Apache 2.0 (gym-aloha 유래)
│       └── src/gym_trossen_ai/
│           ├── __init__.py                 ✅ 완료
│           ├── env.py                      ✅ 완료
│           ├── utils.py                    ✅ 완료
│           └── tasks/sim_mobile.py         ✅ 완료
│
├── scripts/                                ⏳ TODO
│   └── teleop_mujoco.py
│
└── tests/
    └── test_gym.py                         ✅ 동작 확인
```

## 3. 패키지 의존성

```
trossen_ai_sim (mujoco, pinocchio, pygame, evdev, numpy)
      ↑
gym_trossen_ai (gymnasium, dm-control, trossen-ai-sim)
```

## 4. 완료된 작업

| # | 작업 | 설명 |
|---|------|------|
| 1 | core/constants.py | C++ 파라미터 통합, joint limits, gripper 정규화, SIM_DT/CTRL_DT/GYM_DT |
| 2 | core/base_kinematics.py | body↔world 속도 변환 (unicycle 모델) |
| 3 | core/ik.py + orientation.py | Pinocchio 기반 damped LS IK 솔버, 쿼터니언 유틸 |
| 4 | gym_trossen_ai 패키지 | gym-aloha → Trossen AI 마이그레이션 완료 |
| 5 | uv workspace 설정 | root pyproject.toml + 패키지별 pyproject.toml |
| 6 | MJCF asset 경로 정리 | meshdir/texturedir 상대경로 수정 |
| 7 | test_gym.py | 시뮬레이션 정상 동작 확인 |

## 5. 남은 TODO

| # | 작업 | 설명 | 우선순위 |
|---|------|------|---------|
| 1 | teleop/ 모듈 분리 | pygame 키보드(base) + evdev 조이스틱(EE) 입력 처리 | 높음 |
| 2 | sim/mujoco_sim.py | MuJoCo 시뮬레이터 ABC 기반 재구성 (렌더링, 물리 스텝) | 높음 |
| 3 | data/recorder.py | LeRobot v3.0 포맷 데이터 레코더 (parquet + mp4) | 높음 |
| 4 | scripts/teleop_mujoco.py | teleop + sim + recorder 통합 실행 스크립트 | 높음 |
| 5 | Gymnasium 경고 수정 | body_to_world/world_to_body 반환값 np.array() 래핑 | 낮음 |

## 6. 파이프라인 활용 방안: LeRobot vs OpenPI

### 6.1 두 프레임워크의 역할

| | **LeRobot** | **OpenPI** |
|---|---|---|
| 핵심 역할 | **학습 + 평가** 프레임워크 | **추론 서빙** 프레임워크 |
| PI0 구현 | PyTorch (학습 + 추론) | JAX (추론 특화) |
| gym 환경 사용 | 학습 중/후 rollout 평가에 사용 | 클라이언트에서 env 실행, 서버에 추론 요청 |
| 데이터 흐름 | 오프라인 데이터셋으로 직접 학습 | 학습된 체크포인트를 로드하여 서빙 |
| 아키텍처 | 단일 프로세스 | WebSocket 서버-클라이언트 분리 |

### 6.2 전체 파이프라인

```
[1. 데이터 수집]  trossen_ai_sim (teleop + recorder)
                      │
                      ▼  LeRobot v3.0 데이터셋 (parquet + mp4)
[2. 학습]         LeRobot PI0 학습 (PyTorch)
                      │
                      ▼  학습된 체크포인트
[3. 평가]         LeRobot이 gym_trossen_ai로 rollout 평가
                      │
                      ▼  성공률, 보상 메트릭
[4. 배포 (옵션)]  OpenPI 서버에 체크포인트 로드 → 실제 로봇 서빙
```

### 6.3 단계별 상세

**1단계: 데이터 수집 (현재 구현 중)**
- `trossen_ai_sim` 패키지의 teleop + sim + recorder 사용
- MuJoCo 시뮬레이션에서 조이스틱/키보드로 조작
- LeRobot v3.0 포맷(parquet + mp4)으로 데이터 저장

**2단계: 학습 (LeRobot)**
- LeRobot에 PI0 학습 코드가 이미 포함되어 있음
  - `lerobot/common/policies/pi0/` (모델 아키텍처, forward, select_action)
- 별도의 PI0 구현 불필요 — LeRobot CLI로 학습:
  ```bash
  uv run lerobot-train \
    --dataset.repo_id=user/sim_data \
    --policy.type=pi0
  ```

**3단계: 평가 (LeRobot + gym_trossen_ai)**
- LeRobot이 `gym.make("gym_trossen_ai/MobileAiTransferCube-v0")`로 환경 자동 탐색
- observation → 전처리 → 정책 추론 → action → env.step() 루프
- 성공률, 보상 등 메트릭 자동 집계:
  ```bash
  uv run lerobot-eval \
    --env.type=trossen_ai \
    --env.task=MobileAiTransferCube-v0 \
    --policy.path=outputs/train/pi0/
  ```

**4단계: 배포 (OpenPI, 선택사항)**
- 학습 파이프라인 완성 후, 실제 로봇 배포 시 사용
- 학습된 체크포인트를 GPU 서버에 올려 WebSocket으로 추론 서빙
- `gym_trossen_ai`를 OpenPI의 `Environment` 인터페이스로 감싸면 시뮬레이션 테스트도 가능

### 6.4 핵심 정리

- **지금 필요한 것**: LeRobot 파이프라인 (데이터 수집 → 학습 → 평가)
- **OpenPI는 나중**: 학습 완료 후 실제 로봇 배포 시 연동
- **두 번 검증 아님**: LeRobot으로 학습+평가, OpenPI는 배포용 서빙

## 7. Action Space (16D, 공통)

```
[0]      base linear velocity    m/s
[1]      base angular velocity   rad/s
[2:8]    left arm joints         rad (6 DOF)
[8]      left gripper            normalized [0, 1] (0=close, 1=open)
[9:15]   right arm joints        rad (6 DOF)
[15]     right gripper           normalized [0, 1] (0=close, 1=open)
```
