# Isaac Sim 통합 가이드

## 1. 개요

MuJoCo 기반 텔레옵/데이터 수집 파이프라인과 동일한 인터페이스로 Isaac Sim 백엔드를 추가.
기존 `StationaryTeleopController`, `Recorder` 등을 **수정 없이 재사용**.

## 2. Isaac Sim 설치

### 2.1 uv를 통한 Isaac Sim 설치

Isaac Sim 5.1.0은 NVIDIA PyPI에서 pip 패키지로 제공됨.

```toml
# pyproject.toml
[project]
dependencies = [
    "isaacsim[all,extscache]==5.1.0",
]

[[tool.uv.index]]
name = "nvidia"
url = "https://pypi.nvidia.com"
explicit = true

[tool.uv.sources]
isaacsim = { index = "nvidia" }
```

```bash
uv sync   # Isaac Sim + 모든 의존성 설치
```

### 2.2 설치 확인

```bash
uv run python -c "import isaacsim; print('OK')"
uv run isaacsim    # Isaac Sim GUI 실행
```

### 2.3 opencv-python-headless 충돌

Isaac Sim이 `opencv-python-headless`를 의존성으로 가져오는데,
이 패키지는 `cv2.imshow()`, `cv2.namedWindow()` 등 GUI 함수가 없음.

**해결**: pyproject.toml에 override 추가:

```toml
[tool.uv]
override-dependencies = [
    "opencv-python-headless ; sys_platform == 'never'",
]
```

`uv sync` 후에도 `cv2`가 깨진 경우 (namespace package로 로드됨):

```bash
uv pip install --force-reinstall opencv-python
```

## 3. Isaac Lab 관련 (참고)

### 3.1 Isaac Lab이란

Isaac Lab은 Isaac Sim 위에 구축된 RL/로봇학습 프레임워크.
`isaaclab.app.AppLauncher`, `isaaclab.envs`, `isaaclab_tasks` 등 제공.

### 3.2 설치 가능 여부

NVIDIA PyPI에서 pip 패키지로 제공:

```toml
"isaaclab[all]==2.3.2.post1"
```

**그러나** pip 패키지 구조에 문제가 있음:
- pip 설치 시 `isaaclab/__init__.py`는 bootstrap 코드만 포함
- 실제 소스 (`isaaclab.envs` 등)는 `isaaclab/source/` 내부에 번들되지만 Python path에 등록 안 됨
- `isaaclab_tasks`, `isaaclab_assets` 등은 별도 PyPI 패키지가 아님 (소스 내부에만 존재)
- `.pth` 파일이나 `__path__` 패치로 우회 가능하나 `uv sync` 때마다 덮어써짐

### 3.3 현재 결론

**Isaac Lab은 사용하지 않음.** 이유:
- 텔레옵 + 데이터 수집 파이프라인에 Isaac Lab이 필요 없음
- `trossen_ai_isaac/scripts/controller.py`는 순수 Isaac Sim API만 사용
- Isaac Lab이 필요한 건 RL 학습 (`train.py`, `play.py`) 쪽이며 현재 스코프 아님
- pip 패키지 설치 구조 문제로 uv 환경에서 안정적 사용 어려움

필요 시 `pyproject.toml`에 주석 처리된 설정 활성화:

```toml
# "isaaclab[all]==2.3.2.post1",
# isaaclab = { index = "nvidia" }
```

## 4. Isaac Sim 래퍼 구현

### 4.1 아키텍처

MuJoCo 래퍼와 동일한 인터페이스를 Isaac Sim으로 구현:

```
StationaryTeleopController (공통, 수정 없음)
         │
         ▼ action (14-D)
┌─────────────────────┐     ┌──────────────────────┐
│  MuJoCoStationaryAI │     │ IsaacStationaryAI    │
│  (MuJoCo backend)   │     │  (Isaac Sim backend) │
├─────────────────────┤     ├──────────────────────┤
│ set_action(14-D)    │     │ set_action(14-D)     │
│ step()              │     │ step()               │
│ render_cameras()    │     │ render_cameras()     │
│ observation (14-D)  │     │ observation (14-D)   │
│ qpos (16-D)         │     │ qpos (16-D)          │
│ dt                  │     │ dt                   │
│ load_keyframe()     │     │ load_keyframe()      │
└─────────────────────┘     └──────────────────────┘
```

### 4.2 핵심 파일

| 파일                                                                 | 역할                  |
| -------------------------------------------------------------------- | --------------------- |
| `packages/trossen_ai_sim/src/trossen_ai_sim/sim/isaac_stationary.py` | Isaac Sim 래퍼        |
| `scripts/teleop_isaac.py`                                            | Isaac 텔레옵 스크립트 |
| `packages/trossen_ai_sim/src/trossen_ai_sim/core/constants.py`       | Isaac DOF 매핑 상수   |

### 4.3 Joint Index 매핑

Isaac Sim과 MuJoCo의 DOF 레이아웃이 다름:

```
MuJoCo (sequential):
  qpos[0:6]   = left arm
  qpos[6:8]   = left gripper (L, R)
  qpos[8:14]  = right arm
  qpos[14:16] = right gripper (L, R)

Isaac Sim (interleaved):
  DOF 0,2,4,6,8,10  = left arm
  DOF 1,3,5,7,9,11  = right arm
  DOF 12,13          = left gripper (L, R)
  DOF 14,15          = right gripper (L, R)
```

`ST_ISAAC_QPOS_SEQUENTIAL` 배열로 변환:

```python
ST_ISAAC_QPOS_SEQUENTIAL = [0, 2, 4, 6, 8, 10, 12, 13, 1, 3, 5, 7, 9, 11, 14, 15]
# isaac_dof[ST_ISAAC_QPOS_SEQUENTIAL] → teleop이 기대하는 16-D sequential layout
```

### 4.4 SimulationApp 제약

Isaac Sim은 **모든 isaacsim import 전에 SimulationApp을 생성**해야 함:

```python
# teleop 스크립트 맨 위
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

# 이후에 다른 import 가능
from trossen_ai_sim.sim.isaac_stationary import IsaacStationaryAI
```

`isaac_stationary.py`에서는 모듈 레벨 `isaacsim` import를 하지 않고,
`__init__` 내부에서 lazy import 수행.

## 5. 실행 방법

### 5.1 Isaac Sim 텔레옵 (Stationary AI)

```bash
uv run scripts/teleop_isaac.py
uv run scripts/teleop_isaac.py record.enabled=true
```

- Isaac Sim viewport에서 로봇 시각화
- 조이스틱으로 조작
- ESC로 종료

### 5.2 MuJoCo 텔레옵 (기존, 변경 없음)

```bash
uv run scripts/teleop_mujoco.py robot=stationary
uv run scripts/teleop_mujoco.py robot=stationary record.enabled=true
```

## 6. 알려진 이슈 / 경고

### 6.1 PhysX GPU 메모리 경고 (무시 가능)

```
PhysX error: The application needs to increase
PxGpuDynamicsMemoryConfig::foundLostAggregatePairsCapacity to 3413
```

GPU 물리 시뮬레이션의 메모리 버퍼 크기 관련. 텔레옵 동작에 실질적 영향 없음.

### 6.2 IMemoryBudgetManagerFactory 경고 (무시 가능)

```
Client gpu.foundation.plugin has acquired [...] 100 times
```

Isaac Sim 내부 캐싱 미최적화 경고. 동작에 영향 없음.

### 6.3 `AttributeError: 'RigidPrim' object has no attribute 'set_world_pose'`

**증상**: `set_object_pose()` 호출 시 크래시.

**원인**: `isaacsim.core.experimental.prims`는 GPU 병렬 시뮬레이션을 위한 **배치 API**. 오브젝트 하나도 `(N, dim)` shape 텐서로 다뤄야 하기 때문에 단수형 `set_world_pose`는 없고 복수형 `set_world_poses`만 존재.

**해결**: position `(1, 3)`, orientation `(1, 4)` shape으로 넘김.

```python
# Wrong
obj.set_world_pose(position=pos, orientation=quat)

# Correct
obj.set_world_poses(
    positions=pos.reshape(1, 3),
    orientations=quat.reshape(1, 4),  # [w, x, y, z]
)
```

`set_dof_positions`도 동일한 패턴 (`(1, N)` shape).

## 7. TODO

| #   | 작업                            | 상태                       |
| --- | ------------------------------- | -------------------------- |
| 1   | Isaac Sim Stationary AI 텔레옵  | ✅ 완료                     |
| 2   | Isaac Sim + LeRobot 의존성 통합 | ✅ 완료 (`lerobot==0.4.1`)  |
| 3   | Isaac Sim 카메라 렌더링         | ✅ 완료                     |
| 4   | Isaac Sim + LeRobot 데이터 수집 | ✅ 완료                     |
| 5   | Isaac Sim 오브젝트 랜덤화       | ✅ 완료 (`set_object_pose`) |
| 6   | Isaac Sim Mobile AI 래퍼        | 미구현                     |
| 7   | Gymnasium 환경 Isaac 백엔드     | 미구현                     |

## 8. LeRobot 의존성 통합

### 8.1 문제

Isaac Sim(`isaacsim==5.1.0`)과 LeRobot 최신 버전(`>=0.5.0`)은 같은 Python 환경에 설치 불가하다.

| 항목   | Isaac Sim 요구사항 | LeRobot ≥0.5.0 요구사항 |
| ------ | ------------------ | ----------------------- |
| Python | `==3.11.*`         | `>=3.12`                |
| numpy  | `==1.26.0`         | `>=2.0.0,<2.3.0`        |

초기에는 `lerobot_env/`를 별도 uv 프로젝트로 분리했으나, Isaac Sim teleop 시 LeRobot dataset recording이 불가능해 프로젝트 목적을 달성할 수 없었다.

### 8.2 해결책: LeRobot 0.4.1

LeRobot `0.4.1`은 Python 3.11 + numpy 1.26.0과 호환되는 마지막 버전이다. NVIDIA + HuggingFace의 Isaac Lab-Arena 및 LeIsaac(LightwheelAI) 공식 프로젝트 모두 이 조합을 사용한다.

`pyproject.toml` 변경 내용:

```toml
dependencies = [
    "lerobot==0.4.1",  # Isaac Sim numpy==1.26.0 호환 마지막 버전
    "isaacsim[all,extscache]==5.1.0",
    ...
]

[tool.uv]
override-dependencies = [
    "numpy==1.26.0",  # Isaac Sim 요구사항 명시적 고정
    ...
]
```

### 8.3 제약사항

- LeRobot을 업그레이드하려면 Isaac Sim도 numpy 2.x를 지원하는 버전으로 함께 업그레이드해야 한다.
- `lerobot_train` / `lerobot_eval` CLI는 0.4.1 기준 인터페이스를 사용한다. 최신 LeRobot 문서와 파라미터명이 다를 수 있다.

## 9. 참고 자료

- `~/third-party/vendors/trossen_ai_isaac/` — Trossen AI Isaac Sim/Lab repo
  - `scripts/controller.py` — Isaac Sim Articulation 기반 differential IK 컨트롤러
  - `scripts/stationary_ai_pick_place.py` — Isaac Sim 씬 설정 + 시뮬레이션 루프 예제
  - `assets/robots/stationary_ai/stationary_ai.usd` — USD 로봇 모델
- [Isaac Sim pip 설치 문서](https://docs.isaacsim.omniverse.nvidia.com)
- [Isaac Lab pip 설치 문서](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/isaaclab_pip_installation.html)
