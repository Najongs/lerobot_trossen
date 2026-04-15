# Mobile AI: Base Velocity Mapping & Platform Differences

이 문서는 다음 세 가지를 정리한다:
1. **Differential drive** — teleop action(v, w) ↔ MuJoCo ctrl(ω_L, ω_R) 변환
2. **Constants cleanup** — 리팩토링으로 제거된 상수 목록 및 이유
3. **Isaac Sim vs MuJoCo 차이** — dimension, DOF index, gripper 처리

---

## 1. Differential Drive (Mobile AI)

### 1.1 모델 개요

`assets/mjcf/mobile_ai.xml`의 Mobile AI는 **freejoint** 기반 베이스와 좌우 독립 구동 휠을 사용한다.

```
actuators (16 total):
  ctrl[0]    = left_wheel    (velocity, rad/s)
  ctrl[1]    = right_wheel   (velocity, rad/s)
  ctrl[2:8]  = left arm joints (position)
  ctrl[8]    = left gripper  (position)
  ctrl[9:15] = right arm joints (position)
  ctrl[15]   = right gripper (position)
```

컨트롤 레이아웃이 action 레이아웃과 **1:1** 일치하므로 별도의 MuJoCo ctrl 인덱스는 필요 없다. 예외는 ctrl[0:2] — action[0:2]는 `(v, w)` (선속도/각속도)이고, ctrl[0:2]는 `(ω_L, ω_R)` (바퀴 각속도) 이다.

### 1.2 휠 파라미터

| 파라미터             | 값      | 출처                                      |
| -------------------- | ------- | ----------------------------------------- |
| `WHEEL_RADIUS` (`R`) | 0.085 m | mobile_ai.xml `<geom class="wheel">` size |
| `WHEEL_TRACK` (`L`)  | 0.384 m | mobile_ai.xml 좌우 바퀴 Y축 오프셋 × 2    |

### 1.3 순운동학 (Action → ctrl)

unicycle (v, w) → 바퀴 각속도 (ω_L, ω_R):

```
ω_L = (v - w × L/2) / R
ω_R = (v + w × L/2) / R
```

구현: `sim/mujoco_mobile.py` `_action_to_ctrl()`

```python
omega_left  = (v_lin - v_ang * WHEEL_TRACK / 2.0) / WHEEL_RADIUS
omega_right = (v_lin + v_ang * WHEEL_TRACK / 2.0) / WHEEL_RADIUS
self._mj_ctrl[MB_IDX_BASE] = [omega_left, omega_right]
```

### 1.4 역운동학 (state → observation)

MuJoCo freejoint qvel[0:3] = world frame 선속도 (vx, vy, vz), qvel[3:6] = world frame 각속도.

world frame velocity → body frame (v, w):

```
theta = yaw from qpos[3:7] (quaternion)
v = vx·cos(θ) + vy·sin(θ)
w = wz
```

구현: `sim/mujoco_mobile.py` `_state_to_obs()`, `core/base_kinematics.py` `world_to_body()`

```python
vx, vy = self._data.qvel[0], self._data.qvel[1]
wz     = self._data.qvel[5]
qw, qx, qy, qz = self._data.qpos[3:7]
theta = quat_to_yaw(qw, qx, qy, qz)
v, w  = world_to_body(vx, vy, wz, theta)
self._observation[MB_IDX_BASE] = [v, w]
```

### 1.5 Yaw 추출

MuJoCo freejoint는 quaternion을 `(qw, qx, qy, qz)` 순서로 qpos[3:7]에 저장한다.

```python
def quat_to_yaw(qw, qx, qy, qz):
    return math.atan2(2.0*(qw*qz + qx*qy), 1.0 - 2.0*(qy*qy + qz*qz))
```

구현: `core/base_kinematics.py`

### 1.6 Freejoint qpos 레이아웃 (Mobile AI, 33-D)

| 인덱스  | 내용                                  |
| ------- | ------------------------------------- |
| [0:3]   | freejoint 위치 (x, y, z)              |
| [3:7]   | freejoint 자세 (qw, qx, qy, qz)       |
| [7]     | left_wheel (rad)                      |
| [8]     | right_wheel (rad)                     |
| [9:17]  | casters (4 swivel + 4 wheel joints)   |
| [17:23] | left arm joints 0~5                   |
| [23]    | left gripper right_carriage           |
| [24]    | left gripper left_carriage (IK 타겟)  |
| [25:31] | right arm joints 0~5                  |
| [31]    | right gripper right_carriage          |
| [32]    | right gripper left_carriage (IK 타겟) |

관련 상수:

```python
MB_MUJOCO_QPOS_LEFT_ARM   = slice(17, 23)
MB_MUJOCO_QPOS_LEFT_GRIP  = 24
MB_MUJOCO_QPOS_RIGHT_ARM  = slice(25, 31)
MB_MUJOCO_QPOS_RIGHT_GRIP = 32
MB_MUJOCO_QPOS_LEFT_FULL  = slice(17, 25)   # IK solver (arm 6 + gripper carriages 2)
MB_MUJOCO_QPOS_RIGHT_FULL = slice(25, 33)
```

---

## 2. Constants Cleanup

모델 파일(`mobile_ai.xml`, `stationary_ai.xml`) 업데이트 후 ctrl 레이아웃이 action 레이아웃과 1:1 일치하게 됨. 그 결과 아래 상수들이 제거되었다.

### 2.1 제거된 상수

| 제거된 상수            | 이유                                                                                                      |
| ---------------------- | --------------------------------------------------------------------------------------------------------- |
| `MUJOCO_DIM` (=19)     | 구 모델의 ctrl 차원 (vx,vy,wz + arm×2 gripper). 신 모델은 `MB_ACTION_DIM=16`과 동일                       |
| `BASE_MUJOCO_DIM` (=3) | world frame 베이스 3D (vx,vy,wz). 신 모델은 바퀴 2D → `MB_BASE_ACTION_DIM=2`                              |
| `ISAAC_DIM`            | Isaac Sim에서만 쓰던 별도 차원. 신 모델에서 MuJoCo dim == action dim                                      |
| `BASE_ISAAC_DIM`       | 동일 이유                                                                                                 |
| `MJ_IDX_BASE`          | `MB_IDX_BASE`와 동일 슬라이스 → alias 제거, `MB_IDX_BASE` 단일화                                          |
| `MJ_IDX_LEFT_ARM`      | `MB_IDX_LEFT_ARM`과 동일                                                                                  |
| `MJ_IDX_LEFT_GRIP`     | `MB_IDX_LEFT_GRIP`과 동일                                                                                 |
| `MJ_IDX_RIGHT_ARM`     | `MB_IDX_RIGHT_ARM`과 동일                                                                                 |
| `MJ_IDX_RIGHT_GRIP`    | `MB_IDX_RIGHT_GRIP`과 동일                                                                                |
| `ST_MUJOCO_DIM` (=16)  | 구 stationary 모델의 ctrl 차원 (gripper 2개씩). 신 모델은 equality constraint로 `ST_ACTION_DIM=14`와 동일 |
| `ST_MJ_IDX_LEFT_ARM`   | `ST_IDX_LEFT_ARM`과 동일                                                                                  |
| `ST_MJ_IDX_LEFT_GRIP`  | `ST_IDX_LEFT_GRIP`과 동일                                                                                 |
| `ST_MJ_IDX_RIGHT_ARM`  | `ST_IDX_RIGHT_ARM`과 동일                                                                                 |
| `ST_MJ_IDX_RIGHT_GRIP` | `ST_IDX_RIGHT_GRIP`과 동일                                                                                |

### 2.2 정리 후 인덱스 상수

**Mobile AI** (`MB_` prefix):
```python
MB_IDX_BASE       = slice(0, 2)    # action/ctrl[0:2]
MB_IDX_LEFT_ARM   = slice(2, 8)    # action/ctrl[2:8]
MB_IDX_LEFT_GRIP  = 8              # action/ctrl[8]
MB_IDX_RIGHT_ARM  = slice(9, 15)   # action/ctrl[9:15]
MB_IDX_RIGHT_GRIP = 15             # action/ctrl[15]
```

**Stationary AI** (`ST_` prefix):
```python
ST_IDX_LEFT_ARM   = slice(0, 6)    # action/ctrl[0:6]
ST_IDX_LEFT_GRIP  = 6              # action/ctrl[6]
ST_IDX_RIGHT_ARM  = slice(7, 13)   # action/ctrl[7:13]
ST_IDX_RIGHT_GRIP = 13             # action/ctrl[13]
```

---

## 3. Isaac Sim vs MuJoCo 차이

### 3.1 Dimension 비교

| 항목                       | Mobile AI (MuJoCo)                     | Stationary AI (MuJoCo)   | Stationary AI (Isaac)          |
| -------------------------- | -------------------------------------- | ------------------------ | ------------------------------ |
| Action dim                 | 16                                     | 14                       | 14                             |
| Ctrl dim                   | **16** (wheel vel×2 + arm×12 + grip×2) | **14** (arm×12 + grip×2) | **16** (DOF targets, grip 4개) |
| Gripper actuators per side | 1 (equality constraint)                | 1 (equality constraint)  | 2 (left/right carriage 각각)   |

### 3.2 Stationary AI DOF 순서

MuJoCo는 sequential 순서, Isaac Sim은 interleaved 순서를 사용한다.

**MuJoCo qpos / action (sequential)**:
```
[L0, L1, L2, L3, L4, L5, L_grip, R0, R1, R2, R3, R4, R5, R_grip]
  0   1   2   3   4   5     6     7   8   9  10  11  12    13
```

**Isaac DOF (interleaved)**:
```
[L0, R0, L1, R1, L2, R2, L3, R3, L4, R4, L5, R5, L_grip_L, L_grip_R, R_grip_L, R_grip_R]
  0   1   2   3   4   5   6   7   8   9  10  11      12          13        14        15
```

**변환 인덱스** (Isaac → sequential teleop qpos):
```python
ST_ISAAC_QPOS_SEQUENTIAL = [0, 2, 4, 6, 8, 10, 12, 13, 1, 3, 5, 7, 9, 11, 14, 15]
```

**Isaac 슬라이스 인덱스**:
```python
ST_ISAAC_QPOS_LEFT_ARM     = [0, 2, 4, 6, 8, 10]
ST_ISAAC_QPOS_RIGHT_ARM    = [1, 3, 5, 7, 9, 11]
ST_ISAAC_QPOS_LEFT_GRIP_L  = 12
ST_ISAAC_QPOS_LEFT_GRIP_R  = 13
ST_ISAAC_QPOS_RIGHT_GRIP_L = 14
ST_ISAAC_QPOS_RIGHT_GRIP_R = 15
```

### 3.3 Gripper 처리 차이

| 항목         | MuJoCo                                                               | Isaac Sim                              |
| ------------ | -------------------------------------------------------------------- | -------------------------------------- |
| 구동 방식    | equality constraint로 left/right carriage 연결 → actuator 1개로 제어 | 각 carriage 독립 DOF → 2개 target 필요 |
| gripper 범위 | 0.005~0.040 m (`GRIPPER_CLOSE`, `GRIPPER_OPEN`)                      | 0.022~0.044 m (USD 기준, 확인 필요)    |
| observation  | 정규화 [0, 1] (0=close, 1=open)                                      | 동일 정규화 예정                       |

### 3.4 Mobile AI — Isaac Sim 지원 현황

Mobile AI의 Isaac Sim 래퍼는 아직 구현되지 않았다. freejoint 기반 베이스와 differential drive 변환이 Isaac Sim에서는 별도의 접근법(예: articulation root의 velocity target)이 필요하다.

---

## 4. 히스토리

| 날짜    | 변경 내용                                                                                                     |
| ------- | ------------------------------------------------------------------------------------------------------------- |
| 2025-02 | 구 C++ mobile-aloha 구현: virtual slide/hinge 조인트 + world frame velocity 변환, diagonal movement 버그 수정 |
| 2026-04 | Python 재구현: freejoint 모델, differential drive, ctrl==action 1:1 레이아웃으로 MJ_IDX_* 별도 상수 제거      |
