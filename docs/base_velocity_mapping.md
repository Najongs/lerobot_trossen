# Base Velocity Mapping: Teleop → MuJoCo

## Overview

키보드 텔레옵에서 입력된 base velocity (linear, angular)가 MuJoCo 시뮬레이션의 world frame velocity (vx, vy, wz)로 변환되는 파이프라인을 정리한다.

## Velocity Mapping Pipeline

```
key_teleop ──→ sub_base_command() ──→ update() (smoothing) ──→ publish_action()
                                                                      │
                                                                      ▼
MuJoCo ctrl[] ←── write() ←── unwrap_action() ←── subscribe_action()
```

### 1. Keyboard Input → `key_vel` Topic

- Topic: `key_vel` (`geometry_msgs/Twist`)
- `msg->linear.x`: forward/backward velocity
- `msg->angular.z`: rotation velocity

### 2. Teleop Processing: `sub_base_command()`

> `mobile_aloha_teleop.cpp`

```cpp
v_base_cmd_raw_(0) = msg->linear.x / 0.8 * lin_scale;  // forward
v_base_cmd_raw_(1) = msg->angular.z * ang_scale;        // rotation
```

### 3. Exponential Smoothing: `update()`

> `mobile_aloha_teleop.cpp`

```cpp
v_base_des_ = alpha * v_base_cmd_raw_ + (1 - alpha) * v_base_des_;
```

- `base_cmd_alpha_ = 0.1`

### 4. Action Publishing: `publish_action()`

> `mobile_aloha_teleop.cpp`

- Topic: `mobile_aloha/action` (`sensor_msgs/JointState`)

| Index | Value |
|-------|-------|
| `position[0]` | linear velocity (base frame) |
| `position[1]` | angular velocity (base frame) |
| `position[2-8]` | left arm (6 joints) + gripper |
| `position[9-15]` | right arm (6 joints) + gripper |

### 5. MuJoCo Action Subscription: `subscribe_action()`

> `mobile_aloha_mujoco.cpp`

```cpp
action_[i] = msg->position[i];  // 16-dim
```

### 6. Frame Transformation: `unwrap_action()`

> `mobile_aloha_mujoco.cpp`

Base frame (linear, angular) → World frame (vx, vy, wz) 변환.

```cpp
mj_action_[0] = action_[0] * cos(theta_base_mes_);  // vx_world
mj_action_[1] = action_[0] * sin(theta_base_mes_);  // vy_world
mj_action_[2] = action_[1];                          // wz
```

- `theta_base_mes_`: MuJoCo에서 읽어온 실제 base yaw (`d_->qpos[2]`)

### 7. MuJoCo Control: `write()`

> `mobile_aloha_mujoco.cpp`

```cpp
d_->ctrl[i] = mj_action_[i];  // 19-dim
```

### 8. MuJoCo Actuators

```xml
<joint name="mobile_base/linvel_x" type="slide" axis="1 0 0"/>
<joint name="mobile_base/linvel_y" type="slide" axis="0 1 0"/>
<joint name="mobile_base/angvel_z" type="hinge" axis="0 0 1"/>
```

- Velocity actuators with `kv="80"`, `ctrlrange="-10 10"`

## Observation 역변환: `wrap_observation()`

World frame velocity → Base frame velocity 복원.

```cpp
obs_[0] = mj_obs_[0] * cos(theta_base_mes_) + mj_obs_[1] * sin(theta_base_mes_);
obs_[1] = mj_obs_[2];  // angular velocity는 frame 무관
```

- `mj_obs_[0]` = `d_->qvel[0]` (world vx)
- `mj_obs_[1]` = `d_->qvel[1]` (world vy)
- `mj_obs_[2]` = `d_->qvel[2]` (wz)

## Dimension Summary

| Space | Dim | Base | Left Arm | Left Gripper | Right Arm | Right Gripper |
|-------|-----|------|----------|--------------|-----------|---------------|
| Action | 16 | 2 (v, w) | 6 | 1 | 6 | 1 |
| MuJoCo | 19 | 3 (vx, vy, wz) | 6 | 2 | 6 | 2 |

## Bugfix Log

### Diagonal Movement Bug (2025-02)

**증상**: linear velocity만 명령했는데 대각 방향으로 이동.

**원인**: `unwrap_action()`에서 `theta_base_des_`를 자체 적분하여 world frame 변환에 사용.

```cpp
// before (bug)
theta_base_des_ += action_[1] * dt_;
mj_action_[0] = action_[0] * cos(theta_base_des_);
mj_action_[1] = action_[0] * sin(theta_base_des_);
```

자체 적분한 `theta_base_des_`가 MuJoCo의 실제 base yaw와 drift가 발생하면서 `sin(theta)` 성분이 생겨 y방향 velocity가 추가됨.

**수정**: MuJoCo에서 읽어온 실제 yaw(`theta_base_mes_ = d_->qpos[2]`)를 사용.

```cpp
// after (fix)
mj_action_[0] = action_[0] * cos(theta_base_mes_);
mj_action_[1] = action_[0] * sin(theta_base_mes_);
```

동시에 `wrap_observation()`도 수정:

```cpp
// before (bug) - asin은 [-1,1] 범위 제한, 역변환 공식도 틀림
obs_[0] = mj_obs_[0] * asin(theta_base_mes_);

// after (fix) - rotation matrix 역변환 (R^T * v_world = v_base)
obs_[0] = mj_obs_[0] * cos(theta_base_mes_) + mj_obs_[1] * sin(theta_base_mes_);
```
