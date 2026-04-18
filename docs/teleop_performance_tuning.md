# Teleop 성능 튜닝 가이드

Python MuJoCo 텔레옵 시뮬레이션의 real-time 성능 최적화 과정을 정리한 문서.

## 시스템 구성

| 항목             | Mobile AI               | Stationary AI                 |
| ---------------- | ----------------------- | ----------------------------- |
| Physics timestep | 0.002s (500 Hz)         | 0.002s (500 Hz)               |
| Camera FPS       | 30 Hz                   | 30 Hz                         |
| Camera 해상도    | 480×640                 | 480×640                       |
| Camera 수        | 3대                     | 4대                           |
| Scene 복잡도     | 낮음 (ground plane)     | 높음 (33 mesh geoms)          |
| 뷰어             | FREE mode (base follow) | FIXED mode (teleoperator_pov) |

## 문제: Stationary AI 시뮬레이션이 ~1/3 real-time 속도

### 증상

MuJoCo viewer의 Time 표시와 wall clock 사이에 큰 차이 발생.
Mobile AI는 문제없이 real-time 동작하는 반면, Stationary AI는 sim time이 wall clock의 약 1/3 속도로 진행.

### 프로파일링

`time.perf_counter()`로 각 구간 소요시간을 측정한 결과:

```
[Profile] step=2000 sim=4.00s wall=11.96s ratio=0.33x
  teleop:  4740.4ms (39.6%)    ← Pinocchio IK × 2, 매 step 호출
  physics: 423.4ms (3.5%)      ← OK
  viewer:  456.4ms (3.8%)      ← OK (60 Hz로 이미 줄인 상태)
  camera:  5622.3ms (47.0%)    ← 4개 카메라 480×640 렌더링
  opencv:  703.4ms (5.9%)      ← OK
```

**병목 2가지**:
1. **camera 렌더링 (47%)**: `render_cameras()` 4개 카메라, 평균 48ms/회 × 30Hz = 1440ms/s
2. **teleop IK (40%)**: `teleop.update()` Pinocchio IK 2회, 평균 2.5ms/회 × 500Hz = 1250ms/s

### 원인 분석

**Camera 렌더링이 느린 이유**:
- Stationary AI scene에 33개 mesh geom (aluminum extrusion frame, d405 카메라 등)
- Mobile AI scene은 ground plane만 있어서 렌더링이 가벼움
- 4개 카메라 × `update_scene()` + `render()` = 48ms/회

**Teleop이 느린 이유**:
- `ArmIK.update()`가 Pinocchio FK + Jacobian + DLS solve를 수행 (2회: left + right)
- 매 physics step (500Hz)마다 호출하면 2.5ms × 500 = 1250ms/s 소모
- pygame `event.get()` + `key.get_pressed()` + `display.flip()`도 매번 실행

## 적용한 최적화

### 1. viewer.sync() 빈도 줄이기 (500 Hz → 60 Hz)

`viewer.sync()`는 GPU에 scene을 전송하는 비용이 있음. Heavy scene에서는 매 step 호출이 부담.

```python
# Before: 매 physics step마다 (500 Hz)
viewer.sync()

# After: 60 Hz에서만
viewer_fps = 60
viewer_interval = max(1, round(1.0 / (viewer_fps * sim.dt)))  # = 8 steps
if step_count % viewer_interval == 0:
    viewer.sync()
```

**효과**: viewer 비용 500Hz → 60Hz (약 1/8로 감소)

### 2. Teleop(IK) 호출 빈도 줄이기 (500 Hz → 60 Hz)

IK solver는 60Hz에서도 충분히 부드러운 제어가 가능. 그 사이 physics step에서는 마지막 action을 그대로 재사용.

```python
# Before: 매 physics step마다 (500 Hz)
teleop.update(sim.qpos, sim.dt)

# After: 60 Hz에서만, dt를 interval만큼 누적
teleop_interval = viewer_interval  # = 8 steps
if step_count % teleop_interval == 0:
    teleop.update(sim.qpos, sim.dt * teleop_interval)
```

**효과**: teleop 비용 40% → ~9% (1250ms/s → 150ms/s)

### 3. Camera 렌더링은 30 Hz 유지

카메라 렌더링이 최대 병목(47%)이지만, 데이터 수집이 주 목적이므로 해상도/FPS를 줄일 수 없음.
실제 HW 카메라와 동일한 480×640, 30fps로 recording해야 학습 데이터 품질이 보장됨.

```python
cam_interval = max(1, round(1.0 / (CAMERA_FPS * sim.dt)))  # = 17 steps
if step_count % cam_interval == 0:
    images = sim.render_cameras()  # 풀 해상도
```

### 4. Shadow quality 낮추기

MJCF scene의 shadowmap 해상도를 낮춰서 렌더링 부하 감소.

```xml
<!-- Before -->
<quality shadowsize="8192"/>

<!-- After -->
<!-- <quality shadowsize="8192"/> -->
<quality shadowsize="2048"/>
```

## 최적화 후 결과

### 비용 분석 (1초당)

| 항목      | Before          | After          | 변화            |
| --------- | --------------- | -------------- | --------------- |
| teleop    | 1250ms (40%)    | ~150ms (9%)    | **-88%**        |
| physics   | 250ms (3.5%)    | 250ms (5%)     | 변화없음        |
| viewer    | 1000ms (→500Hz) | ~160ms (→60Hz) | **-84%**        |
| camera    | 1440ms (47%)    | 1440ms (66%)   | 변화없음 (유지) |
| opencv    | 180ms (6%)      | 180ms (8%)     | 변화없음        |
| **합계**  | **~3100ms/s**   | **~2180ms/s**  | **-30%**        |
| **ratio** | **0.33x**       | **~0.45x**     | 개선            |

### Real-time 한계

Camera 렌더링 (48ms/회 × 30Hz = 1440ms/s)이 전체의 66%를 차지.
이건 4개 카메라 × heavy scene의 구조적 한계로, 해상도/FPS를 유지하는 한 줄일 수 없음.

**결론**: 데이터 수집용으로는 sim time이 wall clock보다 느려도 recording된 데이터 자체는 정확함.
Sim time 기준으로 30fps가 보장되므로 학습 데이터 품질에는 영향 없음.

## 최종 루프 구조 (3-tier)

```
Physics loop (500 Hz)
├── mj_step()                           ← 매 step
├── Teleop + viewer.sync() (60 Hz)      ← 8 step마다
│   ├── teleop.update()                 ← IK solve
│   ├── viewer.set_texts()              ← overlay 텍스트
│   └── viewer.sync()                   ← GPU scene 전송
├── Camera + recording (30 Hz)          ← 17 step마다
│   ├── render_cameras()                ← 4개 카메라 렌더링
│   ├── show_camera_viewport()          ← OpenCV 2x2 grid 표시
│   └── recorder.add_frame()            ← LeRobot dataset 저장
└── Real-time sync                      ← sleep(sim_time - wall_time)
```

## MuJoCo viewer 텍스트 오버레이

`launch_passive`에서는 F2 info panel(C++ Simulate 앱 내부 기능)을 사용할 수 없음.
대신 `viewer.set_texts()` API로 커스텀 텍스트를 표시:

```python
texts = [(
    mujoco.mjtFont.mjFONT_NORMAL,
    mujoco.mjtGridPos.mjGRID_TOPLEFT,
    "Time", f"{sim.data.time:.1f}s",
)]
if recorder:
    texts.append((
        mujoco.mjtFont.mjFONT_NORMAL,
        mujoco.mjtGridPos.mjGRID_TOPRIGHT,      # 겹침 방지: 다른 위치 사용
        f"Episode {recorder.num_episodes}",
        f"{recorder.frame_count} frames",
    ))
viewer.set_texts(texts)
```

**주의**: 같은 `mjtGridPos`에 여러 항목을 넣으면 텍스트가 겹침. 항목별로 다른 위치(`TOPLEFT`, `TOPRIGHT` 등)를 사용해야 함.

## 시도했으나 채택하지 않은 방법

### viewer.sync()를 CAMERA_FPS(30Hz)로만 호출
뷰어 업데이트가 너무 드물어서 화면이 이상하게 보임. 최소 60Hz는 필요.

### 뷰포트용 저해상도 렌더러 분리
`mujoco.Renderer`를 240×320으로 하나 더 만들어서 뷰포트 표시용으로 사용.
Recording 안 할 때만 저해상도 사용. 효과가 제한적이고 코드 복잡도만 증가.

### viewer.sync()를 매 step(500Hz)마다 호출 (기본 패턴)
Mobile AI scene(가벼움)에서는 동작하지만, Stationary AI scene(heavy)에서는 sync 비용만으로 real-time 불가.

## 관련 파일

| 파일                                       | 역할                                   |
| ------------------------------------------ | -------------------------------------- |
| `scripts/teleop_mujoco_stationary.py`      | Stationary AI teleop 메인 스크립트     |
| `scripts/teleop_mujoco_mobile.py`          | Mobile AI teleop 메인 스크립트         |
| `packages/.../sim/mujoco_stationary.py`    | MuJoCoStationaryAI (render_cameras 등) |
| `packages/.../teleop/teleop_stationary.py` | StationaryTeleopController (IK 제어)   |
| `packages/.../core/ik.py`                  | ArmIK (Pinocchio DLS IK solver)        |
| `assets/mjcf/stationary_ai/scene.xml`      | Scene 설정 (shadowsize 등)             |
