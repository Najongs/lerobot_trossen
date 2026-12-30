# Camera Rendering Troubleshooting

MuJoCo 시뮬레이션의 카메라 렌더링 파이프라인 구축 과정에서 발생한 이슈와 해결 과정을 정리한 문서.

## 시스템 구성

- **카메라 3대**: `top_cam`, `cam_left_wrist`, `cam_right_wrist`
- **실제 센서 기준**: Intel RealSense D405 (FOV 87° x 58°)
- **렌더링 방식**: viewport 기반 캡처 (mjr_render + mjr_readPixels)
- **데이터 파이프라인**: MuJoCo → RGB buffer → ROS2 Image topic → LeRobot v3.0 dataset (MP4)

## 이슈 목록

### 1. Offscreen 렌더링 성능 문제

**증상**: 시뮬레이션이 극심하게 버벅임

**원인**: `mjr_setBuffer(mjFB_OFFSCREEN)`으로 전환하여 3대의 카메라를 offscreen framebuffer에 렌더링하면, 매 프레임마다 buffer 전환 + 3회 offscreen render가 GPU에 과부하를 줌.

**시도한 해결책**:
| 방법 | 결과 |
|------|------|
| 1920x1080 offscreen | 극심한 lag |
| 프레임 스킵 (매 2프레임마다 캡처) | 동일한 lag |
| 라운드 로빈 (프레임당 1대씩) | 3대 동시 캡처 불가 → 학습 데이터 동기화 깨짐 |
| 640x360 offscreen | 여전히 lag + 녹화 파일 재생 불가 |
| offscreen-only (viewport 표시 없음) | lag + 녹화 실패 |

**최종 해결**: Offscreen 방식을 포기하고 **viewport 기반 캡처**로 전환. viewport에 직접 렌더링한 뒤 `mjr_readPixels`로 픽셀을 읽는 방식이 가장 안정적.

**참고**: Python(`dm_control`)의 `physics.render()`는 내부적으로 headless offscreen 렌더링을 사용하며, C++ MuJoCo simulate 앱의 offscreen과는 다른 경로를 탐. Python에서는 화질 문제가 없었던 이유.

---

### 2. 카메라 화면 클리핑 (Dead Zone)

**증상**: 카메라 영상에서 테이블 하단부가 잘려서 그 뒤의 scene(바닥 등)이 보임. 마치 물체를 관통하는 것처럼 보이는 현상.

**원인**: `trossen_mobile_ai_scene.xml`의 near clipping plane 설정:
```xml
<map znear="0.1"/>  <!-- 카메라로부터 10cm 이내의 물체를 렌더링하지 않음 -->
```
Wrist 카메라는 그리퍼/테이블로부터 10cm 이내에 위치하므로, 가까운 물체가 클리핑됨.

**해결**:
```xml
<map znear="0.001"/>  <!-- 1mm로 축소 → 사실상 모든 가까운 물체 렌더링 -->
```

---

### 3. 카메라 FOV(화각) 불일치

**증상**: 렌더링 해상도를 변경하면 화각이 달라지거나 화면이 비정상적으로 잘림.

**원인**: Pinhole 카메라 파라미터(`resolution`, `focal`, `sensorsize`)는 특정 해상도에 종속적. 렌더링 해상도가 카메라 XML의 `resolution`과 다르면 FOV가 의도와 달라짐.

```xml
<!-- 해상도 종속적 (1920x1080에서만 정확) -->
<camera resolution="1920 1080" focal="1.93e-3 1.93e-3" sensorsize="0.0037 0.0021"/>
```

**해결**: 해상도에 독립적인 `fovy` 파라미터 사용:
```xml
<!-- 어떤 해상도에서든 동일한 수직 FOV 58도 (D405 스펙 기준) -->
<camera fovy="58"/>
```

`fovy="58"`은 Intel RealSense D405의 실제 수직 FOV(87° x **58°**)에 기반한 값.

---

### 4. 녹화 파일 재생 불가

**증상**: 녹화된 MP4 파일이 재생되지 않음.

**원인**: LeRobot의 ffmpeg 인코딩(`yuv420p`)은 **짝수 해상도**를 요구함. 홀수 width 또는 height가 들어가면 인코딩 실패.

**해결**: 항상 16:9 비율의 짝수 해상도를 사용 (예: 480x270, 640x360).

---

### 5. Viewport 크기 vs 녹화 품질 트레이드오프

**문제**: Viewport 기반 캡처에서는 viewport 크기 = 캡처 해상도. viewport를 키우면 시뮬레이션 화면을 많이 가리고, 줄이면 녹화 품질이 떨어짐.

**해상도별 비교**:
| 해상도 | 픽셀 수 | viewport 차지 | 녹화 품질 | 성능 |
|--------|---------|---------------|-----------|------|
| 320x180 | 57.6K | 작음 | 낮음 | 좋음 |
| 480x270 | 129.6K | 적당 | 보통 | 좋음 |
| 640x360 | 230.4K | 큼 | 양호 | 좋음 |
| 1920x1080 | 2,073.6K | 불가 | 최고 | offscreen 필요 |

**현재 설정**: 320x180 (viewport 기반)

---

### 6. Ctrl+C 시 ffmpeg 인코딩 실패

**증상**: 녹화 중 Ctrl+C로 종료하면 ffmpeg가 `Immediate exit requested` 에러와 함께 MP4 인코딩에 실패. 녹화된 영상 파일이 손상됨.

**원인**: Python의 `subprocess.run()`으로 실행한 ffmpeg 자식 프로세스가 부모와 동일한 프로세스 그룹에 속하므로, Ctrl+C의 SIGINT가 ffmpeg에도 전파됨. ffmpeg가 MP4 trailer(moov atom)를 쓰기 전에 중단되면 파일이 손상됨.

**해결**:
```python
# 인코딩 중 SIGINT 무시 → ffmpeg가 정상 완료될 때까지 보호
prev_handler = signal.signal(signal.SIGINT, signal.SIG_IGN)
try:
    result = subprocess.run(cmd, capture_output=True, text=True)
finally:
    signal.signal(signal.SIGINT, prev_handler)
```

추가로 signal handler에 `stopping` 플래그를 두어 인코딩 중 반복 Ctrl+C를 무시하도록 처리.

**관련 이슈**: rclpy executor가 이미 큐에 넣어둔 타이머 콜백이 `save_episode()` 이후에 실행되면서 cleanup된 `_tmp_dirs`에 접근하여 `KeyError` 발생. `_record_frame()`에 `not self.writer._tmp_dirs` guard 추가로 대응.

### 7. `std::atomic<bool>`과 `std::vector::resize()` 빌드 에러

**증상**: `CameraImageBuffer` 구조체에 `std::atomic<bool> ready`를 멤버로 두고, `std::vector<CameraImageBuffer>::resize()`를 호출하면 컴파일 에러 발생.

**원인**: `std::atomic`은 copy/move가 불가능한 타입. `std::vector::resize()`는 내부적으로 요소를 move하므로, atomic 멤버가 있는 구조체를 담은 vector에서 `resize()`를 호출할 수 없음.

**해결**: `std::atomic<bool>`을 일반 `bool`로 변경하고, 이미 존재하는 `camera_image_mtx_` mutex로 보호. `ready` 접근은 항상 lock guard 안에서만 수행.

```cpp
// Before (빌드 에러)
struct CameraImageBuffer {
  std::atomic<bool> ready{false};  // ← non-copyable, non-movable
};

// After (해결)
struct CameraImageBuffer {
  bool ready = false;  // camera_image_mtx_로 보호
};
```

---

## 현재 아키텍처

### 스레드 구조

```
Main thread    → sim->RenderLoop() → Render() → 카메라 렌더링 + mjr_readPixels (OpenGL context 소유)
Physics thread → physicsLoop() → mj_step() → controlCallback → write()/read()
ROS thread     → spinnerLoop() → spin_some, publish_observation, publishCameraImages (50Hz)
```

> **핵심 제약**: `mjr_render()`/`mjr_readPixels()`는 OpenGL context가 있는 메인 렌더 스레드에서만 호출 가능. ROS spinner는 별도 스레드이므로, **렌더 스레드에서 픽셀 캡처 → 공유 버퍼(mutex) → ROS 스레드에서 publish** 패턴 사용.

### 렌더링 파이프라인 (simulate.cc)
```
매 프레임:
  1. mjr_render(main_viewport)     ← 메인 시뮬레이션 화면
  2. for each camera (3대):
     a. mjv_updateScene(camera_i)  ← 카메라 시점으로 scene 업데이트
     b. mjr_render(viewport_i)     ← 작은 viewport에 렌더링
     c. mjr_readPixels(buffer_i)   ← 픽셀 읽기 → ROS publish용 버퍼 (row flip 포함)
  3. mjv_updateScene(main_cam)     ← 메인 카메라 시점 복원
```

### ROS2 토픽

| 토픽 | 메시지 타입 | 주파수 | 비고 |
|------|------------|--------|------|
| `mobile_aloha/observation` | `sensor_msgs/JointState` | 500Hz | 16D (base 2 + arms 12 + grippers 2) |
| `mobile_aloha/action` | `sensor_msgs/JointState` | 500Hz | 16D |
| `mobile_aloha/camera/top_cam` | `sensor_msgs/Image` | ~50Hz | 320x180, rgb8 |
| `mobile_aloha/camera/cam_left_wrist` | `sensor_msgs/Image` | ~50Hz | 320x180, rgb8 |
| `mobile_aloha/camera/cam_right_wrist` | `sensor_msgs/Image` | ~50Hz | 320x180, rgb8 |

### 관련 파일 및 설정

| 파일 | 역할 | 주요 설정 |
|------|------|-----------|
| `simulate.cc` | 렌더링 루프 | viewport 크기, 카메라 배치 |
| `mobile_aloha_mujoco.hpp` | 카메라 파라미터 | `camera_width_`, `camera_height_` |
| `mobile_aloha_mujoco.cpp` | 버퍼 초기화 | `InitCameraBuffers()` |
| `record_lerobot.py` | 녹화 스크립트 | `CAMERA_WIDTH`, `CAMERA_HEIGHT` |
| `trossen_mobile_ai_scene.xml` | Scene 설정 | `znear` |
| `trossen_mobile_ai.xml` | 카메라 정의 | `fovy` |

### 해상도 변경 시 수정 필요한 곳

1. `mobile_aloha_mujoco.hpp` → `camera_width_`, `camera_height_`
2. `simulate.cc` → `camera_width`, `camera_height` (로컬 변수)
3. `record_lerobot.py` → `CAMERA_WIDTH`, `CAMERA_HEIGHT`

> **주의**: 위 3곳의 해상도가 일치하지 않으면 이미지가 깨지거나 녹화가 실패함.

---

## 미해결 사항

- Offscreen 렌더링과 viewport 표시를 분리하는 방법 (고해상도 캡처 + 작은 viewport)이 현재 C++ MuJoCo simulate 앱에서는 성능/안정성 문제로 구현 불가
- 고해상도 녹화가 필요한 경우 Python `dm_control` 기반 headless 녹화를 별도로 사용하는 것을 권장
