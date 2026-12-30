# Vendor 레포 참고 리팩토링 노트

Trossen Robotics 공식 레포 2개를 분석해서 현재 레포 개선 포인트를 정리한 문서.

**참고 레포:**
- `~/third-party/vendors/trossen_ai_isaac` — Isaac Sim + Isaac Lab 기반
- `~/third-party/vendors/trossen_arm_mujoco` — MuJoCo + dm_control 기반

---

## 개선 포인트

### 1. IK — EE Offset 검증 (우선순위: 높음 / 난이도: 낮음)

vendor `trossen_ai_isaac/scripts/controller.py`와 `trossen_arm_mujoco/src/controller.py` 모두 손목(wrist)에서 실제 EE까지 **0.1055m X-axis offset**을 명시적으로 정의한다.

```python
# vendor trossen_ai_isaac
EE_OFFSET = [0.1055, 0.0, 0.0]
```

```xml
<!-- vendor trossen_arm_mujoco: wxai_base.xml -->
<site name="ee_site" pos="0.156 0 0" />
```

현재 레포 `packages/trossen_ai_sim/src/trossen_ai_sim/core/ik.py`는 Pinocchio가 URDF의 최종 링크를 그대로 EE로 사용한다. `assets/urdf/wxai_base.urdf`에 EE offset이 제대로 반영돼 있는지 확인 필요.

**확인 방법:**
```bash
grep -i "ee\|end.effector\|site" assets/urdf/wxai_base.urdf
```

---

### 2. IK — Singularity Fallback 추가 (우선순위: 높음 / 난이도: 낮음)

vendor `trossen_arm_mujoco/src/controller.py`는 singular matrix 감지 시 damping을 10배 올려서 fallback한다.

```python
# vendor 구현
try:
    J_pinv = J.T @ np.linalg.inv(J @ J.T + damping**2 * np.eye(6))
except np.linalg.LinAlgError:
    J_pinv = J.T @ np.linalg.inv(J @ J.T + (damping * 10)**2 * np.eye(6))
```

현재 `ik.py`의 `_solve_dls()`에는 이 처리가 없어서 특이 자세(singularity)에서 수치 발산 가능성이 있다.

**수정 위치:** `packages/trossen_ai_sim/src/trossen_ai_sim/core/ik.py` — `_solve_dls()` 메서드

---

### 3. Scripted Policy 구현 (우선순위: 중간 / 난이도: 중간)

vendor `trossen_arm_mujoco/scripted_policy.py`는 waypoint 기반 스크립트 정책으로 사람 없이 데이터를 자동 수집할 수 있다.

```python
# vendor 방식: waypoint 리스트로 EE 궤적 정의
left_trajectory = [
    {"t": 0,   "xyz": [...], "quat": [...], "gripper": 0.044},  # 초기 자세
    {"t": 100, "xyz": [...], "quat": [...], "gripper": 0.044},  # 접근
    {"t": 400, "xyz": [...], "quat": [...], "gripper": 0.000},  # 파지
    ...
]
# waypoint 사이는 선형 보간
```

**장점:**
- 사람이 없어도 대량 데이터 수집 가능
- Gaussian noise injection으로 데이터 다양성 확보
- 재현 가능한 기준 궤적으로 환경/IK 검증 가능

**구현 위치 제안:** `packages/trossen_ai_sim/src/trossen_ai_sim/teleop/scripted_policy.py`

---

### 4. Two-Phase Recording (우선순위: 중간 / 난이도: 높음)

vendor `trossen_arm_mujoco`의 데이터 수집 파이프라인은 2단계로 분리된다.

```
Phase 1: ee_sim_env.py
  - mocap body로 EE를 직접 제어 (자유롭고 자연스러운 조작)
  - joint position만 기록 (이미지 저장 안 함)

Phase 2: sim_env.py
  - 기록된 joint positions를 그대로 replay
  - mocap body 없이 깨끗한 이미지 렌더링 후 저장
```

**이 방식의 이점:** Phase 1에서 mocap body가 카메라에 찍혀서 이미지에 아티팩트가 생기는 문제를 Phase 2에서 깨끗하게 재렌더링해서 해결한다.

현재 레포는 teleop → record를 단일 루프로 처리하는데, teleop 조작 중 뷰포트에 표시되는 컨트롤 오버레이가 녹화 이미지에 포함될 수 있다.

**도입 여부:** OpenCV 뷰포트는 `cv2.imshow()`용이고 `render_cameras()`와 별개이므로 현재도 이 문제는 없음. 도입 필요성 낮음.

---

### 5. Reward 함수 강화 (우선순위: 중간 / 난이도: 중간)

vendor `trossen_arm_mujoco/ee_sim_env.py`의 reward 함수:

```python
def get_reward(self):
    # 1. 그리퍼가 물체에 접촉 중인가? (+1)
    # 2. 물체가 공중에 있는가? (테이블 미접촉) (+1)
    # 3. 물체가 목표 위치에 있는가? (+2)
    # max reward = 4
    ...
```

현재 `gym_trossen_ai/tasks/sim_stationary.py`의 reward는 dm_control task에 위임돼 있고 접촉 기반 세밀한 reward가 없다. Policy 학습 품질 향상을 위해 dense reward 도입 고려.

**수정 위치:** `packages/gym_trossen_ai/src/gym_trossen_ai/tasks/sim_stationary.py`, `sim_mobile.py`

---

### 6. configs/config.yaml 활용 (우선순위: 중간 / 난이도: 낮음)

현재 `configs/config.yaml`이 비어있고 모든 파라미터가 `argparse`로 스크립트마다 흩어져 있다. vendor `trossen_arm_mujoco/constants.py`처럼 task config를 중앙화하면 관리가 편하다.

```yaml
# configs/config.yaml 제안 구조
tasks:
  transfer_cube_stationary:
    episode_len: 600
    inject_noise: false
    cam_names: [top, bottom, left_wrist, right_wrist]
  transfer_cube_mobile:
    episode_len: 600
    inject_noise: false
    cam_names: [top, left_wrist, right_wrist]

recording:
  fps: 30
  video_codec: av1

training:
  policy: act
  batch_size: 8
  num_epochs: 100
```

---

### 7. Isaac Sim — Mobile AI 구현 (우선순위: 낮음 / 난이도: 높음)

`packages/trossen_ai_sim/src/trossen_ai_sim/sim/isaac_mobile.py`가 현재 비어있다. vendor `trossen_ai_isaac/assets/robots/mobile_ai/mobile_ai.usd`를 현재 레포 `assets/usd/`에 복사해서 `IsaacMobileAI` 클래스를 구현할 수 있다.

`isaac_stationary.py` 구현을 참고해서 DOF 매핑만 mobile AI에 맞게 확장하면 된다.

---

### 8. Gripper Coupling 검증 (우선순위: 낮음 / 난이도: 낮음)

vendor MJCF는 gripper 2개 joint를 equality constraint로 coupling한다.

```xml
<!-- vendor wxai_base.xml -->
<equality>
  <joint joint1="right_carriage_joint" joint2="left_carriage_joint" polycoef="0 1 0 0 0"/>
</equality>
```

현재 레포 `mujoco_mobile.py`와 `mujoco_stationary.py`는 gripper 단일 값을 2개로 mirroring해서 ctrl에 넣는다. 현재 MJCF에 equality constraint가 있는지, 없다면 두 방식 중 어느 쪽이 더 물리적으로 정확한지 확인 필요.

**확인 방법:**
```bash
grep -i "equality\|carriage" assets/mjcf/*.xml assets/tasks/*.xml
```

---

## 현재 레포가 이미 vendor보다 나은 부분

| 항목            | 현재 레포                             | vendor           |
| --------------- | ------------------------------------- | ---------------- |
| 데이터 포맷     | LeRobot (Parquet + MP4) — HF Hub 연동 | HDF5 (로컬 전용) |
| 플랫폼 지원     | MuJoCo + Isaac Sim 동시 지원          | 각각 별도 레포   |
| Gymnasium 연동  | 완성된 gym 환경 + LeRobot plugin      | 없음             |
| 두 플랫폼 통합  | Mobile + Stationary 단일 레포         | 분리             |
| Python 패키지화 | uv workspace, 설치 가능 패키지        | 스크립트 레벨    |

---

## 우선순위 요약표

| 우선순위 | 항목                         | 예상 작업량         |
| -------- | ---------------------------- | ------------------- |
| 높음     | IK singularity fallback 추가 | 10줄 이내           |
| 높음     | EE offset 검증 (URDF 확인)   | 확인만              |
| 중간     | Scripted policy 구현         | 1-2일               |
| 중간     | config.yaml 활용             | 반나절              |
| 중간     | Reward 함수 강화             | 반나절              |
| 낮음     | Two-phase recording          | 1-2일 (필요성 낮음) |
| 낮음     | Isaac Mobile AI 구현         | 1-2일               |
| 낮음     | Gripper coupling 검증        | 확인만              |
