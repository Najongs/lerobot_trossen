# ACT 학습 & 평가 실전 가이드 (Stationary AI)

이 문서는 Stationary AI 플랫폼에서 ACT 정책을 학습하고 평가한 실전 경험과 트러블슈팅을 정리한다.

## 환경

- **GPU**: RTX 3060 12GB (Desktop)
- **데이터셋**: `jwhong1209/trossen-stationary-ai-teleop` (HuggingFace Hub)
- **모델**: ACT (Action Chunking with Transformers, ~10M params)
- **프레임워크**: LeRobot v0.4.3

## 1. 사전 준비

### FFmpeg 설치 (필수)

LeRobot의 `torchcodec`이 데이터셋의 mp4 영상을 디코딩할 때 FFmpeg이 필요하다.
설치하지 않으면 아래 에러 발생:

```
RuntimeError: torchcodec needs a sufficiently recent FFmpeg to be installed.
```

```bash
sudo apt update && sudo apt install -y ffmpeg
```

### 데이터셋

HuggingFace Hub에 데이터셋이 올라가 있으면 `--dataset.repo_id`만 지정하면 자동 다운로드된다.
로컬에 미리 받아놓을 필요 없음.

```bash
# (선택) 로컬로 먼저 다운로드
python scripts/pull_dataset.py \
  --repo-id jwhong1209/trossen-stationary-ai-teleop \
  --root data/stationary_ai_teleop
```

## 2. 학습

### 학습 명령

```bash
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=act \
  --dataset.repo_id=jwhong1209/trossen-stationary-ai-teleop \
  --output_dir=outputs/act_stationary \
  --steps=100000
```

### 학습 시간 참고

| 스텝 수 | RTX 3060 12GB 예상 시간 | 용도 |
|---|---|---|
| 6,000 | ~1시간 | 파이프라인 검증용 |
| 100,000 | ~16시간 | 실제 학습 (권장 최소) |

- 속도: ~0.58초/스텝 (batch_size=8, 4 카메라)
- 6K 스텝에서 loss: 7.4 → 0.27

### GPU 모니터링

학습 중 다른 터미널에서:

```bash
watch -n 60 nvidia-smi
```

- 정상: GPU 사용률 99%, 온도 65~75°C
- GPU는 90°C 이상에서 자동 throttling, 과열 시 자체 차단 → 하드웨어 파손 걱정 없음
- 16시간 장시간 학습 가능

### 학습 진행률 확인

LeRobot은 퍼센트가 아닌 **스텝 단위**로 표시한다:

```
step:200 smpl:1600 ep:5 epch:0.13 loss:4.018 grads:24.54 lr:1.0e-05 ...
```

- `step:200` / 목표 스텝(100000) = 0.2% 진행
- `loss`가 점진적으로 감소하면 학습이 진행 중인 것

### 이어서 학습 (resume)

기존 체크포인트에서 이어서 학습 가능. 처음부터 다시 할 필요 없음:

```bash
uv run python -m lerobot.scripts.lerobot_train \
  --policy.type=act \
  --dataset.repo_id=jwhong1209/trossen-stationary-ai-teleop \
  --output_dir=outputs/act_stationary \
  --steps=100000 \
  --resume=true
```

## 3. 평가

### LeRobot EnvConfig 플러그인

LeRobot의 env factory는 `--env.type` → `package_name = f"gym_{type}"` → `gym.make(f"{package_name}/{task}")`로 환경을 생성한다.

`env.type=trossen_ai`를 사용하기 위해 `gym_trossen_ai/lerobot_plugin/` 패키지를 만들어 `EnvConfig` 서브클래스를 등록했다:

```
packages/gym_trossen_ai/src/gym_trossen_ai/lerobot_plugin/__init__.py
```

```python
@EnvConfig.register_subclass("trossen_ai")
@dataclass
class TrossenAiEnv(EnvConfig):
    task: str | None = "StationaryAiTransferCube-v0"
    ...
```

`--env.discover_packages_path`로 이 플러그인을 로드한다.

> **주의**: `discover_packages_path`는 반드시 **패키지**(디렉토리 + `__init__.py`)를 가리켜야 한다. 단일 `.py` 모듈 파일을 지정하면 `AttributeError: module has no attribute '__path__'` 에러 발생.

### 평가 명령

```bash
uv run python -m lerobot.scripts.lerobot_eval \
  --policy.path=outputs/act_stationary/checkpoints/last/pretrained_model \
  --env.discover_packages_path=gym_trossen_ai.lerobot_plugin \
  --env.type=trossen_ai \
  --env.task=StationaryAiTransferCube-v0 \
  --eval.n_episodes=10 \
  --eval.batch_size=1
```

### eval batch_size vs 학습 batch_size

| | 학습 batch_size | eval batch_size |
|---|---|---|
| **의미** | gradient 계산 시 데이터 샘플 수 | 동시 실행 시뮬레이션 환경 수 |
| **모델 결과에 영향** | O (학습 품질) | X (속도만 차이) |
| **권장값** | 8 | RTX 3060에서 1~2 |

eval batch_size가 크면 VRAM 부족으로 OOM 발생:

```
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.15 GiB.
```

`--eval.batch_size=1`로 줄이면 해결된다.

### 평가 결과 해석

```
avg_sum_reward: 0.0, avg_max_reward: 0.0, pc_success: 0.0%
```

- `pc_success`: 큐브 전달 성공률
- `avg_max_reward`: 에피소드 중 최대 reward 평균
  - 0: 그리퍼가 큐브에 접촉조차 못함
  - 1: 오른쪽 그리퍼가 큐브 접촉
  - 2: 큐브를 들어올림
  - 3: 왼쪽 그리퍼로 전달 시도
  - 4: 전달 성공

6K 스텝 학습에서 성공률 0%는 정상. 100K 스텝 이상 학습 후 재평가 필요.

### 평가 영상 확인

```bash
ls outputs/eval/<날짜>/<시간>_trossen_ai_act/videos/trossen_ai_0/
```

영상에서 확인할 것:
- 로봇 팔이 큐브 방향으로 움직이는지 (의미 있는 동작)
- 그리퍼가 open/close 하는지
- 아무 움직임 없으면 학습 부족

## 4. 트러블슈팅 기록

### `ModuleNotFoundError: No module named 'gym_gym_manipulator'`

**원인**: `--env.type=gym_manipulator` 사용 시 LeRobot이 `package_name = f"gym_{type}"` = `gym_gym_manipulator`로 잘못 매핑.

**해결**: `trossen_ai` EnvConfig 서브클래스를 등록하고 `--env.type=trossen_ai` 사용.
→ `package_name = gym_trossen_ai` (정확)

### `AttributeError: module has no attribute '__path__'`

**원인**: `--env.discover_packages_path=gym_trossen_ai.env_config`에서 `env_config.py`가 단일 모듈 파일이라 `__path__` 속성이 없음.

**해결**: `gym_trossen_ai/lerobot_plugin/__init__.py`로 패키지 디렉토리 구조로 변경.

### `KeyError: 'cam_left_wrist'`

**원인**: `_format_raw_obs`에서 sim task의 이미지 딕셔너리 키(`left_wrist`)와 다른 키(`cam_left_wrist`)로 접근.

**해결**: 소스 키(sim task에서 저장하는 키)와 출력 키(LeRobot에 전달하는 키)를 구분:

```python
# raw_obs 소스 키: "left_wrist" (sim task에서 저장)
# pixels 출력 키: "cam_left_wrist" (학습된 모델이 기대하는 이름)
"cam_left_wrist": raw_obs["images"]["left_wrist"].copy(),
```

### Red box가 테이블 밖에서 떨어짐

**원인**: `sample_box_pose()`의 y 범위(`[0.4, 0.6]`)가 stationary 테이블 y 범위(`[-0.185, 0.185]`)를 완전히 벗어남. 원래 aloha/mobile 환경용 함수였음.

**해결**: `sample_stationary_box_pose()` 함수 추가:

```python
# Stationary 테이블 범위에 맞춘 좌표
x_range = [-0.05, 0.15]   # 테이블: [-0.305, 0.305]
y_range = [-0.10, 0.10]   # 테이블: [-0.185, 0.185]
z_range = [0.05, 0.05]    # 테이블 위
```

### CUDA Out of Memory

**원인**: eval 기본 batch_size=50으로 50개 환경 동시 실행 시 4 카메라 × 480×640 이미지가 12GB VRAM 초과.

**해결**: `--eval.batch_size=1 --eval.n_episodes=10`

### 카메라 키 이름 불일치 (observation.images.*)

학습된 모델의 feature 이름과 gym env의 pixel 키가 일치해야 한다:

| sim task 이미지 키 | gym env pixels 키 | LeRobot feature 이름 |
|---|---|---|
| `top_cam` | `top_cam` | `observation.images.top_cam` |
| `bottom_cam` | `bottom_cam` | `observation.images.bottom_cam` |
| `left_wrist` | `cam_left_wrist` | `observation.images.cam_left_wrist` |
| `right_wrist` | `cam_right_wrist` | `observation.images.cam_right_wrist` |

LeRobot의 `preprocess_observation()`이 `pixels/{key}` → `observation.images.{key}`로 변환하므로,
gym env의 pixels 키가 학습 데이터셋의 카메라 이름과 일치해야 한다.

## 5. 파일 구조 참고

```
packages/gym_trossen_ai/src/gym_trossen_ai/
├── __init__.py              # Gymnasium 환경 등록 (gym.make용)
├── env.py                   # MobileAiEnv, StationaryAiEnv 클래스
├── utils.py                 # sample_box_pose, sample_stationary_box_pose
├── tasks/
│   ├── sim_mobile.py        # MobileTransferCubeTask (dm_control Task)
│   └── sim_stationary.py    # StationaryTransferCubeTask (dm_control Task)
└── lerobot_plugin/
    └── __init__.py          # TrossenAiEnv (LeRobot EnvConfig 서브클래스)
```

## 6. 전체 워크플로우 요약

```
1. 데이터 수집 (teleop)
   └→ HuggingFace Hub에 push

2. 학습
   uv run python -m lerobot.scripts.lerobot_train \
     --policy.type=act \
     --dataset.repo_id=<hub-repo-id> \
     --steps=100000

3. 평가
   uv run python -m lerobot.scripts.lerobot_eval \
     --policy.path=outputs/.../pretrained_model \
     --env.discover_packages_path=gym_trossen_ai.lerobot_plugin \
     --env.type=trossen_ai \
     --env.task=StationaryAiTransferCube-v0 \
     --eval.n_episodes=10 \
     --eval.batch_size=1

4. 반복
   - 성공률 확인 + 영상 리뷰
   - 필요시: 스텝 증가, 에피소드 추가 수집, 하이퍼파라미터 조정
```
