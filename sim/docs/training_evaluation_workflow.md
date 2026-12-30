# 학습 & 평가 워크플로우 가이드

## 전체 파이프라인 개요

```
[1] 데이터 수집          [2] 학습              [3] 평가
(로컬, teleop)         (Colab GPU)          (로컬, gym)

MuJoCo Sim             LeRobot CLI          gym-trossen-ai
    │                      │                     │
    ▼                      ▼                     ▼
LeRobot Dataset  ──→  PI0/ACT 학습  ──→  Checkpoint로 정책 평가
(data/)          push  (HF Hub)     pull  (sim 환경에서 검증)
                to Hub            from Hub
```

## 현재 프로젝트 구성요소

| 구성요소 | 상태 | 설명 |
|---|---|---|
| MuJoCo 시뮬레이션 | ✅ 완성 | Stationary AI / Mobile AI |
| 텔레옵 (조이스틱) | ✅ 완성 | 조이스틱 IK 제어 |
| 데이터 수집 (LeRobot 포맷) | ✅ 완성 | recorder.py, push_dataset.py |
| PI0 모델 코드 | ✅ 이미 있음 | LeRobot 패키지에 포함 (별도 작성 불필요) |
| 학습 (training) | ✅ 완성 | lerobot_train CLI 사용 (ACT 검증 완료) |
| gym 환경 | ✅ 완성 | gym-trossen-ai 패키지 (StationaryAiEnv) |
| 평가 (evaluation) | ✅ 완성 | lerobot_eval CLI 사용 (플러그인 연동 완료) |

## PI0 모델은 어디에 있나?

PI0 모델 코드는 **이미 설치된 LeRobot 패키지 안에 포함**되어 있다.
우리 프로젝트에 PI0 코드를 직접 작성할 필요 없음.

```
lerobot (pip으로 설치된 패키지)
├── datasets/         ← 데이터 로딩 (우리 recorder가 사용)
├── policies/
│   ├── pi0/          ← PI0 모델 (PaliGemma + Gemma, ~3B 파라미터)
│   ├── act/          ← ACT 모델 (~10M 파라미터, 가벼움)
│   ├── diffusion/    ← Diffusion Policy
│   └── ...
└── scripts/
    ├── lerobot_train.py   ← 학습 스크립트
    └── lerobot_eval.py    ← 평가 스크립트
```

## LeRobot vs OpenPI

두 프레임워크 모두 PI0 학습/추론이 가능하다. 역할이 다름:

```
                    LeRobot (PyTorch)          OpenPI (JAX)
────────────────────────────────────────────────────────────
데이터 포맷         ✅ LeRobot 포맷             LeRobot 포맷 사용
모델 코드           ✅ PyTorch PI0 (포팅 버전)   JAX PI0 (원본)
학습                ✅ lerobot_train CLI        train.py (JAX)
추론                ✅ lerobot_eval CLI         WebSocket 서버
gym 연동            ✅ env.type=gym_manipulator gym-aloha 예제
────────────────────────────────────────────────────────────
우리 프로젝트       ✅ 이쪽 사용                 checkpoint 호환 필요시
```

- **LeRobot**: 이미 설치되어 있고, PyTorch 기반이라 디버깅/커스터마이징 용이
- **OpenPI**: 원본 PI0 구현. 기존 OpenPI checkpoint와 호환 필요할 때 사용

## Phase 1: 데이터 수집 (로컬)

```bash
# Stationary AI teleop + 녹화
python scripts/teleop_mujoco_stationary.py --record --task "transfer_cube"

# 50 에피소드 수집 후 HF Hub에 업로드
python scripts/push_dataset.py \
  --repo-id jwhong1209/trossen-stationary-ai-teleop \
  --root data/stationary_ai_teleop
```

수집된 데이터 구조:
```
data/stationary_ai_teleop/
├── meta/info.json          # 14D state, 14D action, 4 cameras, 30fps
├── data/chunk-000/         # state/action parquet
└── videos/                 # 4 카메라 mp4
```

## Phase 2: 학습 (GPU 필요)

### GPU 요구사항

| 모델 | 파라미터 | 최소 VRAM | 권장 |
|---|---|---|---|
| ACT | ~10M | 6GB | 12GB |
| Diffusion Policy | ~100M | 8GB | 12GB |
| PI0 | ~3B | 20GB | 40GB |

### 로컬 GPU 상황

| GPU | VRAM | ACT | PI0 |
|---|---|---|---|
| RTX 3060 6GB (laptop) | 6GB | ⚠️ 가능 | ❌ 불가 |
| RTX 3060 12GB (desktop) | 12GB | ✅ 충분 | ❌ 부족 |
| Colab T4 (무료) | 15GB | ✅ 충분 | ⚠️ 빠듯 |
| Colab A100 (Pro $10/월) | 40GB | ✅ 충분 | ✅ 충분 |

### 권장 전략

**ACT로 파이프라인 먼저 검증 → PI0로 스케일업**

ACT는 원래 ALOHA 논문에서 사용한 모델이고, bimanual manipulation에 잘 동작한다.
12GB GPU로 충분히 학습 가능하므로 파이프라인 검증에 적합.

### Colab이란?

Google이 제공하는 **클라우드 GPU 서버** + 웹 Jupyter Notebook.
본인 노트북이 아니라 Google 서버의 GPU에서 코드가 실행됨.

| | 무료 | Pro ($10/월) |
|---|---|---|
| GPU | T4 (15GB), 제한적 할당 | A100 (40GB), 우선 할당 |
| 사용시간 | ~2-4시간 연속 | 더 긴 세션 |
| 디스크 | ~80GB | ~200GB+ |

### 학습 명령

```bash
# ACT (가벼움, 로컬 12GB GPU 가능)
python -m lerobot.scripts.lerobot_train \
  --policy.type=act \
  --dataset.repo_id=stationary_ai_teleop \
  --dataset.root=data/stationary_ai_teleop

# PI0 (Colab A100 권장)
python -m lerobot.scripts.lerobot_train \
  --policy.type=pi0 \
  --dataset.repo_id=stationary_ai_teleop \
  --dataset.root=data/stationary_ai_teleop
```

### Colab에서 학습할 경우

HF Hub에 데이터셋을 먼저 올려놔야 한다 (Colab 세션은 휘발성).

```python
# Colab 셀에서:
!pip install lerobot

# HF Hub에서 데이터 자동 다운로드하여 학습
!python -m lerobot.scripts.lerobot_train \
  --policy.type=pi0 \
  --dataset.repo_id=jwhong1209/trossen-stationary-ai-teleop
```

학습 완료 후 checkpoint를 HF Hub에 업로드하거나 로컬로 다운로드.

## Phase 3: 평가 (로컬)

### gym-trossen-ai의 역할

OpenPI 예제의 `gym-aloha`를 우리 프로젝트에서 `gym-trossen-ai`로 대체:

```
OpenPI 예제:              우리 프로젝트:
gym-aloha                 gym-trossen-ai
  └── AlohaEnv              └── StationaryAIEnv
      ├── reset()               ├── reset()
      ├── step(action)          ├── step(action)
      └── render()              └── render()
```

### LeRobot eval로 평가

LeRobot의 `lerobot_eval`이 gym 환경을 호출하여 학습된 정책을 자동 평가.

> **주의**: `--env.type=gym_manipulator`는 사용 불가 (`gym_gym_manipulator`로 잘못 매핑됨).
> 대신 `trossen_ai` EnvConfig 플러그인을 사용한다.
> 자세한 내용은 [act_training_eval_troubleshooting.md](act_training_eval_troubleshooting.md) 참고.

```bash
uv run python -m lerobot.scripts.lerobot_eval \
  --policy.path=outputs/act_stationary/checkpoints/last/pretrained_model \
  --env.discover_packages_path=gym_trossen_ai.lerobot_plugin \
  --env.type=trossen_ai \
  --env.task=StationaryAiTransferCube-v0 \
  --eval.n_episodes=10 \
  --eval.batch_size=1
```

내부 동작:
```python
env = gym.make("gym_trossen_ai/StationaryAiTransferCube-v0")
obs = env.reset()
while not done:
    action = policy.predict(obs)    # 학습된 checkpoint
    obs, reward, done, info = env.step(action)
```

## 남은 작업 요약

1. ~~**데이터 수집**~~ ✅ — teleop으로 에피소드 수집 후 HF Hub 업로드 완료
2. ~~**학습**~~ ✅ — ACT로 파이프라인 검증 완료 (로컬 12GB)
3. ~~**gym 환경 완성**~~ ✅ — `gym_trossen_ai/StationaryAiTransferCube-v0` 등록 완료
4. ~~**평가**~~ ✅ — `lerobot_eval` CLI로 gym 환경에서 checkpoint 검증 완료
5. **100K 스텝 본학습** — ACT 100K 스텝 학습 후 성능 평가
6. **PI0 스케일업** — Colab A100에서 PI0 학습

## 전체 데이터 흐름

```
로컬 (teleop)              HF Hub                    Colab (GPU)
─────────────              ──────                    ──────────
MuJoCo Sim
    │
    ▼
LeRobot Dataset
(data/stationary_ai_teleop/)
    │
    ├──push_dataset.py──→ jwhong1209/
    │                     trossen-stationary-   ──→  lerobot_train
    │                     ai-teleop                      │
    │                                                    ▼
    │                     jwhong1209/            Checkpoint 저장
    │                     trossen-stationary-   ←── (HF Hub Model)
    │                     ai-checkpoint
    │                           │
    ▼                           ▼
gym-trossen-ai  ←────  Checkpoint 다운로드
    │
    ▼
lerobot_eval (정책 평가)
```
