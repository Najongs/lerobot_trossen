# LeRobot & HuggingFace Hub 가이드

## 개념 정리

### LeRobot

로봇 학습을 위한 데이터 인프라 프레임워크 (HuggingFace에서 개발).

- **역할**: 데모 데이터 수집 → 저장 → 학습 → 평가 파이프라인 제공
- **데이터셋 포맷**: parquet (state/action) + mp4 (카메라 영상) + meta (info.json, stats, episodes)
- **현재 버전**: 패키지 v0.4.3 / 데이터셋 포맷 v3.0

### HuggingFace Hub

ML 모델과 데이터셋을 위한 원격 저장소 (GitHub의 ML 버전).

| | GitHub | HuggingFace Hub |
|---|---|---|
| **관리 대상** | 소스코드 | ML 모델 가중치 + 데이터셋 |
| **왜 분리?** | 코드는 가볍고 텍스트 기반 | 모델/데이터는 수GB~TB, 바이너리 |
| **버전관리** | git | git-lfs (대용량 파일 특화) |

### Hub의 세 가지 Repo 타입

| 타입 | 용도 | 예시 |
|---|---|---|
| **Dataset** | 학습/평가 데이터 | `lerobot/aloha_sim_transfer_cube_human` |
| **Model** | 학습된 모델 가중치 (checkpoint) | `physical-intelligence/pi0_aloha_sim` |
| **Space** | 웹 앱 데모/시각화 도구 | `lerobot/visualize_dataset` |

### 버전 용어 구분

- **LeRobot 패키지 버전** (e.g. `v0.4.3`): pip으로 설치하는 소프트웨어 버전
- **데이터셋 포맷 버전** (e.g. `v3.0`): `meta/info.json`의 `codebase_version` 필드. 패키지 업데이트에 따라 데이터 저장 구조가 변경됨

| 데이터셋 포맷 | LeRobot 패키지 | 주요 변경 |
|---|---|---|
| v1.x | ~v0.1 | 초기 포맷 |
| v2.0 | ~v0.3 | parquet + video 구조 도입 |
| v3.0 | v0.4.x | 에피소드별 stats, 새 메타데이터 구조 |

## 데이터셋 디렉토리 구조

### 로컬 (LeRobot v3.0 포맷)

```
data/trossen/stationary_ai_teleop/
├── meta/
│   ├── info.json              # 데이터셋 메타정보 (features, fps, codebase_version 등)
│   ├── stats.json             # 전체 통계
│   ├── tasks.parquet          # 태스크 정의
│   └── episodes/
│       └── chunk-000/
│           └── file-000.parquet   # 에피소드별 메타데이터 + 통계
├── data/
│   └── chunk-000/
│       └── file-000.parquet   # state, action 수치 데이터
└── videos/
    ├── observation.images.top_cam/
    │   └── chunk-000/
    │       └── file-000.mp4
    ├── observation.images.bottom_cam/
    │   └── chunk-000/
    │       └── file-000.mp4
    ├── observation.images.cam_left_wrist/
    │   └── chunk-000/
    │       └── file-000.mp4
    └── observation.images.cam_right_wrist/
        └── chunk-000/
            └── file-000.mp4
```

### HuggingFace Hub

Hub에 업로드하면 동일한 구조가 그대로 올라감. `meta/info.json`이 repo 루트에 있어야 시각화 도구가 인식.

## GitHub + HuggingFace Hub 버전관리 워크플로우

### 원칙

```
GitHub  ← 소스코드 (teleop, sim, training scripts)
HF Hub  ← 산출물 (수집된 데이터셋, 학습된 checkpoint)
로컬    ← data/ 폴더는 .gitignore에 추가
```

### 워크플로우

```
1. 코드 작성/수정
   └─→ GitHub에 push (소스코드만)

2. 데이터 수집 (teleop)
   └─→ 로컬 data/ 에 LeRobot 포맷으로 저장
   └─→ 검증 후 HF Hub Dataset repo에 push (선택)

3. 모델 학습 (OpenPI/LeRobot)
   └─→ 로컬 또는 원격에서 학습
   └─→ checkpoint를 HF Hub Model repo에 push (선택)

4. 평가/추론
   └─→ 로컬 checkpoint 또는 HF Hub에서 다운로드해서 사용
```

### .gitignore 설정

```gitignore
# 데이터셋 (HF Hub으로 관리)
data/

# 학습 checkpoint
outputs/
checkpoints/
```

## CLI & API 사용법

### HuggingFace CLI 설치 & 로그인

```bash
# 가상환경에서 설치
pip install huggingface_hub[cli]

# 로그인 (Write 토큰 필요)
# 토큰 생성: https://huggingface.co/settings/tokens
huggingface-cli login
```

### 데이터셋 업로드

**방법 1: LeRobot API (권장)**

```bash
python scripts/push_dataset.py \
  --repo-id jwhong1209/trossen-stationary-ai-teleop \
  --root data/trossen/stationary_ai_teleop
```

내부적으로 `LeRobotDataset.push_to_hub()` 호출. 메타데이터 포맷이 정확하게 유지됨.

**방법 2: HuggingFace CLI (단순 파일 업로드)**

```bash
# 데이터셋 폴더만 지정 (프로젝트 루트 전체 올리지 않도록 주의)
huggingface-cli upload jwhong1209/trossen-stationary-ai-teleop \
  data/trossen/stationary_ai_teleop \
  --repo-type=dataset
```

### 데이터셋 시각화

**로컬 시각화 (Rerun 뷰어)**

```bash
# rerun 설치 필요: pip install rerun-sdk
python3 -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id trossen/stationary_ai_teleop \
  --root data/trossen/stationary_ai_teleop \
  --episode-index 0 \
  --display-compressed-images 0
```

**Hub 시각화 (웹)**

https://huggingface.co/spaces/lerobot/visualize_dataset 에서 repo ID 입력.
단, 데이터셋 포맷 v3.0은 아직 완전 지원되지 않을 수 있음 (2025.02 기준).

### 데이터셋 정보 확인

```bash
# 로컬 데이터셋 정보
python3 -c "
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(repo_id='trossen/stationary_ai_teleop', root='data/trossen/stationary_ai_teleop')
print(f'Episodes: {ds.num_episodes}')
print(f'Frames: {ds.num_frames}')
print(f'Features: {list(ds.features.keys())}')
"
```

## 주의사항

- Hub 데이터셋 repo는 기본 **private**. 시각화 Space 등 외부 접근이 필요하면 **public**으로 변경
- `huggingface-cli upload .`은 현재 디렉토리 전체를 올리므로 반드시 데이터셋 경로만 지정
- LeRobot import 경로가 버전에 따라 다름: v0.4.x는 `lerobot.datasets`, 이전 버전은 `lerobot.common.datasets`
- 학습은 Hub 업로드 없이 로컬 데이터셋으로 가능 (`--data-dir` 옵션)
