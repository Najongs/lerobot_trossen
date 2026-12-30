#!/usr/bin/env bash
# Trossen Mobile AI 파운데이션 정책 학습 (SmolVLA, 52개 데이터셋 10.3M 프레임).
#
#   scripts/train_foundation.sh            새로 학습
#   scripts/train_foundation.sh resume     마지막 체크포인트에서 이어서 (설정 그대로)
#   scripts/train_foundation.sh phase2         1단계 가중치 + 색상 증강 + LR 재설정
#   scripts/train_foundation.sh phase2-resume  2단계를 이어서 (증강 설정 갱신 반영)
#   scripts/train_foundation.sh lab            GIST+kiro 만 (서드파티 제외), GPU 8장
#   scripts/train_foundation.sh kiro           kiro 11개만, lab 마지막 체크포인트에서 이어서
#
# 30 step 스모크로 저장·로드·resume·메모리까지 확인한 설정이다. 아래 네 가지는
# 각각 실제로 겪은 실패에서 나온 것이라 바꾸기 전에 이유를 확인할 것.
set -euo pipefail

REPO=/home/kiro-ai/NAJY/vla/lerobot_trossen/sim
OUT=/raid/kiro-ai/outputs/foundation_smolvla_v3
OUT_LAB=/raid/kiro-ai/outputs/foundation_smolvla_lab   # GIST+kiro 전용
OUT_KIRO=/raid/kiro-ai/outputs/foundation_smolvla_kiro # kiro 전용 (lab 에서 이어감)
OUT_P2=/raid/kiro-ai/outputs/foundation_smolvla_v3_aug  # 2단계는 step 이 0 부터 다시 세므로 분리
LOG=/raid/kiro-ai/train_foundation_v3.log   # tee -a 로 덧붙인다 (덮어쓰면 돌고 있는 런의 로그가 날아간다)

cd "$REPO"
export HF_HUB_OFFLINE=1

# 이미 학습이 돌고 있으면 시작하지 않는다. 두 번째 인스턴스는 같은 GPU 와 같은 출력
# 디렉토리를 두고 경쟁하고, 아래 tee 가 돌고 있는 런의 로그를 통째로 덮어쓴다.
if pgrep -f 'scripts/train_multi\.py' >/dev/null 2>&1; then
  echo "이미 학습이 실행 중이다. 중복 실행을 막는다." >&2
  pgrep -af 'scripts/train_multi\.py' | head -1 >&2
  echo "  중단하려면: pkill -f 'scripts/train_multi.py'" >&2
  exit 1
fi

# (1) GPU 0 은 여유분으로 비운다.
#     CUDA_VISIBLE_DEVICES 로 가려야 한다 -- --num_processes 만 줄이면 모든 랭크가
#     논리 0번 카드에 1.2GB 짜리 컨텍스트를 하나씩 쌓아 그 카드만 8GB 무거워진다.
#     (train_multi.py 의 _pin_local_device 가 --policy.device 를 cuda:<rank> 로 바꿔 마무리한다.)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

COMMON=(
  --multi.manifest=configs/datasets/foundation.json

  # (2) --policy.type + --policy.pretrained_path 로 나눠 준다.
  #     --policy.path=lerobot/smolvla_base 하나로 주면 베이스 모델의 feature 가 그대로 남아
  #     16D 데이터를 6D action 으로 학습한다 (factory.py:403 은 비어 있을 때만 채운다).
  #     type 으로 데이터셋에서 feature 를 유도하고, pretrained_path 로 가중치만 가져온다.
  #     이 조합에서는 정책이 데이터셋의 카메라 이름을 쓰므로 --rename_map 을 붙이면 안 된다.
  --policy.type=smolvla
  --policy.pretrained_path=lerobot/smolvla_base
  --policy.device=cuda
  --policy.push_to_hub=false

  # (3) torchcodec 은 새 영상 파일마다 약 2.9MB 를 누수한다. 수천 개 파일을 무작위로 도는
  #     학습에서 워커가 16GB 까지 자라 OOM 으로 죽었고, 그 랭크가 빠지자 나머지가
  #     all-reduce 에서 10분 대기하다 NCCL 워치독에 걸렸다. pyav 는 파일당 0.29MB 로 수렴한다.
  #     디코딩은 2.7배 느리지만 워커 6개면 data_s 0.06 으로 GPU 를 못 따라올 일이 없다.
  --dataset.video_backend=pyav
  --num_workers=8

  # (3b) 워커 수명 상한. lerobot 은 로더를 cycle() 로 감싸고 한 패스가 끝나면 iter() 를
  #      다시 호출하면서 워커를 새로 띄우므로, 샘플러 길이를 유한하게 잡으면 그 시점에
  #      누적분이 해제된다. pyav 는 3,000 샘플에 1.0GB 평탄이라(torchcodec 은 12.5GB)
  #      사실상 필요 없지만, 며칠짜리 런의 보험으로 둔다.
  #      재생성 1회에 약 100초가 든다 -- 워커 42개가 52개 데이터셋을 다시 열기 때문이다.
  #      30배치 주기로 재면 step 이 2.9s -> 6.5s 로 2배 느려졌다. 2000 이면 워커가 약
  #      1.6시간 살고 오버헤드는 2% 미만이다.
  --multi.recycle-batches=2000

  --output_dir="$OUT"
  --wandb.enable=false
)

# 유효 배치 32 x 7 = 224. 1 epoch = 10,313,809 / 224 = 46,044 step -> 2 epoch = 92,000.
# (4) save_freq 는 촘촘하게. /raid 에 4.9TB 가 남아 용량은 제약이 아니고,
#     드물게 저장하면 크래시 한 번에 며칠치를 잃는다. 체크포인트 하나가 1.5GB.
STEPS=400000
SAVE_FREQ=5000
BATCH=32

# --- 2단계: 색상 증강 + LR 재스케줄 -------------------------------------------
# 증강은 색상 계열만. lerobot 기본 6종에는 RandomAffine(±5도, 이동 5%)이 들어 있는데,
# 조작 정책은 액션이 이미지 기하와 묶여 있어 이미지만 회전/이동시키면 라벨이 어긋난다.
#
# hue 는 뺐다. 실측 결과 480x640 한 장에 23.3ms 로, 나머지 넷을 합친 것(8ms)의 3배다
# (RGB<->HSV 변환 때문). 이걸 포함하면 max_num_transforms=3 기준 샘플당 76ms 가 되어
# 워커가 GPU 를 못 따라가고 data_s 가 0.1 -> 1.2 초로 튀었다. 빼면 장당 25.4 -> 10.7ms.
# max_num_transforms 도 3 -> 2 로 줄여 장당 8.3ms (배치당 133ms, GPU 시간의 4.6%).
#
# 따옴표는 JSON(큰따옴표)이어야 한다 -- 작은따옴표 dict 는 draccus 가 문자열로 받아
# "'str' object has no attribute 'items'" 로 죽는다. 확인함.
# hue 를 빼는 대신 weight=0 으로 둔다. resume 시 tfs 는 통째로 교체되지 않고 키 단위로
# 병합되므로(확인함), 그냥 빼면 체크포인트에 저장된 hue 가 살아남는다. weight=0 이면
# torch.multinomial 이 절대 뽑지 않아 확실히 제외된다.
PHASE2_AUG='{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},"hue":{"weight":0.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
PHASE2_MAX_TFS=2

# 1단계는 decay_steps=30,000 이라 3만 step 에서 이미 하한(2.5e-06)에 닿았고, 그 뒤
# 16만 step 동안 loss 가 0.028 에서 움직이지 않았다. 증강으로 입력 분포가 바뀌는 만큼
# 적응할 여지를 주되 원래 peak(1e-4)의 1/10 로 낮춘다.
#
# resume 으로는 LR 을 못 바꾼다: 저장된 scheduler_state(last_epoch=190000)가 복원되면서
# CLI 오버라이드를 덮어쓴다 (실측 -- lr 이 2.5e-06 에서 꿈쩍하지 않았다). 그래서 2단계는
# 1단계 체크포인트를 --policy.path 로 불러 새 런으로 시작한다. optimizer 모멘텀은
# 초기화되지만 미세조정 단계에선 오히려 적절하고, LR 스케줄을 온전히 제어할 수 있다.
# (--policy.path 는 smolvla_base 에 쓰면 6D 사고가 나지만 우리 체크포인트는 config 가
#  16D 로 저장돼 있어 안전하다. 확인함.)
PHASE2_STEPS=210000        # 1단계 190k + 210k = 총 400k 상당
PHASE2_PEAK_LR=1e-5
PHASE2_FLOOR_LR=5e-7

# --- lab: GIST + kiro 만 -------------------------------------------------------
# 서드파티 25개를 빼고 실험실 프로토콜 데이터만 쓴다 (28개 / 7,168,401 frames).
# 비중은 gist 0.7 / kiro 0.3 -- 프레임 수로는 gist 가 91% 라 그대로 두면 kiro(평가 환경과
# 같은 실험실에서 찍힌 데이터)가 묻힌다.
#
# 2단계 체크포인트에서 이어간다. 데이터 구성이 바뀌므로 resume 이 아니라 --policy.path 로
# 새 런을 시작한다 (LR 스케줄을 온전히 제어하기 위해서이기도 하다).
LAB_STEPS=112000           # 유효 배치 32x8=256 -> 1 epoch = 28,001 step, 4 epoch
LAB_PEAK_LR=1e-5
LAB_FLOOR_LR=5e-7

if [[ "${1:-}" == "lab" ]]; then
  SRC="${LAB_FROM:-$OUT_P2/checkpoints/last/pretrained_model}"
  [[ -f "$SRC/config.json" ]] || { echo "시작 체크포인트가 없다: $SRC" >&2; exit 1; }
  [[ -e "$OUT_LAB" ]] && { echo "출력 디렉토리가 이미 있다: $OUT_LAB" >&2
                           echo "  새로 하려면: rm -rf $OUT_LAB" >&2; exit 1; }
  echo "lab: $SRC 가중치에서 시작"
  echo "  GIST+kiro 28개 / 증강 on / LR ${LAB_PEAK_LR} -> ${LAB_FLOOR_LR} / steps ${LAB_STEPS}"
  exec uv run accelerate launch --multi_gpu --num_processes=8 \
    scripts/train_multi.py \
    --multi.manifest=configs/datasets/foundation_lab.json \
    --multi.recycle-batches=2000 \
    --policy.path="$SRC" \
    --policy.device=cuda --policy.push_to_hub=false \
    --dataset.video_backend=pyav --num_workers=6 \
    --dataset.image_transforms.enable=true \
    --dataset.image_transforms.max_num_transforms="$PHASE2_MAX_TFS" \
    --dataset.image_transforms.tfs="$PHASE2_AUG" \
    --policy.optimizer_lr="$LAB_PEAK_LR" \
    --policy.scheduler_decay_lr="$LAB_FLOOR_LR" \
    --policy.scheduler_decay_steps="$LAB_STEPS" \
    --policy.scheduler_warmup_steps=1000 \
    --output_dir="$OUT_LAB" \
    --batch_size="$BATCH" --steps="$LAB_STEPS" --save_freq="$SAVE_FREQ" \
    --wandb.enable=false \
    2>&1 | tee -a "${LOG%.log}_lab.log"
fi

# --- kiro: kiro 11개만 ---------------------------------------------------------
# GIST 를 빼고 배포 로봇이 실제로 쓰는 실험실 데이터만 남긴다 (11개 / 644,735 frames).
# lab 런의 마지막 체크포인트에서 이어가며, 데이터 구성이 바뀌므로 resume 이 아니라
# --policy.path 로 새 런을 시작한다 (LR 스케줄을 온전히 제어하기 위해서이기도 하다).
#
# ⚠️ 100k 스텝은 kiro 644,735 프레임 기준 약 39.7 에폭이다 (lab 런에서 이미 6.5 에폭을
#    봤으므로 누적 46 에폭). 홀드아웃을 두지 않기로 했으므로 오프라인 평가가 train set
#    기준이고, 암기와 학습을 구분할 수 없다. MAE 가 줄어도 성공률이 오른다는 보장이 없으니
#    5000 스텝마다 나오는 체크포인트를 실기로 확인하면서 갈 것.
KIRO_STEPS=100000
KIRO_PEAK_LR=1e-5
KIRO_FLOOR_LR=5e-7

if [[ "${1:-}" == "kiro" ]]; then
  SRC="${KIRO_FROM:-$OUT_LAB/checkpoints/last/pretrained_model}"
  [[ -f "$SRC/config.json" ]] || { echo "시작 체크포인트가 없다: $SRC" >&2; exit 1; }
  [[ -e "$OUT_KIRO" ]] && { echo "출력 디렉토리가 이미 있다: $OUT_KIRO" >&2
                            echo "  새로 하려면: rm -rf $OUT_KIRO" >&2; exit 1; }
  echo "kiro: $SRC 가중치에서 시작"
  echo "  kiro 11개 / 증강 on / LR ${KIRO_PEAK_LR} -> ${KIRO_FLOOR_LR} / steps ${KIRO_STEPS}"
  exec uv run accelerate launch --multi_gpu --num_processes=8 \
    scripts/train_multi.py \
    --multi.manifest=configs/datasets/foundation_kiro.json \
    --multi.recycle-batches=2000 \
    --policy.path="$SRC" \
    --policy.device=cuda --policy.push_to_hub=false \
    --dataset.video_backend=pyav --num_workers=6 \
    --dataset.image_transforms.enable=true \
    --dataset.image_transforms.max_num_transforms="$PHASE2_MAX_TFS" \
    --dataset.image_transforms.tfs="$PHASE2_AUG" \
    --policy.optimizer_lr="$KIRO_PEAK_LR" \
    --policy.scheduler_decay_lr="$KIRO_FLOOR_LR" \
    --policy.scheduler_decay_steps="$KIRO_STEPS" \
    --policy.scheduler_warmup_steps=1000 \
    --output_dir="$OUT_KIRO" \
    --batch_size="$BATCH" --steps="$KIRO_STEPS" --save_freq="$SAVE_FREQ" \
    --wandb.enable=false \
    2>&1 | tee -a "${LOG%.log}_kiro.log"
fi

if [[ "${1:-}" == "phase2-resume" ]]; then
  CKPT="$OUT_P2/checkpoints/last/pretrained_model/train_config.json"
  [[ -f "$CKPT" ]] || { echo "2단계 체크포인트가 없다: $CKPT" >&2; exit 1; }
  echo "phase2-resume: step $(python3 -c "import json;print(json.load(open('$OUT_P2/checkpoints/last/training_state/training_step.json'))['step'])" 2>/dev/null) 에서 이어서"
  echo "  증강 ${PHASE2_MAX_TFS}종/프레임 (hue 제외) / steps ${PHASE2_STEPS}"
  exec uv run accelerate launch --multi_gpu --num_processes=8 \
    scripts/train_multi.py \
    --multi.manifest=configs/datasets/foundation.json \
    --multi.recycle-batches=2000 \
    --config_path="$CKPT" --resume=true --steps="$PHASE2_STEPS" \
    --dataset.image_transforms.enable=true \
    --dataset.image_transforms.max_num_transforms="$PHASE2_MAX_TFS" \
    --dataset.image_transforms.tfs="$PHASE2_AUG" \
    2>&1 | tee -a "${LOG%.log}_aug.log"
fi

if [[ "${1:-}" == "phase2" ]]; then
  SRC="$OUT/checkpoints/last/pretrained_model"
  [[ -f "$SRC/config.json" ]] || { echo "1단계 체크포인트가 없다: $SRC" >&2; exit 1; }
  [[ -e "$OUT_P2" ]] && { echo "2단계 출력 디렉토리가 이미 있다: $OUT_P2" >&2
                          echo "  새로 하려면: rm -rf $OUT_P2" >&2; exit 1; }
  echo "phase2: 1단계 step $(python3 -c "import json;print(json.load(open('$OUT/checkpoints/last/training_state/training_step.json'))['step'])" 2>/dev/null) 가중치에서 시작"
  echo "  증강 on / LR ${PHASE2_PEAK_LR} -> ${PHASE2_FLOOR_LR} / steps ${PHASE2_STEPS}"
  exec uv run accelerate launch --multi_gpu --num_processes=8 \
    scripts/train_multi.py \
    --multi.manifest=configs/datasets/foundation.json \
    --multi.recycle-batches=2000 \
    --policy.path="$SRC" \
    --policy.device=cuda --policy.push_to_hub=false \
    --dataset.video_backend=pyav --num_workers=6 \
    --dataset.image_transforms.enable=true \
    --dataset.image_transforms.max_num_transforms="$PHASE2_MAX_TFS" \
    --dataset.image_transforms.tfs="$PHASE2_AUG" \
    --policy.optimizer_lr="$PHASE2_PEAK_LR" \
    --policy.scheduler_decay_lr="$PHASE2_FLOOR_LR" \
    --policy.scheduler_decay_steps="$PHASE2_STEPS" \
    --policy.scheduler_warmup_steps=1000 \
    --output_dir="$OUT_P2" \
    --batch_size="$BATCH" --steps="$PHASE2_STEPS" --save_freq="$SAVE_FREQ" \
    --wandb.enable=false \
    2>&1 | tee -a "${LOG%.log}_aug.log"
fi

if [[ "${1:-}" == "resume" ]]; then
  CKPT="$OUT/checkpoints/last/pretrained_model/train_config.json"
  [[ -f "$CKPT" ]] || { echo "이어받을 체크포인트가 없다: $CKPT" >&2; exit 1; }
  echo "resume: $(cat "$OUT/checkpoints/last/training_state/training_step.json" 2>/dev/null)"
  exec uv run accelerate launch --multi_gpu --num_processes=8 \
    scripts/train_multi.py "${COMMON[@]}" \
    --config_path="$CKPT" --resume=true --steps="$STEPS" \
    2>&1 | tee -a "$LOG"
fi

[[ -e "$OUT" ]] && { echo "출력 디렉토리가 이미 있다 (lerobot 이 거부한다): $OUT" >&2
                     echo "  이어서 학습하려면: $0 resume" >&2
                     echo "  새로 시작하려면:   rm -rf $OUT" >&2; exit 1; }

exec uv run accelerate launch --multi_gpu --num_processes=8 \
  scripts/train_multi.py "${COMMON[@]}" \
  --batch_size="$BATCH" --steps="$STEPS" --save_freq="$SAVE_FREQ" \
  2>&1 | tee -a "$LOG"
