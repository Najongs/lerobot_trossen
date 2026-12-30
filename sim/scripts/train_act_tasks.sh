#!/usr/bin/env bash
# task01/02/03 각각을 전담하는 ACT 전문가 3개를 동시에 굽는다.
#
#   scripts/train_act_tasks.sh              세 개 모두 (GPU 0-5, 태스크당 2장)
#   scripts/train_act_tasks.sh task01       하나만 (GPU 0,1)
#   scripts/train_act_tasks.sh status       진행 상황
#   scripts/train_act_tasks.sh stop         전부 중단
#
# 파운데이션(SmolVLA)과 달리 태스크마다 별도 모델이므로 언어 조건화가 필요 없고,
# 그만큼 각 모델이 자기 태스크에만 최적화된다. ACT 는 52M 라 SmolVLA(450M)의 1/9 이고
# 스텝당 0.25s 로 11배 빠르다 -- 100k 스텝이 GPU 1장 7시간, 2장이면 3.5시간이다.
set -euo pipefail

REPO=/home/kiro-ai/NAJY/vla/lerobot_trossen/sim
OUT_ROOT=/raid/kiro-ai/outputs/act
LOG_ROOT=/raid/kiro-ai/logs/act

cd "$REPO"
export HF_HUB_OFFLINE=1
mkdir -p "$LOG_ROOT"

# ── 태스크별 설정 ───────────────────────────────────────────────────────────
#
# chunk_size 는 자기상관 실측으로 정했다. theta.vel 의 자기상관이 양수인 구간을
# 넘어서면 청크 뒷부분이 "지금과 반대 방향" 을 예측해야 해서 학습이 어렵다:
#
#              lag10   lag30   lag50   lag100
#   task01     +0.84   +0.11   -0.38   -0.20     베이스 활성 81.7%
#   task02     -0.04   +0.02   -0.00   -0.01     베이스 활성 11.2% (팔 태스크)
#   task03     +0.79   -0.03   -0.49   -0.22     베이스 활성 74.6%
#
# 주행 태스크(01,03)는 lag30 에서 이미 0 근처라 기본값 100 이 과하다 -> 30.
# task02 는 베이스가 거의 안 움직이고 팔(left_j1)이 lag30 +0.58 로 길게 상관되며
# 에피소드도 14.2초로 길다 -> 기본값 100 유지.
#
# steps 는 에피소드 수에 맞춘다. 데이터가 작을수록 과적합이 빠르므로
# 균일하게 오래 돌리는 대신 5k 마다 체크포인트를 남겨 나중에 고를 수 있게 한다.
declare -A CHUNK=(  [task01]=30    [task02]=100   [task03]=30   )
declare -A STEPS=(  [task01]=60000 [task02]=80000 [task03]=60000 )
declare -A GPUS=(   [task01]=0,1   [task02]=2,3   [task03]=4,5  )
# accelerate 기본 포트 29500 을 여럿이 동시에 잡으면 충돌한다. 실행마다 다른 포트를 준다.
declare -A PORT=(   [task01]=29511 [task02]=29512 [task03]=29513 )

BATCH=16            # ACT 는 가볍다. 유효 배치 = 16 x 2 = 32
SAVE_FREQ=5000
LR=1e-5             # ACT 기본값. SmolVLA 와 달리 backbone 도 함께 학습한다
NUM_WORKERS=6

# 색상 증강. 실기 조명이 취득 때와 다른 것에 대비한다. hue 는 weight 0 으로 둔다 --
# 색상 자체가 물체 식별 단서라(튜브, 비커) 돌리면 오히려 해가 된다.
AUG='{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},"hue":{"weight":0.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'

launch() {
  local task=$1
  local out="$OUT_ROOT/$task"
  local log="$LOG_ROOT/$task.log"

  if pgrep -f "train_multi\.py.*foundation_${task}\.json" >/dev/null 2>&1; then
    echo "[$task] 이미 실행 중 -- 건너뛴다" >&2
    return 0
  fi
  if [[ -e "$out" ]]; then
    echo "[$task] 출력 디렉토리가 이미 있다: $out" >&2
    echo "         새로 하려면: rm -rf $out" >&2
    return 1
  fi

  echo "[$task] GPU ${GPUS[$task]} / chunk ${CHUNK[$task]} / ${STEPS[$task]} steps -> $out"
  # nohup + setsid 로 떼어 낸다. 셋을 순차로 띄우되 각자 백그라운드에서 계속 돈다.
  CUDA_VISIBLE_DEVICES="${GPUS[$task]}" setsid nohup \
    uv run accelerate launch --multi_gpu --num_processes=2 \
      --main_process_port="${PORT[$task]}" \
      scripts/train_multi.py \
      --multi.manifest="configs/datasets/foundation_${task}.json" \
      --multi.recycle-batches=2000 \
      --policy.type=act \
      --policy.device=cuda --policy.push_to_hub=false \
      --policy.chunk_size="${CHUNK[$task]}" \
      --policy.n_action_steps="${CHUNK[$task]}" \
      --policy.optimizer_lr="$LR" \
      --dataset.video_backend=pyav --num_workers="$NUM_WORKERS" \
      --dataset.image_transforms.enable=true \
      --dataset.image_transforms.max_num_transforms=2 \
      --dataset.image_transforms.tfs="$AUG" \
      --output_dir="$out" \
      --batch_size="$BATCH" --steps="${STEPS[$task]}" --save_freq="$SAVE_FREQ" \
      --wandb.enable=false \
    >>"$log" 2>&1 &
  sleep 20      # 데이터셋 로딩이 겹치면 HF 캐시 경합이 난다. 띄우는 간격을 둔다.
}

case "${1:-all}" in
  task01|task02|task03)
    launch "$1"
    ;;
  all)
    for t in task01 task02 task03; do launch "$t" || true; done
    echo
    echo "세 개를 띄웠다. 확인: scripts/train_act_tasks.sh status"
    ;;
  status)
    for t in task01 task02 task03; do
      if pgrep -f "train_multi\.py.*foundation_${t}\.json" >/dev/null 2>&1; then
        # set -e 아래에서 grep 이 매치 실패(첫 step 로그 전)하면 스크립트가 죽는다.
        line=$(grep -oE "step:[0-9]+K? .*loss:[0-9.]+" "$LOG_ROOT/$t.log" 2>/dev/null | tail -1 || true)
        echo "[$t] 실행 중  ${line:-(아직 첫 로그 전)}"
      else
        last=$(ls "$OUT_ROOT/$t/checkpoints" 2>/dev/null | grep -E '^[0-9]+$' | tail -1 || true)
        echo "[$t] 정지     마지막 체크포인트: ${last:-없음}"
      fi
    done
    ;;
  stop)
    # pkill 패턴이 이 스크립트 자신의 cmdline 과 겹치지 않도록 train_multi 만 노린다.
    pkill -f 'scripts/train_multi\.py.*foundation_task0' && echo "중단했다" || echo "실행 중인 것이 없다"
    ;;
  *)
    echo "사용법: $0 [all|task01|task02|task03|status|stop]" >&2
    exit 1
    ;;
esac
