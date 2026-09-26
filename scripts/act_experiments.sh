#!/usr/bin/env bash
# 주행 ACT 개선 실험 큐 -- GPU 가 비면 다음 실험을 자동으로 집어 돌린다.
#
#   scripts/act_experiments.sh run      데몬 시작 (빈 GPU 쌍마다 하나씩 배정)
#   scripts/act_experiments.sh status   실험별 상태
#   scripts/act_experiments.sh stop     데몬과 학습 전부 중단
#
# 배경: task03(순수 회전) 롤아웃에서 회전 오차가 정답 대비 27% 다. 체크포인트 스윕으로
# **과적합이 아니라 학습 부족**임을 확인했다 (총회전 비율 10k 0.55 -> 60k 0.88, 단조 증가).
# chunk 30/10 은 차이가 없었고(15.3 vs 15.3), 정규화도 정상이다(th.vel std 0.198 vs 팔 0.12~0.34).
# 그래서 이 큐는 "더 오래" 와 "무엇을 바꾸면 더 빨리 수렴하나" 를 함께 훑는다.
#
# 실험 결과는 scripts/eval_rollout.py 로 채점한다 -- 에피소드를 끝까지 이어 돌려
# 적분된 회전/전진 오차를 본다. 그게 "덜 갔다/과회전했다" 를 직접 재는 숫자다.
set -uo pipefail

REPO=/home/kiro-ai/NAJY/trossen-ai-simulation
OUT=/raid/kiro-ai/outputs/act
LOG=/raid/kiro-ai/logs/act
QUEUE_STATE=$LOG/_queue.state

cd "$REPO"
export HF_HUB_OFFLINE=1
mkdir -p "$LOG"

AUG='{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},"hue":{"weight":0.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
NOAUG='{}'

# ── 실험 정의 ────────────────────────────────────────────────────────────────
# 형식: 이름|매니페스트|추가인자
#
# H-long     : 학습 부족이 원인이라면 200k 가 60k 보다 나아야 한다. (이미 별도로 돌림)
# H-lr       : LR 3e-5 로 올려 같은 스텝에서 더 멀리 간다. 부족이 맞다면 효과가 있어야.
# H-bigbatch : 배치 32(유효 64)로 gradient 노이즈를 줄인다. 데이터가 117 에피소드로 작아
#              배치를 키우면 한 스텝이 더 대표성을 갖는다.
# H-noaug    : 증강이 117 에피소드짜리 작은 데이터에서 오히려 수렴을 늦추는지 확인.
#              (증강은 일반화에 좋지만 학습 부족 상태에서는 해가 될 수 있다)
# H-novae    : ACT 의 VAE 를 끈다. VAE latent 는 시연의 다중모드를 담는 장치인데,
#              단일 태스크 117 에피소드에는 과할 수 있다. 끄면 결정적 회귀가 된다.
# H-drive4   : 주행 4개(01,03,06,10) 합쳐 221k 프레임. 데이터 7배.
#              태스크별 회전량이 달라 간섭할 수도, 베이스 표현이 풍부해질 수도 있다.
# H-chunk60  : 반대 방향 확인. chunk 30 이 이미 짧은 쪽이라면 60 은 어떤가.
# ★ 2026-09-25 채택: LR 3e-5. 20k 같은-스텝 비교에서 1e-5 대비 회전 오차 1.4° vs 5.8°,
#   팔 MAE 0.0098 vs 0.0152. lr3e5 의 20k 가 기존 60k(1.9°)보다 낫다 -- 1/3 시간에 더 좋다.
#   아래 실험들은 전부 3e-5 를 깔고 간다 (lr 자체를 보는 lr1e5 대조군 제외).
LR_DEFAULT=3e-5

# 순서가 곧 우선순위다. LR 이 지금까지 가장 큰 레버로 확인됐으므로(§19) 상한 탐색을 앞에 둔다.
# 기각된 실험 (다시 넣지 말 것):
#   lr1e4    LR 1e-4 -- 손실은 최저(0.066)였으나 회전 45%, 과회전 1.29배 (docs §26)
#   bigbatch 배치 64 -- 손실 동일, 궤적 18% 로 열세 + 스텝당 2배 느림 (docs §24)
#   noaug    증강 제거 -- 10K 에서 116%/비율0.18. 더 좋은 LR 을 쓰고도 기존 조합(45%)의
#            2.6배 나쁘다. 색상 증강은 필수다 (docs §27)
EXPERIMENTS=(
  "task01_lr3e5|foundation_task01|--steps=100000"
  "drive4|foundation_drive|--steps=150000"
  "novae|foundation_task03|--policy.use_vae=false --steps=100000"
  "chunk60|foundation_task03|--policy.chunk_size=60 --policy.n_action_steps=60 --steps=100000"
)

# 이 실행에서 이미 배정한 GPU. nvidia-smi 는 프로세스가 컨텍스트를 만들기까지
# 수십 초가 걸려서, 그것만 보고 배정하면 방금 띄운 작업의 카드를 다시 내준다.
CLAIMED=""

free_gpu_pairs() {
  local free=()
  for i in 0 1 2 3 4 5 6 7; do
    [[ ",$CLAIMED," == *",$i,"* ]] && continue
    m=$(nvidia-smi -i "$i" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo 99999)
    [[ "$m" -lt 500 ]] && free+=("$i")
  done
  local n=${#free[@]} out=()
  for ((k=0; k+1<n; k+=2)); do out+=("${free[k]},${free[k+1]}"); done
  [[ ${#out[@]} -gt 0 ]] && printf '%s\n' "${out[@]}"
}

launch_exp() {
  local name=$1 manifest=$2 extra=$3 gpus=$4 port=$5
  local out="$OUT/exp_$name"
  [[ -e "$out" ]] && { echo "  [$name] 출력이 이미 있다 -- 건너뜀"; return 1; }

  local aug="$AUG" args="$extra"
  # extra 가 LR 을 명시하지 않으면 채택된 기본값을 쓴다
  local lr_arg=""
  [[ "$extra" != *"optimizer_lr"* ]] && lr_arg="--policy.optimizer_lr=$LR_DEFAULT"
  if [[ "$extra" == *"--NOAUG"* ]]; then
    args="${extra/--NOAUG/}"
    aug=""      # 증강 자체를 끈다
  fi

  echo "  [$name] GPU $gpus  -> $out"
  if [[ -n "$aug" ]]; then
    AUGARGS=(--dataset.image_transforms.enable=true
             --dataset.image_transforms.max_num_transforms=2
             --dataset.image_transforms.tfs="$aug")
  else
    AUGARGS=(--dataset.image_transforms.enable=false)
  fi

  CUDA_VISIBLE_DEVICES="$gpus" setsid nohup \
    uv run accelerate launch --multi_gpu --num_processes=2 --main_process_port="$port" \
      scripts/train_multi.py \
      --multi.manifest="configs/datasets/${manifest}.json" \
      --multi.recycle-batches=2000 \
      --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
      --policy.chunk_size=30 --policy.n_action_steps=30 \
      ${lr_arg} \
      --dataset.video_backend=pyav --num_workers=6 \
      "${AUGARGS[@]}" \
      --output_dir="$out" \
      --batch_size=16 --save_freq=10000 --wandb.enable=false \
      $args \
    >>"$LOG/exp_$name.log" 2>&1 &
  echo "$name $gpus $(date +%s)" >>"$QUEUE_STATE"
  return 0
}

case "${1:-status}" in
  run)
    port=29600
    for spec in "${EXPERIMENTS[@]}"; do
      name=${spec%%|*}; rest=${spec#*|}; manifest=${rest%%|*}; extra=${rest#*|}
      # 이미 돌고 있거나 끝난 실험은 건너뛴다
      if pgrep -f "output_dir=$OUT/exp_$name" >/dev/null 2>&1; then
        echo "  [$name] 실행 중 -- 건너뜀"; continue
      fi
      [[ -e "$OUT/exp_$name" ]] && { echo "  [$name] 완료/진행됨 -- 건너뜀"; continue; }

      mapfile -t pairs < <(free_gpu_pairs)
      if [[ ${#pairs[@]} -eq 0 ]]; then
        echo "  빈 GPU 쌍이 없다. 나중에 다시 실행할 것."; break
      fi
      port=$((port+1))
      if launch_exp "$name" "$manifest" "$extra" "${pairs[0]}" "$port"; then
        CLAIMED="${CLAIMED:+$CLAIMED,}${pairs[0]}"
        sleep 30
      fi
    done
    ;;
  status)
    echo "=== 학습 ==="
    for d in "$OUT"/*/; do
      n=$(basename "$d")
      if pgrep -f "output_dir=$OUT/$n\b" >/dev/null 2>&1; then
        lg="$LOG/${n}.log"; [[ -f "$lg" ]] || lg="$LOG/exp_${n#exp_}.log"
        line=$(grep -oE "step:[0-9]+K? .*loss:[0-9.]+" "$lg" 2>/dev/null | tail -1 || true)
        echo "  [$n] 실행 중  ${line:-(첫 로그 전)}"
      else
        last=$(ls "$d/checkpoints" 2>/dev/null | grep -E '^[0-9]+$' | tail -1 || true)
        echo "  [$n] 정지     마지막 ${last:-없음}"
      fi
    done
    echo
    echo "=== GPU ==="
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
    ;;
  stop)
    pkill -f 'scripts/train_multi\.py.*output_dir=/raid/kiro-ai/outputs/act' \
      && echo "학습 중단" || echo "실행 중인 것이 없다"
    ;;
  *)
    echo "사용법: $0 [run|status|stop]" >&2; exit 1 ;;
esac
