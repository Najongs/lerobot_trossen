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

REPO=/home/kiro-ai/NAJY/vla/lerobot_trossen/sim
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
#   drive4   주행 4개 합본 -- 10K 에서 task03 116%, task01 79%. 대조군(5K 33%)과 비교하면
#            학습 부족이 아니다. 왕복 태스크(06·10)가 섞이면 «안 도는» 해로 눌린다 (docs §29)
#   novae    VAE 제거 -- 10K 에서 33%/비율0.62. ctrl 10K(20%/0.98)의 1.6배 나쁘다.
#            끄면 다중모드가 «덜 도는» 평균으로 수렴한다 (docs §31)
#
#   turn2    주행 2개 합본(01+03) -- 10K 에서 90%/98%, 비율 0.14~0.16. 왕복 태스크를
#            빼도 drive4 와 같다. 합본 자체가 문제다 (docs §32)
#   ★ chunk60 은 기각이 아니라 **최고 기록**이다 (10K 에서 11~12%, chunk30 의 20% 대비).
#     "chunk 30/10 이 같으니 청크는 무관" 이라 보고 우선순위를 낮췄던 것이 오판이었다 --
#     짧은 쪽만 보고 긴 쪽을 안 봤다. 더 긴 청크(100·150)를 확인 중이다 (docs §33)
#
# ⛔ 2026-09-26: 위 기각 목록과 판정 기준은 채점 버그(정규화 누락) 이전 것이다.
#    docs/mobile_base_investigation.md §37 을 먼저 읽을 것. 재측정 후:
#      - LR 3e-5 채택 철회 -- 1e-5 와 차이 없다 (6% vs 7%)
#      - 긴 청크(60/100)만 확실히 나쁘다 (14~22% vs 30 의 4~6%)
#      - 학습량이 유일하게 확실한 레버 -- 5~10K 14%, 20K+ 4~6%, 팔은 60K 까지 개선
#      - 최고 4% = 관측 미사용 최선과 같다. 학습 에피소드 채점은 포화됐다
#    exp_chunk60 / exp_chunk100 은 halt_exp.sh 로 중단했다 (체크포인트 보존).
#
# ★ 새 판정 기준: 학습 에피소드가 아니라 **홀드아웃**으로 본다.
#    exp_ho_lr1e5 / exp_ho_lr3e5 -- 에피소드 0~92 로 학습, 93~116 으로 채점.
#    뒤쪽 24개를 남긴 이유: §36 에서 앞쪽 표본이 체계적으로 쉬운 것을 확인했으므로
#    쉬운 쪽을 홀드아웃으로 두면 일반화를 과대평가한다.
#    채점: eval_rollout.py --manifest configs/datasets/foundation_task03_ho.json
#          --episodes 24 --exec 30 --seed 0
#    주의 1: --episodes 24 는 24개 **전체**다. 표본이 아니므로 linspace 샘플러가
#            무효이고 "24개 이상" 규칙도 여기엔 적용되지 않는다. 줄이지 말 것.
#    주의 2: 두 런 모두 image_transforms.enable=true 다. 증강 판정이 미확인인
#            상태에서 증강을 켠 채 비교한다 -- 증강은 이 비교의 변수가 아니다.
#    주의 3: 매니페스트의 index_map/scale_map 은 둘 다 None 이다(확인함).
#            학습과 채점이 같은 변환 아래 있다.
#   (task03 단독·증강O·VAE켬·LR 3e-5). 새 조건은 반드시 이것과 같은 스텝에서 비교할 것.
EXPERIMENTS=(
  "chunk100|foundation_task03|--policy.chunk_size=100 --policy.n_action_steps=100 --steps=20000"
  "chunk150|foundation_task03|--policy.chunk_size=150 --policy.n_action_steps=150 --steps=20000"
  "seed2|foundation_task03|--seed=2000 --steps=20000"
  "seed3|foundation_task03|--seed=3000 --steps=20000"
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
