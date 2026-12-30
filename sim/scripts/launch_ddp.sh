#!/usr/bin/env bash
# ACT 실험을 DDP 2장으로 띄운다. **정렬된 쌍**(0,1 / 2,3 / 4,5 / 6,7)에 배치한다.
#
# 두 가지를 지킨다:
#
# 1) **쌍을 쪼개지 않는다.** DDP 는 매 스텝 동기화하므로 두 랭크가 부하가 다른 GPU 에
#    앉으면 느린 쪽에 맞춰 돈다. 초판은 GPU 를 독립적으로 둘 골라서 (2,5) 같은
#    엇갈린 배치가 나왔다. NVLink 토폴로지상으로도 인접 쌍이 유리하다.
#
# 2) **claim 파일로 컨텍스트 지연을 넘는다.** 새 잡의 CUDA 컨텍스트가 nvidia-smi 에
#    보이기까지 60~90초 걸린다. 그 사이에 다음 잡을 띄우면 같은 쌍을 또 고른다
#    (2026-09-27 에 iid30/iid60 이 둘 다 4,5 로 갔다). 띄우는 즉시 파일로 선점한다.
#
# 동거(쌍당 2잡) 실측: 단독 쌍 util 55% / 동거 쌍 88%. 배치 16 이 12.6GB 이므로
# 32GB V100 에 2잡이 들어간다. 쌍당 2잡을 상한으로 둔다.
set -u
name=${1:?사용법: $0 <이름> <매니페스트> <포트> <증강: none|std|strong> [추가인자...]}
manifest=${2:?매니페스트}
port=${3:?포트}
aug=${4:?증강을 명시할 것: none | std | strong}
shift 4

# 증강을 **필수 인자**로 받는다. lerobot 기본값이 enable=False 인데, 이걸 안 주고
# 「기본 증강이 들어갔다」고 문서에 적었다가 세 런(iid30/iid60/mix_iid)을 잘못
# 라벨링했다 (2026-09-27). 산출물 config 로 역검증해 잡았다.
case "$aug" in
  none)   AUG=(--dataset.image_transforms.enable=false) ;;
  std)    AUG=(--dataset.image_transforms.enable=true) ;;   # 6개 중 3개, 고정 순서
  strong) AUG=(--dataset.image_transforms.enable=true
               --dataset.image_transforms.max_num_transforms=6
               --dataset.image_transforms.random_order=true) ;;
  *) echo "⛔ 증강은 none|std|strong 중 하나"; exit 1 ;;
esac

CLAIM=/raid/kiro-ai/gpu_claims
mkdir -p "$CLAIM"
# 죽은 claim 청소
for f in "$CLAIM"/*; do
  [[ -e "$f" ]] || continue
  pid=$(cat "$f" 2>/dev/null)
  kill -0 "$pid" 2>/dev/null || rm -f "$f"
done

# 쌍별 잡 수 = 실제로 보이는 프로세스 + 아직 안 보이는 claim
declare -A cnt
for p in 0 1 2 3; do cnt[$p]=0; done
while read -r uuid; do
  i=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | grep -F "$uuid" | cut -d, -f1 | tr -d ' ')
  [[ -n "$i" ]] && cnt[$((i/2))]=$(( ${cnt[$((i/2))]} + 1 ))
done < <(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader)
for p in 0 1 2 3; do cnt[$p]=$(( ${cnt[$p]} / 2 )); done          # 랭크 2개 = 잡 1개
# claim 은 **아직 nvidia-smi 에 안 보이는 잡만** 센다. 컨텍스트가 뜨면 실제
# 프로세스로 세어지므로 claim 을 그대로 두면 이중 계수가 된다 (2026-09-27 실측:
# 쌍2 가 2잡인데 4 로 세어져 런처가 거부했다).
#
# 초판은 「180초면 컨텍스트가 뜬다」는 시간 TTL 로 처리했는데 **또 틀렸다**
# (2026-09-28: 100초 만에 떠서 exp_mix_std_s2 가 거부당했다). 컨텍스트가 뜨는
# 시간은 디스크 부하에 따라 수십 초~수 분으로 흔들린다 -- 시간으로 맞출 수 없다.
# 그래서 **실제로 보이는지**를 본다: claim 의 런처 pid 를 조상으로 갖는 프로세스가
# nvidia-smi 에 있으면 이미 세어졌으므로 claim 을 지운다. 시간 TTL 은 런처가
# 죽었는데 파일만 남은 경우의 안전망으로만 남긴다(1시간).
mapfile -t GPU_PIDS < <(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
is_visible() {                      # $1 = 런처 pid. 자손이 GPU 를 잡고 있으면 0
  local want=$1 q ppid
  for q in "${GPU_PIDS[@]}"; do
    q=${q// /}
    while [[ -n "$q" && "$q" != 1 && "$q" != 0 ]]; do
      [[ "$q" == "$want" ]] && return 0
      ppid=$(awk '{print $4}' "/proc/$q/stat" 2>/dev/null) || break
      q=$ppid
    done
  done
  return 1
}
for f in "$CLAIM"/pair*; do
  [[ -e "$f" ]] || continue
  age=$(( $(date +%s) - $(stat -c %Y "$f") ))
  if (( age > 3600 )); then rm -f "$f"; continue; fi        # 안전망
  if is_visible "$(cat "$f" 2>/dev/null)"; then rm -f "$f"; continue; fi
  p=$(basename "$f" | sed 's/pair\([0-9]\).*/\1/')
  cnt[$p]=$(( ${cnt[$p]} + 1 ))
done

best=-1; bn=99
for p in 0 1 2 3; do (( ${cnt[$p]} < bn )) && { bn=${cnt[$p]}; best=$p; }; done
(( bn >= 2 )) && { echo "⛔ 모든 쌍이 2잡이다 (현재: ${cnt[0]} ${cnt[1]} ${cnt[2]} ${cnt[3]})"; exit 1; }
g="$((best*2)),$((best*2+1))"

out=/raid/kiro-ai/outputs/act/$name
[[ -d "$out" ]] && { echo "⛔ $out 이 이미 있다"; exit 1; }
mkdir -p /raid/kiro-ai/logs/act

CUDA_VISIBLE_DEVICES=$g nohup uv run accelerate launch --multi_gpu --num_processes=2 \
  --main_process_port="$port" scripts/train_multi.py \
  --multi.manifest="configs/datasets/${manifest}.json" \
  --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=30 --policy.n_action_steps=30 \
  --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 \
  "${AUG[@]}" \
  --output_dir="$out" \
  --batch_size=16 --save_freq=10000 --steps=20000 --wandb.enable=false \
  "$@" >>"/raid/kiro-ai/logs/act/$name.log" 2>&1 &
echo $! > "$CLAIM/pair${best}_${name}"
echo "$name -> GPU $g (쌍 $best, 기존 $bn잡) · $manifest · 증강 $aug"
