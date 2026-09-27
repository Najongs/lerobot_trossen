#!/usr/bin/env bash
# ACT 실험을 DDP 2장으로 띄운다. **GPU 를 여유 메모리로 고른다.**
#
# 2026-09-27: GPU 번호를 손으로 박다가 exp_ho_ep60 과 exp_ho_iid 를 같은 0,1 에
# 얹고 6,7 을 놀렸다. 전역 규칙("GPU 는 util 이 아니라 남은 메모리로 고른다")을
# 지키지 않은 대가다. 이 스크립트가 그 실수를 막는다.
#
# --pack 을 주면 이미 잡이 있는 GPU 에도 얹는다 (동거). 실측(2026-09-27):
#   단독 쌍  util 32~35% / 97~99%  <- 한쪽이 DDP 동기화로 논다
#   동거 쌍  util 89% / 99%        <- 그 틈을 다른 잡이 메운다
# 배치 16 이 12.6GB 이므로 32GB V100 에 2잡까지 들어간다.
set -u
name=${1:?사용법: $0 <이름> <매니페스트> <포트> [--pack] [추가인자...]}
manifest=${2:?매니페스트 이름}
port=${3:?main_process_port}
shift 3
pack=0; [[ "${1:-}" == "--pack" ]] && { pack=1; shift; }

need=$(( pack ? 13000 : 26000 ))   # 동거면 13GB, 단독이면 여유 26GB 이상인 GPU
mapfile -t cand < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
  | awk -F', *' -v n="$need" '$2 >= n {print $2" "$1}' | sort -rn | awk '{print $2}')
(( ${#cand[@]} < 2 )) && { echo "⛔ 여유 ${need}MiB 이상인 GPU 가 2장 미만이다"; exit 1; }
g="${cand[0]},${cand[1]}"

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
  --output_dir="$out" \
  --batch_size=16 --save_freq=10000 --steps=20000 --wandb.enable=false \
  "$@" >>"/raid/kiro-ai/logs/act/$name.log" 2>&1 &
echo "$name -> GPU $g ($( [[ $pack == 1 ]] && echo 동거 || echo 단독 )) · $manifest"
