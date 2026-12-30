#!/bin/bash
# 레포 고정본(codex 지적: 재현성). 실행은 사용자 승인 뒤 -- **이 스크립트를 지금 돌리지 말 것.**
# 3라운드 후보: 영상 모달리티 드롭아웃 (docs §94.10) -- `launch_tph_env.sh` 와 **완전히 같은 설정**,
# 매니페스트·출력 이름만 교체. 2라운드(`exp_all11_tph_env_s*`)가 GPU 8장을 쓰고 있으므로
# **그 런이 끝난 뒤에** 띄운다.
#
# 사용: scripts/launch_tph_env_drop.sh [drop30|dropall30]   (기본 drop30)
#   drop30     = {"observation.images.cam_high": 0.3}  -- 상단 카메라만 가린다
#   dropall30  = {"all": 0.3}                          -- 세 카메라를 한 번의 동전으로 같이
set -e
SUF="${1:-drop30}"
case "$SUF" in
  drop30|dropall30) ;;
  *) echo "첫 인자는 drop30 또는 dropall30 이어야 한다 (받은 값: $SUF)"; exit 1;;
esac
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
MANIFEST="configs/datasets/all11_tr_hot_tph_env_${SUF}.json"
[ -f "$MANIFEST" ] || { echo "매니페스트가 없다: $MANIFEST"; exit 1; }
TAG="exp_all11_tph_env_${SUF}"
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.manifest=$MANIFEST --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=30 --policy.n_action_steps=30 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=120000 --wandb.enable=false"
for d in ${TAG}_s1000 ${TAG}_s2000; do [ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }; done
SHA=$(git rev-parse --short HEAD); for d in ${TAG}_s1000 ${TAG}_s2000; do echo "=== launch $(date -Is) git $SHA manifest $MANIFEST" >> /raid/kiro-ai/logs/act/$d.log; done
# s1000: GPU 0-3 (UUID), 4 x batch 8
CUDA_VISIBLE_DEVICES=GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6 \
HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=4 --main_process_port=29961 $COMMON \
  --batch_size=8 --seed=1000 --output_dir=/raid/kiro-ai/outputs/act/${TAG}_s1000 >> /raid/kiro-ai/logs/act/${TAG}_s1000.log 2>&1 &
echo "${TAG}_s1000 -> GPU 0-3 (pid $!)"
sleep 45
# s2000: GPU 4-7 (UUID), 4 x batch 8 -- s1000 과 완전히 같은 설정
CUDA_VISIBLE_DEVICES=GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211,GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe \
HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=4 --main_process_port=29962 $COMMON \
  --batch_size=8 --seed=2000 --output_dir=/raid/kiro-ai/outputs/act/${TAG}_s2000 >> /raid/kiro-ai/logs/act/${TAG}_s2000.log 2>&1 &
echo "${TAG}_s2000 -> GPU 4-7 (pid $!)"
