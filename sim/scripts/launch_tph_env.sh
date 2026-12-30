#!/bin/bash
# 레포 고정본(codex 지적: 재현성). 실행은 사용자 승인 뒤. GPU 는 DGX_1 UUID 고정(host.md: 0-3 / 4-7, 5·6 은 ollama 가 쓸 수 있음).
# 2라운드 env_state 단계 토큰 본선 2런 (docs §94.7) -- launch_tph.sh 와 **완전히 같은 설정**,
# 매니페스트·출력 이름만 교체. 실행하지 말 것 (승인 후 사용자가 띄운다).
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.manifest=configs/datasets/all11_tr_hot_tph_env.json --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=30 --policy.n_action_steps=30 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=120000 --wandb.enable=false"
for d in exp_all11_tph_env_s1000 exp_all11_tph_env_s2000; do [ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }; done
SHA=$(git rev-parse --short HEAD); for d in exp_all11_tph_env_s1000 exp_all11_tph_env_s2000; do echo "=== launch $(date -Is) git $SHA manifest configs/datasets/all11_tr_hot_tph_env.json" >> /raid/kiro-ai/logs/act/$d.log; done
# s1000: GPU 0-3 (UUID), 4 x batch 8
CUDA_VISIBLE_DEVICES=GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6 \
HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=4 --main_process_port=29951 $COMMON \
  --batch_size=8 --seed=1000 --output_dir=/raid/kiro-ai/outputs/act/exp_all11_tph_env_s1000 >> /raid/kiro-ai/logs/act/exp_all11_tph_env_s1000.log 2>&1 &
echo "s1000 -> GPU 0-3 (pid $!)"
sleep 45
# s2000: GPU 4-7 (UUID), 4 x batch 8 -- s1000 과 완전히 같은 설정
CUDA_VISIBLE_DEVICES=GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211,GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe \
HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=4 --main_process_port=29952 $COMMON \
  --batch_size=8 --seed=2000 --output_dir=/raid/kiro-ai/outputs/act/exp_all11_tph_env_s2000 >> /raid/kiro-ai/logs/act/exp_all11_tph_env_s2000.log 2>&1 &
echo "s2000 -> GPU 4-7 (pid $!)"
