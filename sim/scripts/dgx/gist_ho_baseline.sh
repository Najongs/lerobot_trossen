#!/bin/bash
# GIST 홀드아웃(다른 현장) 시작 프레임에서 우리 데이터만 본 모델이 얼마나 출발하나 — GIST 혼합 런의 대조 기준선. GPU 1.
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim; export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91
OUT=/raid/kiro-ai/eval; LOG=$OUT/gist_ho_baseline.log; : > $LOG
run(){ echo "### $*" | tee -a $LOG; timeout 3000 uv run --no-sync python "$@" 2>&1 | grep -v "Loading weights\|^$" | tee -a $LOG; }
echo "=== GIST holdout baseline $(date -Is)" | tee -a $LOG
run scripts/start_chunk_check.py --checkpoint /raid/kiro-ai/hub/NAJY_act_all11_c100_m1_27D_60k_s2000 --manifest-dir configs/datasets/gist_ho --out $OUT/STARTCHUNK_gistho_c100_m1_60k_s2000.json
run scripts/start_chunk_check.py --checkpoint /raid/kiro-ai/outputs/act/exp_all11_c100_m1_long_s1000/checkpoints/060000/pretrained_model --manifest-dir configs/datasets/gist_ho --out $OUT/STARTCHUNK_gistho_c100_m1_60k_s1000.json
run scripts/start_chunk_check.py --checkpoint /raid/kiro-ai/outputs/act/exp_all11_c100_drop_prog_long_s1000/checkpoints/060000/pretrained_model --manifest-dir configs/datasets/gist_ho --out $OUT/STARTCHUNK_gistho_c100_drop_prog_60k_s1000.json
echo "=== DONE $(date -Is)" | tee -a $LOG
