#!/bin/bash
# 청크 100 런 15K 채점 — start_chunk_check(first·trim) + cond_diag both + 출발·끝·진행도(17D 인 런만). 로봇 무접촉.
# 사용: score15k_c100.sh <run> <GPU UUID>
set -u
RUN=$1; GPU=$2; STEP=$(printf "%06d" "${3:-15000}"); K=$((10#$STEP/1000))k; T=${RUN#exp_all11_}
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU
E=/raid/kiro-ai/outputs/act/$RUN/checkpoints/$STEP/pretrained_model
OUT=/raid/kiro-ai/eval; LOG=$OUT/score${K}_${T}.log; : > $LOG
[ -f $E/config.json ] || { echo "no checkpoint $E" | tee -a $LOG; exit 1; }
echo "=== score $K $RUN $(date -Is) ckpt=$E code=$(git rev-parse --short HEAD)" | tee -a $LOG
run(){ echo "### $*" | tee -a $LOG; timeout 2400 uv run --no-sync python "$@" 2>&1 | grep -v "Loading weights\|^$" | tee -a $LOG; }
echo "=== 1) start_chunk_check first (시작 프레임, h30·h100)" | tee -a $LOG
run scripts/start_chunk_check.py --checkpoint $E --out $OUT/STARTCHUNK_${T}_${K}_first.json
echo "=== 2) start_chunk_check trim (t_on−10, trim_idle 레시피의 적합도)" | tee -a $LOG
run scripts/start_chunk_check.py --checkpoint $E --anchor trim --out $OUT/STARTCHUNK_${T}_${K}_trim.json
echo "=== 3) stage_cond_diag both" | tee -a $LOG
run scripts/stage_cond_diag.py --checkpoint $E --swap-carrier both --out $OUT/HOT_diag_${T}_${K}_both.json
echo "=== 4) stage_start_check" | tee -a $LOG
run scripts/stage_start_check.py --checkpoint $E --reset-poses configs/reset_poses_candidate.json --out $OUT/START_check_${T}_${K}.json
echo "=== 5) end_stationary (0)" | tee -a $LOG
run scripts/end_stationary_check.py $E 0
if python3 -c "import json,sys; c=json.load(open('$E/config.json')); sys.exit(0 if c['output_features']['action']['shape'][0]==17 else 1)"; then
  echo "=== 6) progress_check" | tee -a $LOG; run scripts/progress_check.py --checkpoint $E --out $OUT/PROG_${T}_${K}.json
fi
echo "=== DONE $(date -Is)" | tee -a $LOG
