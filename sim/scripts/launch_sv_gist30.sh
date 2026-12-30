#!/bin/bash
# 레포 고정본. 정책 선정 맞대기의 VLA 팔 — 큐 J18 (lerobot_trossen docs/model_selection_1009.md §1·§2).
# SmolVLA(`lerobot/smolvla_base`, 비전 동결·expert 학습 = 기본값)를 ACT 팔 J14 와 **같은 데이터**로 굽는다:
# `all11_tr_nohot_gist30.json` = `all11_tr_hot_gist30.json` 에서 `task_onehot` 만 뺀 사본(우리 11항목 weight 1.0 + GIST 16항목
# 태스크별 합 0.43 → 전체 4.73/(11+4.73) ≈ 30%, 같은 분할, GIST 항목 지시문도 우리 문장으로 고정). 유효 배치 32(8장×4) · 60K = J14 와
# 같은 샘플 수. 증강 끔 — J14 와 같게. `--mixed_precision=no`(autocast 없음): V100 은 fp16 에서 SmolVLA 가 죽는다. **주의(codex 10/10)**:
# 이 경로(`--policy.type=smolvla --policy.pretrained_path`)에서 학습되는 expert 96.6M 은 lerobot 기본대로 **bf16 가중치**로 만들어지고
# 나머지 3.3M 만 fp32 다 — ACT(fp32)와 「정밀도 같음」 이 아니다. fp32 로 맞추려면 train_multi 에 policy.float() 가 필요(사용자 결정).
# LR 은 SmolVLA 기본(peak 1e-4 · warmup 1K)에 decay 만 60K 로(기본 30K 면 뒤 절반이 바닥 lr). 시드 1000 하나.
# 사용: MIN_FREE_MIB=15000 scripts/launch_sv_gist30.sh          (본런, nohup, 첫 step 줄까지 최대 15 분 기다려 생존 확인)
#       MIN_FREE_MIB=15000 scripts/launch_sv_gist30.sh smoke    (260 스텝 포그라운드 — 첫 recycle(≈250 step)·저장 1회·GPU 피크·step 시간을 재고
#                                                                 로그 값 검사 뒤 _smoke 산출물은 지운다, 로그만 .smoke-<ts> 로 남김)
#       MIN_FREE_MIB=15000 scripts/launch_sv_gist30.sh resume   (checkpoints/last 에서 이어받기 — 정규화 통계는 체크포인트 것이 쓰인다)
# 기대값(스모크가 검사): num_learnable_params=99880992 · Effective batch size: 4 x 8 = 32 · num_frames=6,461,644(J14 와 같음) ·
# Weighted sampling active · Missing/Unexpected key 0 · `falling back to whole-dataset stats` 0.
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/smolvla /raid/kiro-ai/outputs/smolvla
MODE=${1:-main}; case $MODE in main|smoke|resume) ;; *) echo "인자는 smoke|resume 또는 없음"; exit 1;; esac
MAN=all11_tr_nohot_gist30; SEED=1000; PORT=30051
STEPS=60000; SAVE=15000; d=sv_all11_gist30_s${SEED}
EXTRA=""
if [ $MODE = smoke ]; then STEPS=260; SAVE=260; d=${d}_smoke; EXTRA="--log_freq=20"; fi
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --policy.scheduler_decay_steps=60000 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=$SAVE --steps=$STEPS --wandb.enable=false --batch_size=4 $EXTRA"
GPUS="GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6,GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211,GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe"
OUT=/raid/kiro-ai/outputs/smolvla/$d; LOG=/raid/kiro-ai/logs/smolvla/$d.log
[ -f configs/datasets/$MAN.json ] || { echo "매니페스트 없음: $MAN"; exit 1; }
if [ $MODE = resume ]; then
  CK=$OUT/checkpoints/last/pretrained_model/train_config.json
  [ -f "$CK" ] || { echo "이어받을 체크포인트가 없다: $CK"; exit 1; }
  echo "resume: $(cat $OUT/checkpoints/last/training_state/training_step.json 2>/dev/null)"
else
  [ -e $OUT ] && { echo "이미 있음: $d"; exit 1; }
  [ -e $LOG ] && { echo "로그가 이미 있음: $d"; exit 1; }
fi
ss -ltn 2>/dev/null | grep -q ":$PORT " && { echo "포트 $PORT 사용 중"; exit 1; }
for u in ${GPUS//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
  || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done
SHA=$(git rev-parse --short HEAD)
echo "=== launch($MODE) $(date -Is) git $SHA manifest configs/datasets/$MAN.json sha256 $(sha256sum configs/datasets/$MAN.json | cut -c1-16)" >> $LOG
if [ $MODE = resume ]; then
  RUN="uv run accelerate launch --multi_gpu --num_processes=8 --mixed_precision=no --main_process_port=$PORT \
    $COMMON --config_path=$CK --resume=true --steps=$STEPS"
else
  RUN="uv run accelerate launch --multi_gpu --num_processes=8 --mixed_precision=no --main_process_port=$PORT \
    $COMMON --multi.manifest=configs/datasets/$MAN.json --seed=$SEED --output_dir=$OUT"
fi
if [ $MODE = smoke ]; then
  PEAK=/raid/kiro-ai/logs/smolvla/$d.peak
  ( while true; do nvidia-smi --id=$GPUS --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1; sleep 2; done ) > $PEAK 2>/dev/null &
  SP=$!
  CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1 $RUN >> $LOG 2>&1 || { kill $SP 2>/dev/null; echo "!! 스모크 실패"; tail -20 $LOG; exit 1; }
  kill $SP 2>/dev/null || true
  echo "--- 스모크 로그 요약"; grep -E "step:|num_learnable_params|num_frames|Weighted sampling|Effective batch|recycle" $LOG | tail -10 | cut -c1-150
  fail=0
  for k in "step:260" "num_learnable_params=99880992" "Effective batch size: 4 x 8 = 32" "num_frames=6,?461,?644" "Weighted sampling active" "recycle"; do
    grep -qE "$k" $LOG || { echo "!! 로그에 「$k」 가 없다 — 역검증 실패"; fail=1; }; done
  for k in "Missing key" "Unexpected key" "falling back to whole-dataset stats" "Traceback" "out of memory"; do
    grep -q "$k" $LOG && { echo "!! 로그에 「$k」 가 있다"; fail=1; }; done
  [ -f $OUT/checkpoints/000260/pretrained_model/model.safetensors ] || { echo "!! 260 체크포인트가 없다"; fail=1; }
  echo "GPU 피크(장당 최대, MiB): $(sort -n $PEAK | tail -1)   step 시간: $(grep 'step:' $LOG | tail -1 | grep -o 'updt_s:[0-9.]*')   첫 step 까지: $(grep -m1 '=== launch' $LOG | cut -c17-35) → $(grep -m1 'step:' $LOG | cut -c6-24)"
  python3 - "$OUT" <<'PY'
import json,sys,glob; p=glob.glob(sys.argv[1]+'/checkpoints/000260/pretrained_model/config.json')
c=json.load(open(p[0])) if p else {}; print("저장 config:", c.get('type'), "chunk", c.get('chunk_size'), "state", (c.get('input_features') or {}).get('observation.state',{}).get('shape'), "action", (c.get('output_features') or {}).get('action',{}).get('shape'))
PY
  mv $LOG /raid/kiro-ai/logs/smolvla/$d.log.smoke-$(date +%H%M); rm -f $PEAK; rm -rf $OUT
  [ $fail = 0 ] && echo "스모크 OK — _smoke 산출물 삭제, 로그는 $d.log.smoke-* 에" || { echo "스모크 역검증 실패 — 위 !! 줄"; exit 1; }
  exit 0
fi
CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1 nohup $RUN >> $LOG 2>&1 &
pid=$!; echo "$d ($MODE) -> 8장 port $PORT (pid $pid)"
# 첫 step 줄이 나올 때까지 최대 15 분(데이터셋 27개 로드) — 그 전에 죽거나 오류 줄이 찍히면 실패
for i in $(seq 1 90); do
  sleep 10
  kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $LOG; exit 1; }
  grep -qE "Traceback|SystemExit|Error:|out of memory" $LOG && { echo "!! $d 로그에 오류"; tail -5 $LOG; exit 1; }
  grep -q "step:" $LOG && break
done
grep -q "step:" $LOG || { echo "!! 15 분 안에 첫 step 이 안 나왔다 — 살펴봐라(pid $pid 는 그대로 둠)"; exit 1; }
grep -E "num_learnable_params|Effective batch|num_frames|Weighted sampling" $LOG | cut -c1-120
exit 0
