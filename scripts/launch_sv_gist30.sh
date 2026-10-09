#!/bin/bash
# 레포 고정본. 정책 선정 맞대기의 VLA 팔 — 큐 J18 (lerobot_trossen docs/model_selection_1009.md §1·§2).
# SmolVLA(`lerobot/smolvla_base`, 비전 동결·expert 학습 = 기본값)를 ACT 팔 J14 와 **같은 데이터**로 굽는다:
# `all11_tr_nohot_gist30.json` = `all11_tr_hot_gist30.json` 에서 `task_onehot` 만 뺀 사본(우리 11항목 1.0 + GIST 합 0.43, 같은 분할,
# GIST 항목 지시문도 우리 문장으로 고정). 유효 배치 32(8장×4) · 60K = J14 와 같은 샘플 수. 증강 끔 · fp32(V100 은 fp16 에서 죽는다) —
# 둘 다 J14 와 같게. LR 은 SmolVLA 기본(peak 1e-4 · warmup 1K)에 decay 만 60K 로(기본 30K 면 뒤 절반이 바닥 lr). 시드 1000 하나.
# J14 가 GPU 8장을 다 쓰므로 그 뒤에. 새 레시피·60K 라 /preflight · codex 검토 뒤 띄운다(host.md ④). 먼저 SMOKE=1 로 20스텝.
# 사용: MIN_FREE_MIB=15000 scripts/launch_sv_gist30.sh          (본런)
#       SMOKE=1 MIN_FREE_MIB=15000 scripts/launch_sv_gist30.sh  (20스텝 스모크, 출력 _smoke 접미사, 메모리·step 시간만 본다)
set -e
cd /home/kiro-ai/NAJY/trossen-ai-simulation
mkdir -p /raid/kiro-ai/logs/smolvla /raid/kiro-ai/outputs/smolvla
MAN=all11_tr_nohot_gist30; SEED=1000; PORT=30051
STEPS=60000; SAVE=15000; d=sv_all11_gist30_s${SEED}
EXTRA=""
if [ "${SMOKE:-0}" = 1 ]; then STEPS=20; SAVE=20; d=${d}_smoke; EXTRA="--log_freq=5"; fi
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --policy.scheduler_decay_steps=60000 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=$SAVE --steps=$STEPS --wandb.enable=false --batch_size=4 $EXTRA"
GPUS="GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6,GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211,GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe"
[ -e /raid/kiro-ai/outputs/smolvla/$d ] && { echo "이미 있음: $d"; exit 1; }
[ -e /raid/kiro-ai/logs/smolvla/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
[ -f configs/datasets/$MAN.json ] || { echo "매니페스트 없음: $MAN"; exit 1; }
ss -ltn 2>/dev/null | grep -q ":$PORT " && { echo "포트 $PORT 사용 중"; exit 1; }
for u in ${GPUS//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
  || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done
SHA=$(git rev-parse --short HEAD)
echo "=== launch $(date -Is) git $SHA manifest configs/datasets/$MAN.json sha256 $(sha256sum configs/datasets/$MAN.json | cut -c1-16)" >> /raid/kiro-ai/logs/smolvla/$d.log
RUN="uv run accelerate launch --multi_gpu --num_processes=8 --mixed_precision=no \
  --main_process_port=$PORT $COMMON --multi.manifest=configs/datasets/$MAN.json --seed=$SEED \
  --output_dir=/raid/kiro-ai/outputs/smolvla/$d"
if [ "${SMOKE:-0}" = 1 ]; then
  # 스모크는 앞에서 끝까지 돈다 — 끝나면 step 시간·GPU 피크를 보고 _smoke 산출물은 지운다(재생성 가능)
  CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1 $RUN >> /raid/kiro-ai/logs/smolvla/$d.log 2>&1 \
    || { echo "!! 스모크 실패"; tail -20 /raid/kiro-ai/logs/smolvla/$d.log; exit 1; }
  L=/raid/kiro-ai/logs/smolvla/$d.log; grep -E "step:|num_learnable_params|num_frames|Weighted sampling" $L | tail -8
  for k in "step:" "num_learnable_params" "num_frames=6,461,644|num_frames=6461644" "Weighted sampling active"; do
    grep -qE "$k" $L || { echo "!! 스모크 로그에 「$k」 줄이 없다 — 역검증 실패"; exit 1; }; done
  exit 0
fi
CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1 nohup $RUN >> /raid/kiro-ai/logs/smolvla/$d.log 2>&1 &
pid=$!; echo "$d -> 8장 port $PORT (pid $pid)"
sleep 60
kill -0 $pid 2>/dev/null || { echo "!! $d 가 60 s 안에 죽었다"; tail -5 /raid/kiro-ai/logs/smolvla/$d.log; exit 1; }
grep -qE "Traceback|SystemExit|Error:" /raid/kiro-ai/logs/smolvla/$d.log && { echo "!! $d 로그에 오류"; tail -5 /raid/kiro-ai/logs/smolvla/$d.log; exit 1; }
exit 0
