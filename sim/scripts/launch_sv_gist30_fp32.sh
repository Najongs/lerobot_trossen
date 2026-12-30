#!/bin/bash
# 레포 고정본. 큐 J37a·J37 — SmolVLA 를 **fp32 로** 다시 굽는다 (사용자 10/12 「순차적으로 다 진행」, sim §94.49).
# 이유: lerobot 0.4.1 SmolVLA 는 VLM 텍스트·expert 를 bf16 가중치로 만들고 AdamW 가 bf16 을 직접 갱신한다(fp32 마스터 없음).
#   J18 실측: 45K→60K(lr ≈1.7e-5→2.5e-6) 동안 expert bf16 원소의 10% 만 값이 바뀜(15K→30K 56%, fp32 파라미터는 늘 100%).
#   → VLM 을 lr 1e-5 로 풀면 bf16 그대로는 사실상 학습되지 않는다. 학습만 fp32(`--multi.policy-fp32`), 업로드 전 J18 과 같은
#   텐서별 dtype 배치로 변환(scripts/sv_to_deploy_dtype.py)한다.
# 변형:
#   a  (J37a) = J18 + fp32. expert 만 학습 — 「고친 J18」, 실기 #12 와 짝.          기대 num_learnable_params=99880992
#   q  (J38)  = J37a + ActionQuery 64 (`--multi.action-queries=64`, scripts/smolvla_action_query.py — VLA-Adapter ②, VLM 동결).
#               기대 99942432 = J37a + 64×960. 로봇은 lerobot_trossen 플러그인의 같은 파일이 load hook 을 건다
#   u  (J37)  = J37a + `--policy.train_expert_only=false`(VLM 텍스트 언프리즈, 마지막 층·norm·lm_head 는 lerobot 이 동결,
#               비전은 동결 유지) + `--multi.vlm-lr=1e-5`(VLM 그룹만; expert 는 1e-4 그대로).   기대 316304352 (스모크 10/12 실측:
#               rest 99,880,992 = J18 그대로 · vlm 216,423,360. lerobot 의 「마지막 층·norm 동결」 패턴 `text_model.model.layers.15.` 이
#               실제 이름 `…text_model.layers.15.` 과 안 맞아 그 층 9,832,320 + norm 960 이 학습 쪽 — 기울기가 안 와도 DDP
#               find_unused_parameters=True 라 무해, 그대로 둔다)
# 나머지는 J18(`launch_sv_gist30.sh`)과 같다: smolvla_base, all11_tr_nohot_gist30, 60K, decay 60K, 증강 끔, --mixed_precision=no, 시드 1000,
#   유효 배치 32. GPU 는 4장(0·2·6·7, 0·2 는 다른 프로젝트 상주 2.2·11 GB)×8 이 기본. 메모리가 안 되면 NPROC=8 BATCH=4 GPUS=<8장>.
# fp32 는 **학습 파라미터만** 올린다(동결 VLM 텍스트는 bf16 그대로 — J37a 가 J18 과 갱신 정밀도만 다르게). resume 은 lerobot 이
#   bf16 모델에 체크포인트를 복사하며 반올림하므로 train_multi 가 fp32 원본을 다시 싣는다(로그 「fp32 원본 재적재 N」, codex 10/12).
# 사용: MIN_FREE_MIB=15000 scripts/launch_sv_gist30_fp32.sh <a|u> [smoke|resume]
#       smoke  = 60 step 저장 → 그 체크포인트에서 80 step 까지 재개(재적재 검사) → 산출물 삭제
#       resume = checkpoints/last 에서 이어받기 (같은 플래그를 다시 준다 — argv 플래그는 train_config 에 안 남는다)
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/smolvla /raid/kiro-ai/outputs/smolvla
V=${1:?변형 a·u·q}; MODE=${2:-main}
case $V in a) EXTRA_V="" ; NPAR=99880992; TAG=fp32 ;;
           u) EXTRA_V="--policy.train_expert_only=false --multi.vlm-lr=1e-5"; NPAR=316304352; TAG=fp32_unfreeze ;;
           q) EXTRA_V="--multi.action-queries=64"; NPAR=99942432; TAG=fp32_aq64 ;;
           *) echo "변형은 a|u|q"; exit 1;; esac
case $MODE in main|smoke|resume) ;; *) echo "둘째 인자는 smoke|resume 또는 없음"; exit 1;; esac
MAN=all11_tr_nohot_gist30; SEED=1000; PORT=${PORT:-$([ $V = a ] && echo 30071 || echo 30072)}
NPROC=${NPROC:-4}; BATCH=${BATCH:-8}
GPUS=${GPUS:-GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe}
[ $(( NPROC * BATCH )) = 32 ] || { echo "유효 배치가 32 가 아니다 (${NPROC}×${BATCH})"; exit 1; }
[ $(echo $GPUS | tr ',' '\n' | wc -l) = $NPROC ] || { echo "GPU 수가 NPROC=$NPROC 와 다르다"; exit 1; }
STEPS=60000; SAVE=15000; d=sv_all11_gist30_${TAG}_s${SEED}; LOGF=""
if [ $MODE = smoke ]; then STEPS=60; SAVE=60; d=${d}_smoke; LOGF="--log_freq=10"; fi
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 --multi.policy-fp32=true \
  --policy.type=smolvla --policy.pretrained_path=lerobot/smolvla_base --policy.device=cuda --policy.push_to_hub=false \
  --policy.scheduler_decay_steps=60000 $EXTRA_V \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=$SAVE --steps=$STEPS --wandb.enable=false --batch_size=$BATCH $LOGF"
OUT=/raid/kiro-ai/outputs/smolvla/$d; LOG=/raid/kiro-ai/logs/smolvla/$d.log
[ -f configs/datasets/$MAN.json ] || { echo "매니페스트 없음: $MAN"; exit 1; }
CK=$OUT/checkpoints/last/pretrained_model/train_config.json
if [ $MODE = resume ]; then [ -f $CK ] || { echo "이어받을 체크포인트가 없다: $CK"; exit 1; }
else [ -e $OUT ] && { echo "이미 있음: $d"; exit 1; }; [ -e $LOG ] && { echo "로그가 이미 있음: $d"; exit 1; }; fi
ss -ltn 2>/dev/null | grep -q ":$PORT " && { echo "포트 $PORT 사용 중"; exit 1; }
for u in ${GPUS//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
  || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done
[ -z "$(git status --porcelain scripts/train_multi.py scripts/launch_sv_gist30_fp32.sh)" ] || { echo "train_multi.py/런처가 커밋 안 됐다 — SHA 기록이 거짓이 된다"; exit 1; }
SHA=$(git rev-parse --short HEAD)
echo "=== launch($V $MODE) $(date -Is) git $SHA manifest configs/datasets/$MAN.json sha256 $(sha256sum configs/datasets/$MAN.json | cut -c1-16) nproc $NPROC batch $BATCH" >> $LOG
RUN="uv run accelerate launch --multi_gpu --num_processes=$NPROC --mixed_precision=no --main_process_port=$PORT \
  $COMMON --multi.manifest=configs/datasets/$MAN.json --seed=$SEED --output_dir=$OUT"
RUN_R="uv run accelerate launch --multi_gpu --num_processes=$NPROC --mixed_precision=no --main_process_port=$PORT \
  $COMMON --multi.manifest=configs/datasets/$MAN.json --config_path=$CK --resume=true"
[ $MODE = resume ] && RUN=$RUN_R
check_log() {  # 역검증 — 값으로
  local f=0
  for k in "num_learnable_params=$NPAR" "Effective batch size: $BATCH x $NPROC = 32" "Weighted sampling active" "policy_fp32 active"; do
    grep -qE "$k" $LOG || { echo "!! 로그에 「$k」 가 없다"; f=1; }; done
  if [ $MODE = resume ]; then tail -n +$START $LOG | grep -qE "fp32 원본 재적재 [1-9]" || { echo "!! resume 인데 fp32 원본 재적재가 0"; f=1; }
  else grep -m1 "policy_fp32 active" $LOG | grep -q "재적재 0 텐서" || { echo "!! 새 시작인데 재적재가 0 이 아니다"; f=1; }; fi
  if [ $V = q ]; then  # 현재 구간만 본다 -- resume 에서 이전 구간 줄로 통과하지 않게 (codex 10/12)
    want=$([ $MODE = resume ] && echo "체크포인트에서 실음" || echo "새로 붙임")
    tail -n +$START $LOG | grep "action_queries active: (64, 960)" | grep -q "$want" || { echo "!! 이번 구간에 action_queries (64, 960) $want 줄이 없다"; f=1; }
    [ $MODE = resume ] && { tail -n +$START $LOG | grep -q "action_query verify OK: 64" || { echo "!! resume 인데 verify OK 줄이 없다"; f=1; }; }
  fi
  if [ $V = u ]; then grep -q "vlm_lr active" $LOG || { echo "!! vlm_lr active 줄이 없다"; f=1; }
  else grep -q "vlm_lr active" $LOG && { echo "!! a 변형인데 vlm_lr 이 켜졌다"; f=1; }; fi
  for k in "Missing key" "Unexpected key" "falling back to whole-dataset stats" "aggregation failed"; do
    grep -q "$k" $LOG && { echo "!! 로그에 「$k」 가 있다"; f=1; }; done
  return $f
}
START=$(( $(wc -l < $LOG) ))
if [ $MODE = smoke ]; then
  PEAK=/raid/kiro-ai/logs/smolvla/$d.peak
  ( while true; do for u in ${GPUS//,/ }; do nvidia-smi --id=$u --query-gpu=memory.used --format=csv,noheader,nounits; done | sort -n | tail -1; sleep 2; done ) > $PEAK 2>/dev/null &
  SP=$!
  CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1 $RUN >> $LOG 2>&1 || { kill $SP 2>/dev/null; echo "!! 스모크 실패"; grep -E "Error|error|memory" $LOG | tail -5; tail -5 $LOG; exit 1; }
  kill $SP 2>/dev/null || true
  grep -E "step:|num_learnable_params|policy_fp32|vlm_lr|Effective batch" $LOG | tail -8 | cut -c1-220
  fail=0; check_log || fail=1; grep -q "step:60" $LOG || { echo "!! step:60 이 없다"; fail=1; }
  # 재개 스모크: 60 step 체크포인트에서 80 step 까지 — fp32 원본 재적재가 실제로 일어나는지
  START=$(( $(wc -l < $LOG) + 1 )); echo "=== resume-smoke $(date -Is)" >> $LOG
  CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1 ${RUN_R/--steps=60/--steps=80} >> $LOG 2>&1 || { echo "!! 재개 스모크 실패"; tail -5 $LOG; fail=1; }
  tail -n +$START $LOG | grep -E "policy_fp32 active" | cut -c1-260
  tail -n +$START $LOG | grep -qE "fp32 원본 재적재 [1-9]" || { echo "!! 재개에서 fp32 원본 재적재가 0"; fail=1; }
  tail -n +$START $LOG | grep -q "step:80" || { echo "!! 재개 뒤 step:80 이 없다"; fail=1; }
  if [ $V = q ]; then tail -n +$START $LOG | grep -q "action_queries active: (64, 960).*체크포인트에서 실음" && tail -n +$START $LOG | grep -q "action_query verify OK: 64" \
    || { echo "!! 재개에서 쿼리가 체크포인트에서 실리지 않았다"; fail=1; }; fi
  grep -qE "Traceback|out of memory" $LOG && { echo "!! Traceback/OOM"; fail=1; }
  set -o pipefail
  echo "GPU 피크(장당 최대, MiB): $(sort -n $PEAK | tail -1) (상주 포함)   step 시간: $(grep 'step:' $LOG | tail -1 | grep -o 'updt_s:[0-9.]*')"
  # 저장 체크포인트의 dtype 배치 — 업로드 변환(sv_to_deploy_dtype.py)의 입력 확인
  HF_HUB_OFFLINE=1 uv run --no-sync python - "$OUT/checkpoints/000060/pretrained_model/model.safetensors" <<'PY' 2>&1 | grep -v -i warn
import sys, collections
from safetensors import safe_open
c = collections.Counter()
with safe_open(sys.argv[1], "pt") as s:
    for k in s.keys():
        g = "vision" if "vision_model" in k else ("expert" if "lm_expert" in k else ("vlm_text" if "text_model" in k else "other"))
        c[(g, str(s.get_slice(k).get_dtype()))] += 1
print("저장 dtype 배치:", dict(c))
PY
  mv $LOG /raid/kiro-ai/logs/smolvla/$d.log.smoke-$(date +%H%M); rm -f $PEAK; rm -rf $OUT
  [ $fail = 0 ] && echo "스모크 OK ($V) — _smoke 산출물 삭제, 로그는 $d.log.smoke-*" || { echo "스모크 역검증 실패 — 위 !! 줄"; exit 1; }
  exit 0
fi
CUDA_VISIBLE_DEVICES=$GPUS HF_HUB_OFFLINE=1 nohup $RUN >> $LOG 2>&1 &
pid=$!; echo "$d -> ${NPROC}장 port $PORT (pid $pid)"
for i in $(seq 1 90); do sleep 10
  kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $LOG; exit 1; }
  grep -qE "Traceback|SystemExit|Error:|out of memory" $LOG && { echo "!! $d 로그에 오류"; tail -5 $LOG; exit 1; }
  grep -q "step:" $LOG && break; done
grep -q "step:" $LOG || { echo "!! 15 분 안에 첫 step 이 안 나왔다 (pid $pid 는 그대로)"; exit 1; }
check_log || { echo "!! 역검증 실패 — $d 를 죽인다"; pkill -f "output_dir=$OUT" || true; exit 1; }
echo "$d 역검증 OK: $(grep -o 'num_learnable_params=[0-9]*' $LOG) · $(grep -m1 -o 'Effective batch size: [0-9 x=]*' $LOG)"
exit 0
