#!/bin/bash
# 레포 고정본. 보드 「탐색 지도」(10/11) R1·R2 — 선두 레시피 gist30(J14) 의 ① 셋째 시드 ② 60K→120K 이어받기.
#   R1  exp_all11_c100_gist30_long_s3000     : J14 와 같은 명령(all11_tr_hot_gist30, 4장×8, 60K), seed 3000, port 30043.
#   R2  exp_all11_c100_gist30_long_s1000_120k: J14 s1000 60K 체크포인트(training_state 포함)를 **새 디렉터리로 복사**한 뒤 거기서
#       --resume=true --steps=120000. 원본 런 디렉터리(60K public 의 출처)는 건드리지 않는다. lerobot 0.4.1 resume 은 train_config.json 을
#       통째로 읽고 CLI(--steps·--output_dir)로 덮는다; optimizer 상태는 training_state 에서 복원(ACT 는 scheduler None, lr 3e-5 상수라 깨끗).
#       train_multi 는 --multi.manifest 를 draccus 전에 떼어 내므로 resume 에도 반드시 다시 준다. 저장 75K·90K·105K·120K(save_freq 15000).
#       lr: 저장된 optimizer 는 두 param group(3e-5 + backbone 1e-5)이고 resume 이 그대로 복원한다(--policy.optimizer_lr 은 복원값을 바꾸지 않음). scheduler None.
#   continue: R2 가 75K·90K 뒤 죽었을 때 그 디렉터리의 checkpoints/last 에서 다시 이어받기(GPU 0·2 공유 — OOM·경합 대비).
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist_more.sh s3000     (R1)
#       MIN_FREE_MIB=15000 scripts/launch_c100_gist_more.sh resume    (R2 본런)
#       MIN_FREE_MIB=15000 scripts/launch_c100_gist_more.sh continue  (R2 중간 사망 뒤 재개 — 기존 디렉터리의 last 에서)
#       MIN_FREE_MIB=15000 scripts/launch_c100_gist_more.sh smoke     (R2 스모크: 복사본에서 60000→60020 스텝만, 포그라운드, 끝나면 삭제.
#                                                                      검사: 로그 첫 step 줄이 60K 대, training_step.json 60020, num_frames 6,461,644)
# 역검증(투입 뒤, 둘 다): num_learnable_params=51628944 · TOTAL 19615 ep 6,461,644 frames · Effective batch size: 8 x 4 = 32 · Weighted sampling active ·
#   R2 는 추가로 config 덤프 'resume': True · 첫 step 줄이 60K 대(lerobot 0.4.1 에 「Resuming」 로그는 없다) · 첫 loss < 0.5(가중치 복원; 새 초기화면 ≈4.6).
#   로그의 smpl/epch 는 lerobot 버그로 4배 부풀려 있다(60K = 실제 0.30 에폭) — 런끼리 에폭 비교 금지.
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
MODE=${1:?s3000|resume|continue|smoke}
MAN=all11_tr_hot_gist30
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --wandb.enable=false --batch_size=8"
# GPU 0(STT 2 GB)·2(Qwen3VL 11 GB) 는 다른 프로젝트가 쓰고 있다 — R1 은 깨끗한 1·3·4·5, R2 는 6·7·0·2 (학습 ~8 GB/장, 공존 가능)
GA="GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6,GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211"
GB="GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe,GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8"
SRC=/raid/kiro-ai/outputs/act/exp_all11_c100_gist30_long_s1000
[ -f configs/datasets/$MAN.json ] || { echo "매니페스트 없음: $MAN"; exit 1; }
case $MODE in
  s3000)  d=exp_all11_c100_gist30_long_s3000;       gpus=$GA; port=30043; STEPS=60000 ;;
  resume) d=exp_all11_c100_gist30_long_s1000_120k;  gpus=$GB; port=30044; STEPS=120000 ;;
  continue) d=exp_all11_c100_gist30_long_s1000_120k; gpus=$GB; port=30046; STEPS=120000 ;;
  smoke)  d=exp_all11_c100_gist30_long_s1000_120k_smoke; gpus=$GB; port=30045; STEPS=60020; COMMON="$COMMON --log_freq=5" ;;
  *) echo "인자는 s3000|resume|continue|smoke"; exit 1 ;;
esac
OUT=/raid/kiro-ai/outputs/act/$d; LOG=/raid/kiro-ai/logs/act/$d.log
if [ $MODE = continue ]; then
  [ -f $OUT/checkpoints/last/pretrained_model/train_config.json ] || { echo "이어받을 last 가 없다: $OUT"; exit 1; }
  pgrep -f "output_dir=$OUT( |$)" >/dev/null && { echo "이미 돌고 있다: $d"; exit 1; }
  echo "continue: $(cat $OUT/checkpoints/last/training_state/training_step.json | tr -d ' \n')"
else
  [ -e $OUT ] && { echo "이미 있음: $d"; exit 1; }
  [ -e $LOG ] && { echo "로그가 이미 있음: $d"; exit 1; }
fi
ss -ltn 2>/dev/null | grep -q ":$port " && { echo "포트 $port 사용 중"; exit 1; }
for u in ${gpus//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
  || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done
SHA=$(git rev-parse --short HEAD)
if [ $MODE = continue ]; then
  RUN="uv run accelerate launch --multi_gpu --num_processes=4 --main_process_port=$port $COMMON \
    --multi.manifest=configs/datasets/$MAN.json --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json \
    --resume=true --steps=$STEPS --output_dir=$OUT"
elif [ $MODE != s3000 ]; then
  CK=$SRC/checkpoints/060000
  for f in pretrained_model/train_config.json pretrained_model/model.safetensors pretrained_model/config.json training_state/optimizer_state.safetensors training_state/optimizer_param_groups.json training_state/rng_state.safetensors training_state/training_step.json; do
    [ -f $CK/$f ] || { echo "60K 체크포인트에 $f 가 없다: $CK"; exit 1; }; done
  [ "$(python3 -c "import json;print(json.load(open('$CK/training_state/training_step.json'))['step'])")" = 60000 ] || { echo "training_step ≠ 60000"; exit 1; }
  mkdir -p $OUT/checkpoints && cp -r $CK $OUT/checkpoints/060000 && ln -s 060000 $OUT/checkpoints/last
  cp $SRC/multi_manifest.json $OUT/multi_manifest.json
  echo "복사 완료: $OUT/checkpoints/060000 ($(du -sh $OUT/checkpoints/060000 | cut -f1))"
  RUN="uv run accelerate launch --multi_gpu --num_processes=4 --main_process_port=$port $COMMON \
    --multi.manifest=configs/datasets/$MAN.json --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json \
    --resume=true --steps=$STEPS --output_dir=$OUT"
else
  RUN="uv run accelerate launch --multi_gpu --num_processes=4 --main_process_port=$port $COMMON \
    --multi.manifest=configs/datasets/$MAN.json --seed=3000 --steps=$STEPS --output_dir=$OUT"
fi
echo "=== launch($MODE) $(date -Is) git $SHA manifest configs/datasets/$MAN.json sha256 $(sha256sum configs/datasets/$MAN.json | cut -c1-16)" >> $LOG
if [ $MODE = smoke ]; then
  cleanup(){ mv $LOG /raid/kiro-ai/logs/act/$d.log.smoke-$(date +%H%M) 2>/dev/null; rm -rf $OUT; }
  CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 $RUN >> $LOG 2>&1 || { echo "!! 스모크 실패"; tail -20 $LOG; cleanup; exit 1; }
  echo "--- 스모크 요약"; grep -E "step:|num_learnable_params|num_frames|Weighted sampling|Effective batch|esum" $LOG | tail -8 | cut -c1-150
  fail=0
  grep -m1 "step:" $LOG | grep -qE "step:60(\.0)?K" || { echo "!! 첫 step 줄이 60K 대가 아니다(log_freq 5)"; fail=1; }
  grep -q "Checkpoint policy after step 60020" $LOG || { echo "!! 60020 체크포인트 저장 줄이 없다"; fail=1; }
  grep -qE "num_frames=6,?461,?644" $LOG || { echo "!! num_frames 불일치"; fail=1; }
  grep -q "num_learnable_params=51628944" $LOG || { echo "!! 파라미터 불일치"; fail=1; }
  [ "$(python3 -c "import json;print(json.load(open('$OUT/checkpoints/last/training_state/training_step.json'))['step'])" 2>/dev/null)" = 60020 ] || { echo "!! last training_step ≠ 60020"; fail=1; }
  python3 -c "import re,sys; l=[float(m) for m in re.findall(r'loss:([0-9.]+)', open('$LOG').read())]; sys.exit(0 if l and l[0] < 0.5 else 1)" || { echo "!! 첫 loss ≥ 0.5 — 가중치가 복원되지 않았다"; fail=1; }
  cleanup
  [ $fail = 0 ] && echo "스모크 OK — 복사본 삭제, 로그는 $d.log.smoke-*" || { echo "스모크 역검증 실패"; exit 1; }
  exit 0
fi
CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 nohup $RUN >> $LOG 2>&1 &
pid=$!; echo "$d -> GPU [$gpus] port $port (pid $pid)"
# 실패 시 학습을 반드시 죽인다 — 런처 pid 와 그 아래 train_multi 프로세스(패턴은 끝을 고정해 _smoke 와 겹치지 않게)
die(){ kill $pid 2>/dev/null; sleep 2; pkill -f "output_dir=$OUT( |$)" 2>/dev/null; exit 1; }
for i in $(seq 1 48); do sleep 10
  kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $LOG; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" $LOG && { echo "!! $d 로그에 오류 — kill"; tail -5 $LOG; die; }
  grep -q "num_learnable_params" $LOG && break; done
grep -q "num_learnable_params=51628944" $LOG || { echo "!! 파라미터 줄이 없거나 다르다 (8 분) — kill"; die; }
grep -qE "TOTAL.*19615 ep.*6,461,644 frames" $LOG || { echo "!! 프레임 수 불일치 — kill"; die; }
grep -q "Effective batch size: 8 x 4 = 32" $LOG || { echo "!! 배치 불일치 — kill"; die; }
grep -q "Weighted sampling active" $LOG || { echo "!! Weighted sampling 없음 — kill"; die; }
grep -E "num_learnable_params|TOTAL|Effective batch|Weighted sampling|seed" $LOG | cut -c1-120 | tail -5
exit 0
