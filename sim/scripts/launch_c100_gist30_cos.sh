#!/bin/bash
# 레포 고정본. 큐 J39 — J14(c100 gist30, 드롭아웃 없음) + **lr cosine 감쇠**(`--multi.lr-schedule=cosine:0.1`, warmup 0) (사용자 10/12 「스케줄링으로 lr 줄이고 있는지 — 적용하는게 좋긴한데」, §94.51).
# ACT 는 lerobot 기본값에 스케줄러가 없어 J14 포함 전 ACT 런이 lr 3e-5 고정이었다. 옵티마이저(백본 1e-5 그룹 포함)는 그대로, 두 그룹 모두
#   60K 에 걸쳐 기준 lr 의 1.0 → 0.1 배 (3e-5 → 3e-6, 백본 1e-5 → 1e-6). 매니페스트·시드·배치·step 은 J14 s1000 과 같다 — 차이는 스케줄 하나.
#   짝 비교: J14 s1000 (실기 #2). 40 step 시험에서 두 그룹 감쇠·파라미터 51,628,944·스케줄러 state 저장 확인.
# 4장×8(유효 32), 60K, 15K 마다 저장. 포트 30065. GPU 1·3·4·5 (R1 자리; 0·2 는 다른 프로젝트 상주).
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist30_cos.sh
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=60000 --wandb.enable=false --batch_size=8 --multi.lr-schedule=cosine:0.1"
GA="GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6,GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211"
tag=c100_gist30_cos; man=all11_tr_hot_gist30; seed=1000; port=30065; gpus=$GA; d=exp_all11_${tag}_s${seed}
[ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
[ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
[ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }
ss -ltn 2>/dev/null | grep -q ":$port " && { echo "포트 $port 사용 중"; exit 1; }
for u in ${gpus//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
  || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done
SHA=$(git rev-parse --short HEAD); L=/raid/kiro-ai/logs/act/$d.log
echo "=== launch $(date -Is) git $SHA manifest configs/datasets/$man.json sha256 $(sha256sum configs/datasets/$man.json | cut -c1-16)" >> $L
CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=4 \
  --main_process_port=$port $COMMON --multi.manifest=configs/datasets/$man.json --seed=$seed \
  --output_dir=/raid/kiro-ai/outputs/act/$d >> $L 2>&1 &
pid=$!; echo "$d -> GPU [$gpus] port $port (pid $pid)"
# 역검증: 파라미터 줄이 나올 때까지 최대 8 분(10/13 — 학습 하나와 I/O 를 나눠 쓰면 데이터셋 27개 생성만 83 s, 3 분으로는 모자랐다), 프레임·에피소드·파라미터·배치를 값으로 확인, 안 맞으면 죽인다
for i in $(seq 1 48); do sleep 10; kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; exit 1; }; grep -q "num_learnable_params" $L && break; done
ok=1
grep -qE "TOTAL +19615 ep +6,461,644 frames" $L || { echo "!! $d TOTAL 이 19615 ep / 6,461,644 frames 가 아니다"; ok=0; }
grep -q "num_learnable_params=51628944" $L || { echo "!! $d 파라미터가 51,628,944 가 아니다"; ok=0; }
grep -q "Effective batch size: 8 x 4 = 32" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
grep -q "Weighted sampling active" $L || { echo "!! $d 가중 샘플링이 안 켜졌다"; ok=0; }
grep -q "lr_schedule active: cosine 배수 1.0 → 0.1 (60000 step" $L || { echo "!! $d lr_schedule 이 안 켜졌다"; ok=0; }
grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
[ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }
echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
exit 0
