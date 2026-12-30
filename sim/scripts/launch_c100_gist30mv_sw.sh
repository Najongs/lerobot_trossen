#!/bin/bash
# 레포 고정본. 큐 J36 — 「이동은 GIST, 조작은 우리만」 + 정규화 통계를 샘플링 몫 가중으로 (사용자 10/12 「순차적으로 다 진행」, §94.48).
# 레시피 = J14(c100 gist30, 드롭아웃 없음) 그대로, 매니페스트만 all11_tr_hot_gist30mv_sw.json = all11_tr_hot_gist30 에서 GIST 를 이동 단계(task_onehot 0·2·9)만 남김(가중치 그대로)
#   + 전 항목 "stats_by_weight": true (통계 count = 샘플링 몫 × 총 프레임). 15항목 6,919 ep · 1,657,403 프레임. 기대 통계는 scratchpad expected_stats.json(독립 계산과 1e-16 일치).
#   짝 비교: J14 s1000(같은 시드). 인자 분리 짝: sandia J36a = gist30 전체 + stats_by_weight. 판정은 실기(J14 와 번갈아).
# 4장×8(유효 32), 60K, 15K 마다 저장. 포트 30064. GPU 1·3·4·5 (R1 자리; 0·2 는 다른 프로젝트 상주).
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist30mv_sw.sh
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=60000 --wandb.enable=false --batch_size=8"
GA="GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6,GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211"
tag=c100_gist30mv_sw; man=all11_tr_hot_gist30mv_sw; seed=1000; port=30064; gpus=$GA; d=exp_all11_${tag}_s${seed}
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
# 역검증: 파라미터 줄이 나올 때까지 최대 3 분, 프레임·에피소드·파라미터·배치를 값으로 확인, 안 맞으면 죽인다
for i in $(seq 1 18); do sleep 10; kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; exit 1; }; grep -q "num_learnable_params" $L && break; done
ok=1
grep -qE "TOTAL +6919 ep +1,657,403 frames" $L || { echo "!! $d TOTAL 이 6919 ep / 1,657,403 frames 가 아니다"; ok=0; }
grep -q "num_learnable_params=51628944" $L || { echo "!! $d 파라미터가 51,628,944 가 아니다"; ok=0; }
grep -q "Effective batch size: 8 x 4 = 32" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
grep -q "Weighted sampling active" $L || { echo "!! $d 가중 샘플링이 안 켜졌다"; ok=0; }
grep -q "stats_by_weight active" $L || { echo "!! $d stats_by_weight 가 안 켜졌다"; ok=0; }
grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
[ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }
echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
exit 0
