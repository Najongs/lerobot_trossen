#!/bin/bash
# 레포 고정본. 실행은 사용자 승인 뒤 (10/09 사용자: 「gist 데이터를 섞는 방향도 고민해서 추가」).
# GIST 혼합 탐색 — M1 레시피 + 청크 100 에 **같은 프로토콜을 다른 현장에서 찍은 GIST 데이터**를 태스크별 30% 몫으로 얹는다
# (`all11_tr_hot_gist30.json`: 우리 11항목 weight 1.0 + GIST 항목 합 0.43 → GIST 30%). §66.1 의 「섞으면 나빠진다」 는 가중치 없이
# 프레임 비례로 섞은 SmolVLA 사전학습·홀드아웃 MAE 기준이라 「희석」 과 못 가른 미결이었다. 이번 질문은 다르다 — **시작 장면 변화에 대한
# 강건성**(실기 프레임 O 절·GIST 홀드아웃 출발)이다. 두 시드(복권 함정), 4장×8, 15K 에서 멈춤, 포트 30031/30032.
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist.sh
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=60000 --wandb.enable=false --batch_size=8"
GA="GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6,GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211"
GB="GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe"
RUNS=("c100_gist30_long:all11_tr_hot_gist30:1000:30041:$GA"
      "c100_gist30_long:all11_tr_hot_gist30:2000:30042:$GB")
for r in "${RUNS[@]}"; do IFS=: read -r tag man seed port gpus <<<"$r"; d=exp_all11_${tag}_s${seed}
  [ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
  [ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
  [ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }
  ss -ltn 2>/dev/null | grep -q ":$port " && { echo "포트 $port 사용 중"; exit 1; }
  for u in ${gpus//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
    || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
    for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
      tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done; done
SHA=$(git rev-parse --short HEAD)
for r in "${RUNS[@]}"; do IFS=: read -r tag man seed port gpus <<<"$r"; d=exp_all11_${tag}_s${seed}
  echo "=== launch $(date -Is) git $SHA manifest configs/datasets/$man.json sha256 $(sha256sum configs/datasets/$man.json | cut -c1-16)" >> /raid/kiro-ai/logs/act/$d.log
  CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=4 \
    --main_process_port=$port $COMMON --multi.manifest=configs/datasets/$man.json --seed=$seed \
    --output_dir=/raid/kiro-ai/outputs/act/$d >> /raid/kiro-ai/logs/act/$d.log 2>&1 &
  pid=$!; echo "$d -> GPU [$gpus] port $port (pid $pid)"
  sleep 45
  kill -0 $pid 2>/dev/null || { echo "!! $d 가 45 s 안에 죽었다"; tail -5 /raid/kiro-ai/logs/act/$d.log; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" /raid/kiro-ai/logs/act/$d.log && { echo "!! $d 로그에 오류"; tail -5 /raid/kiro-ai/logs/act/$d.log; exit 1; }
done

# 마지막 grep 이 「오류 없음」(=1) 으로 끝나면 스크립트 종료 코드도 1 이 된다 — 띄운 뒤에는 0 으로 끝낸다
exit 0
