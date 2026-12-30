#!/bin/bash
# 레포 고정본. 실행은 사용자 승인 뒤 (10/08 사용자: 「exec 이 작으면 자세를 못 벗어난다」 — sim §94.31 로 확인).
# 청크 100 탐색: 시연은 시작 뒤 약 2 s 기다렸다 출발한다. 청크 30 모델은 시작 프레임 정답이 「30스텝 내내 기다림」 이라
# 정지점에 갇히고, 단계별 전문가(청크 100)는 한 청크 안에서 기다렸다 출발한다(§94.31). 11단계 모델도 청크 100 이면 출발하나를 본다.
# 각 2장×16(유효 32), **15K 에서 멈춘다**(codex 10/08: 30K 로 두면 판정 전 GPU 가 안 빈다). 대조 = 같은 시드 M1 15K
# (exp_all11_hot_s{1000,2000}/checkpoints/015000, 4장×8 = 유효 32 — 청크만 다르다). 판정 도구 scripts/start_chunk_check.py (sim §94.32).
# 실행 전 청크 100 메모리 스모크(1장·배치 16·20스텝)로 피크를 재고 아래 MIN_FREE_MIB 를 정한다(codex 10/08).
#
# 사용: scripts/launch_c100_short.sh
#   c1 c100_m1     = M1 레시피(all11_tr_hot.json) 그대로 + 청크 100 — **2호기가 돌린다**(multi_server_setup 10-08 오후 지시), 여기서 빠짐
#   c2 c100_drop   = M1 + 영상 드롭아웃 0.3 + 청크 100                   (원핫 경로를 연 채로도 가나)
#   c3 c100_nopad  = 5라운드 v5_nopad(trim·진행도·ENV·드롭아웃, pad·bh 없음) + 청크 100 (체인용 후보)
#   c4 c100_m1     = c1 의 둘째 시드
# GPU: 2·3 / 4·5 / 6·7 (UUID). 0·1 은 비운다 — 0 에 reachy-vlm 8B(19 GB)가 상주, 채점용.
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=15000 --wandb.enable=false --batch_size=16"
G=(GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8 GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6
   GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c GPU-38e04266-131d-44fa-ce68-dfedf8275211
   GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2 GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe)
RUNS=("c100_drop:all11_tr_hot_dropall30:1000:30012"
      "c100_nopad:all11_tr_hot_tph_env_dropall30_nopad:1000:30013"
      "c100_m1:all11_tr_hot:2000:30014")
for r in "${RUNS[@]}"; do IFS=: read -r tag man seed port <<<"$r"; d=exp_all11_${tag}_s${seed}
  [ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
  [ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음(첫 저장 전 재실행 방지, codex 10/08): $d"; exit 1; }
  ss -ltn 2>/dev/null | grep -q ":$port " && { echo "포트 $port 사용 중"; exit 1; }
  [ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }; done
# GPU 8장에 자리가 있는지 — 남은 메모리 기준(codex 10/08). 배치 16 피크 11.2~12.6 GB(§ 실측) + 여유 → 16 GiB 미만이면 거부.
# 3 = ollama(Qwen), 5·6 = reachy-vlm STT·VLM 이 상주한다(공유 서비스, 건드리지 않는다). 4라운드가 이 동거로 끝까지 돌았다.
for u in "${G[@]}"; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
  || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?스모크로 정한 청크 100 피크+여유를 MIN_FREE_MIB 로 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }; done
# 대상 GPU 에 다른 학습(train_multi.py)이 떠 있으면 거부 — 메모리 조건만으론 5라운드와 겹쳐 띄울 수 있다
for u in "${G[@]}"; do for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
  tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done
SHA=$(git rev-parse --short HEAD)
i=0
for r in "${RUNS[@]}"; do IFS=: read -r tag man seed port <<<"$r"; d=exp_all11_${tag}_s${seed}
  echo "=== launch $(date -Is) git $SHA manifest configs/datasets/$man.json sha256 $(sha256sum configs/datasets/$man.json | cut -c1-16)" >> /raid/kiro-ai/logs/act/$d.log
  CUDA_VISIBLE_DEVICES=${G[$i]},${G[$((i+1))]} HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=2 \
    --main_process_port=$port $COMMON --multi.manifest=configs/datasets/$man.json --seed=$seed \
    --output_dir=/raid/kiro-ai/outputs/act/$d >> /raid/kiro-ai/logs/act/$d.log 2>&1 &
  pid=$!; echo "$d -> GPU $((i+2)),$((i+3)) port $port (pid $pid)"
  # 백그라운드 런이 바로 죽으면 set -e 가 못 잡는다 — 살아 있고 로그에 오류가 없을 때만 다음 런 (codex 10/08)
  sleep 45
  kill -0 $pid 2>/dev/null || { echo "!! $d 가 45 s 안에 죽었다 -- 남은 런을 띄우지 않는다"; tail -5 /raid/kiro-ai/logs/act/$d.log; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" /raid/kiro-ai/logs/act/$d.log && { echo "!! $d 로그에 오류"; tail -5 /raid/kiro-ai/logs/act/$d.log; exit 1; }
  i=$((i+2))
done

# 마지막 grep 이 「오류 없음」(=1) 으로 끝나면 스크립트 종료 코드도 1 이 된다 — 띄운 뒤에는 0 으로 끝낸다
exit 0
