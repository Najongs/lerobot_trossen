#!/bin/bash
# 레포 고정본. 실행은 사용자 승인 뒤 (10/08 사용자: 「짧은 단일 레버 변형 여럿」).
# 5라운드 탐색: 4라운드(dropall30 + boundary_hold) 에서 레버를 **하나씩** 바꾼 변형 4개를 2장씩 15K 만 —
# public 으로 올려 로봇 PC 가 같은 실기 프레임(1123·1128·1135·1040·1110)에 넣어 고른다(sim §94.30).
# 설정은 launch_tph_env_drop_bh.sh 와 같고, 매니페스트·GPU 2장·배치 16(유효 32)·스텝 15K·포트·출력 이름만 다르다.
#
# 사용: scripts/launch_v5_short.sh [v4_seed]   (v4 슬롯의 시드, 기본 2000 = bh_nopad 의 둘째 시드)
#   v1 bh_nopad   = 4라운드 − pad_hold                 (머물기 끌개가 pad_hold 인가)
#   v2 nopad      = 4라운드 − pad_hold − boundary_hold (머물기 원천 둘 다 뺌 = 3라운드 − pad_hold)
#   v3 bh_aff     = 4라운드 + cam_high 기하 증강(p .5, ±3°, 이동 ±10%, 배율 0.75~1.10, 채움 = 채널 평균)
#   v4 bh_nopad   = v1 의 둘째 시드 (4라운드 60K 의 시드 차이가 컸다, §94.25) — 레버 사다리 결과로 바꿀 수 있다
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
V4_SEED="${1:-2000}"
[ "$V4_SEED" = 1000 ] && { echo "V4_SEED=1000 은 v1(bh_nopad s1000)과 출력이 겹친다 (codex 10/08)"; exit 1; }
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=30 --policy.n_action_steps=30 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=15000 --wandb.enable=false --batch_size=16"
G=(GPU-3878af6f-5468-7888-1e35-3649eeffcbf8 GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91
   GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8 GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6
   GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c GPU-38e04266-131d-44fa-ce68-dfedf8275211
   GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2 GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe)
RUNS=("v5_bh_nopad:all11_tr_hot_tph_env_dropall30_bh_nopad:1000:30001"
      "v5_nopad:all11_tr_hot_tph_env_dropall30_nopad:1000:30002"
      "v5_bh_aff:all11_tr_hot_tph_env_dropall30_bh_aff:1000:30003"
      "v5_bh_nopad:all11_tr_hot_tph_env_dropall30_bh_nopad:${V4_SEED}:30004")
for r in "${RUNS[@]}"; do IFS=: read -r tag man seed port <<<"$r"; d=exp_all11_${tag}_s${seed}
  [ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
  [ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }; done
# GPU 8장에 자리가 있는지 — 남은 메모리 기준(codex 10/08). 배치 16 피크 11.2~12.6 GB(§ 실측) + 여유 → 16 GiB 미만이면 거부.
# 3 = ollama(Qwen), 5·6 = reachy-vlm STT·VLM 이 상주한다(공유 서비스, 건드리지 않는다). 4라운드가 이 동거로 끝까지 돌았다.
for u in "${G[@]}"; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
  || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge 16384 ] || { echo "GPU $u 남은 메모리 ${m} MiB < 16 GiB"; exit 1; }; done
SHA=$(git rev-parse --short HEAD)
i=0
for r in "${RUNS[@]}"; do IFS=: read -r tag man seed port <<<"$r"; d=exp_all11_${tag}_s${seed}
  echo "=== launch $(date -Is) git $SHA manifest configs/datasets/$man.json" >> /raid/kiro-ai/logs/act/$d.log
  CUDA_VISIBLE_DEVICES=${G[$i]},${G[$((i+1))]} HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=2 \
    --main_process_port=$port $COMMON --multi.manifest=configs/datasets/$man.json --seed=$seed \
    --output_dir=/raid/kiro-ai/outputs/act/$d >> /raid/kiro-ai/logs/act/$d.log 2>&1 &
  pid=$!; echo "$d -> GPU $i,$((i+1)) port $port (pid $pid)"
  # 백그라운드 런이 바로 죽으면 set -e 가 못 잡는다 — 살아 있고 로그에 오류가 없을 때만 다음 런 (codex 10/08)
  sleep 45
  kill -0 $pid 2>/dev/null || { echo "!! $d 가 45 s 안에 죽었다 -- 남은 런을 띄우지 않는다"; tail -5 /raid/kiro-ai/logs/act/$d.log; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" /raid/kiro-ai/logs/act/$d.log && { echo "!! $d 로그에 오류"; tail -5 /raid/kiro-ai/logs/act/$d.log; exit 1; }
  i=$((i+2))
done

# 마지막 grep 이 「오류 없음」(=1) 으로 끝나면 스크립트 종료 코드도 1 이 된다 — 띄운 뒤에는 0 으로 끝낸다
exit 0
