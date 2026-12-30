#!/bin/bash
# 레포 고정본. 실행은 사용자 승인 뒤 (10/08 사용자: 「0·1 GPU 도 활용해도 된다」).
# 청크 100 추가 런 하나 — c3(nopad: trim·진행도·ENV·드롭아웃, 머물기 감독 없음) + cam_high 기하 증강(5라운드 bh_aff 와 같은 설정).
# 체인 후보 레시피에 장면 민감도 레버를 더한 것. 홀드아웃으론 증강 효과가 안 보였으니(§94.30.2) 판정은 로봇 PC 실기 프레임.
# GPU 0·1, 2장×16(유효 32), 15K 에서 멈춤, 포트 30015. 사용: MIN_FREE_MIB=15000 scripts/launch_c100_extra.sh
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=15000 --wandb.enable=false --batch_size=16"
G=(GPU-3878af6f-5468-7888-1e35-3649eeffcbf8 GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91)
RUNS=("c100_nopad_aff:all11_tr_hot_tph_env_dropall30_nopad_aff:1000:30015")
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
  pid=$!; echo "$d -> GPU 0,1 port $port (pid $pid)"
  # 백그라운드 런이 바로 죽으면 set -e 가 못 잡는다 — 살아 있고 로그에 오류가 없을 때만 다음 런 (codex 10/08)
  sleep 45
  kill -0 $pid 2>/dev/null || { echo "!! $d 가 45 s 안에 죽었다 -- 남은 런을 띄우지 않는다"; tail -5 /raid/kiro-ai/logs/act/$d.log; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" /raid/kiro-ai/logs/act/$d.log && { echo "!! $d 로그에 오류"; tail -5 /raid/kiro-ai/logs/act/$d.log; exit 1; }
  i=$((i+2))
done

# 마지막 grep 이 「오류 없음」(=1) 으로 끝나면 스크립트 종료 코드도 1 이 된다 — 띄운 뒤에는 0 으로 끝낸다
exit 0
