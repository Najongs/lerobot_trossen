#!/bin/bash
# 레포 고정본. 큐 J24 — 데이터 품질 필터 재학습 (사용자 10/10: 「제외해서 학습하고 Eval 비교해볼까? 태스크 한두개만?」).
# M1 c100 60K 두 시드, 매니페스트만 all11_tr_hot_dq.json = all11_tr_hot 에서 t05·t08 의 flag_n≥2(train) 에피소드를 뺀 것(§94.39, excluded.json).
#   t05 59→52 ep(무동작 3 + 긴/멈춤/궤적 이탈 4), t08 201→189 ep(무동작 2 + 10). 프레임 511,777 → 505,056 (−6,721) 이어야 한다.
#   짝 비교 대상: A(c100_m1 s1000, DGX1 4×8 — 깨끗한 짝)·J10(c100_m1 s2000, sandia 2×16 — world size 다름). 초기화 시드만 같고 샘플러 스트림은
#   갈라지므로 시드 복권(8·10·8)이 다시 돈다 — 두 시드의 방향 일치로 읽는다. 처치 = 「제외 + balance 로 남은 프레임 노출↑(t05 +13.8%·t08 +5.9%)」.
#   판정은 실기 t05·t08 (실기 목록 #19). codex 처리표: docs/multi_server_setup.md J24.
# 각 4장×8(유효 32), 60K, 15K 마다 저장. 포트 30061/30062. GPU s1000 = 2·3·4·5, s2000 = 0·1·6·7. J18(SmolVLA, 8장) 끝난 뒤.
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_dq.sh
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
RUNS=("c100_m1_dq:all11_tr_hot_dq:1000:30061:$GA"
      "c100_m1_dq:all11_tr_hot_dq:2000:30062:$GB")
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
  L=/raid/kiro-ai/logs/act/$d.log
  # 역검증(codex 10/10): 파라미터 줄이 나올 때까지 최대 3 분 기다렸다가 프레임·에피소드·파라미터·배치를 값으로 확인, 안 맞으면 죽인다
  for i in $(seq 1 18); do sleep 10; kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; exit 1; }
    grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; exit 1; }; grep -q "num_learnable_params" $L && break; done
  ok=1
  grep -qE "TOTAL +1373 ep +505,056 frames" $L || { echo "!! $d TOTAL 이 1373 ep / 505,056 frames 가 아니다"; ok=0; }
  grep -qE "task05_tube_disposal +52 ep +17,849 frames" $L || { echo "!! $d t05 가 52 ep / 17,849 이 아니다"; ok=0; }
  grep -qE "task08_takeout_and_put_beaker +189 ep +72,078 frames" $L || { echo "!! $d t08 이 189 ep / 72,078 이 아니다"; ok=0; }
  grep -q "num_learnable_params=51628944" $L || { echo "!! $d 파라미터가 51,628,944 가 아니다"; ok=0; }
  grep -q "Effective batch size: 8 x 4 = 32" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
  grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
  [ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }
  echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
done

# 마지막 grep 이 「오류 없음」(=1) 으로 끝나면 스크립트 종료 코드도 1 이 된다 — 띄운 뒤에는 0 으로 끝낸다
exit 0
