#!/bin/bash
# 레포 고정본. 큐 J28 — GIST 30% 혼합 + 영상 모달리티 드롭아웃 .3 (두 레버 합치기), M1 c100 60K 두 시드.
# 매니페스트 all11_tr_hot_gist30_drop.json = all11_tr_hot_gist30.json(우리 11 + GIST 16, 가중치 고정 30%) 의 27항목 전부에 image_dropout {all: .3}.
#   근거: GIST 혼합은 다른 현장 출발을 시드 복권에서 떼어 안정화(§94.38.2), 드롭아웃은 원핫 경로를 연다(§94.17, J23 cond_diag 8/10) — 둘을 합친 27D 단일 태스크 후보.
#   짝: gist30 60K 두 시드(J14, 같은 머신·배치) — 차이는 드롭아웃뿐(초기화 시드 동일, 샘플러 스트림은 갈라짐 → 두 시드 방향 일치로 읽는다).
# 각 4장×8(유효 32), 60K, 15K 마다 저장(J14 실측 0.64 s/step → ≈10.2 h). 포트 30071/30072. GPU s1000 = 2·3·4·5, s2000 = 0·1·6·7.
# GIST 항목도 같은 확률로 가려진다(_check_image_dropout 이 항목 간 다른 값을 거부) — J14→J28 차이에 GIST 샘플 가림이 섞인다. 해석은 J28↔J14 만(J23/J25 는 sandia 2×16 이라 직접 비교 안 함).
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist_drop.sh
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
RUNS=("c100_gist30_drop:all11_tr_hot_gist30_drop:1000:30071:$GA"
      "c100_gist30_drop:all11_tr_hot_gist30_drop:2000:30072:$GB")
ONLY=${1:-}   # 인자로 시드를 주면 그 런만(둘째 런 역검증 타임아웃 뒤 재투입용)
for r in "${RUNS[@]}"; do IFS=: read -r tag man seed port gpus <<<"$r"; d=exp_all11_${tag}_s${seed}; [ -n "$ONLY" ] && [ "$seed" != "$ONLY" ] && continue
  [ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
  [ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
  [ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }
  ss -ltn 2>/dev/null | grep -q ":$port " && { echo "포트 $port 사용 중"; exit 1; }
  for u in ${gpus//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
    || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
    for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
      tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done; done
SHA=$(git rev-parse --short HEAD)
for r in "${RUNS[@]}"; do IFS=: read -r tag man seed port gpus <<<"$r"; d=exp_all11_${tag}_s${seed}; [ -n "$ONLY" ] && [ "$seed" != "$ONLY" ] && continue
  echo "=== launch $(date -Is) git $SHA manifest configs/datasets/$man.json sha256 $(sha256sum configs/datasets/$man.json | cut -c1-16)" >> /raid/kiro-ai/logs/act/$d.log
  CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=4 \
    --main_process_port=$port $COMMON --multi.manifest=configs/datasets/$man.json --seed=$seed \
    --output_dir=/raid/kiro-ai/outputs/act/$d >> /raid/kiro-ai/logs/act/$d.log 2>&1 &
  pid=$!; echo "$d -> GPU [$gpus] port $port (pid $pid)"
  L=/raid/kiro-ai/logs/act/$d.log
  # 역검증(codex 10/10): 파라미터 줄이 나올 때까지 최대 8 분 기다렸다가 프레임·에피소드·파라미터·배치를 값으로 확인, 안 맞으면 죽인다
  # 둘째 런은 첫 런과 데이터 로드를 겹쳐 파라미터 줄까지 4 분 넘게 걸린다(10/10 s2000 이 3 분 제한에 걸려 죽음) → 8 분
  for i in $(seq 1 48); do sleep 10; kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; exit 1; }
    grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; exit 1; }; grep -q "num_learnable_params" $L && break; done
  ok=1
  grep -qE "TOTAL +19615 ep +6,461,644 frames" $L || { echo "!! $d TOTAL 이 J14 와 다르다 (TOTAL                                                         19615 ep 6,461,644 frames)"; ok=0; }
  grep -q "num_learnable_params=51628944" $L || { echo "!! $d 파라미터가 51,628,944 가 아니다"; ok=0; }
  grep -q "Effective batch size: 8 x 4 = 32" $L && grep -q "Weighted sampling active" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
  grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
  [ "$(grep -c '\[image_dropout all p=0.3\]' $L)" = 27 ] || { echo "!! $d image_dropout 항목 줄이 27 이 아니다 (드롭아웃이 안 먹었다)"; ok=0; }
  grep -q "image_dropout: all (세 카메라 한 번의 동전)" $L || { echo "!! $d image_dropout 요약 줄이 없다"; ok=0; }
  [ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }
  echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
done

# 마지막 grep 이 「오류 없음」(=1) 으로 끝나면 스크립트 종료 코드도 1 이 된다 — 띄운 뒤에는 0 으로 끝낸다
exit 0
