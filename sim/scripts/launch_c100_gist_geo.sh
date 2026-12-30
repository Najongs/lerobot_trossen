#!/bin/bash
# 레포 고정본. 큐 J31 (보드 「탐색 지도」 R3) — GIST 30% 혼합 + **세 카메라 영상 기하 증강**, M1 c100 60K 두 시드.
# 매니페스트 all11_tr_hot_gist30_geo.json = all11_tr_hot_gist30.json(우리 11 + GIST 16, 가중치 고정 30%) 의 27항목 전부에 image_affine 한 키만 추가:
#   cam_high          p .5 · 회전 ±3° · 이동 ±0.1/0.1 · 배율 0.75~1.1   (J9 의 cam_high affine 그대로)
#   cam_left/right_wrist p .5 · 회전 ±2° · 이동 ±0.05/0.05 · 배율 0.95~1.05 (손목은 집게가 화면에 고정돼 있어 작게)
#   근거: 목표 「흔들린 시작(±15 cm·±15°)」 에서 베이스 위치·방향 변화는 **영상에만** 나타난다 — 장면 변화가 어려운 축(§94.42: far-start 팔 자세
#   꼬리 프록시는 8개 전부 6~7/7 로 변별력 없음, 빠지는 쪽은 GIST ho 의 장면 변화). 카메라마다 동전·파라미터 독립(train_multi image_affine spec 리스트).
#   **state 노이즈는 넣지 않는다** — 설계 검토 뒤 제외: 팔 시작 자세 변화는 어려운 축이 아니라고 §94.42 가 보였고, 한 런에 레버 하나만 바꿔야 J14 와 읽힌다.
#   짝: gist30 60K 두 시드(J14 `launch_c100_gist_long.sh`, 같은 COMMON·배치) — 차이는 증강뿐(초기화 시드 동일, 샘플러 스트림은 갈라짐 → 두 시드 방향 일치로 읽는다).
# 각 4장×8(유효 32), 60K, 15K 마다 저장(J14 실측 0.64 s/step → ≈10.2 h, 증강 디코드 부하로 조금 느릴 수 있다 [추정]). 포트 30081/30082.
# GPU 는 launch_c100_gist_more.sh(R1·R2) 와 같은 묶음: s1000 = 1·3·4·5, s2000 = 6·7·0·2 (GPU 0·2 는 다른 프로젝트 상주 — STT 2 GB·Qwen3VL 11 GB, 공존 가능).
#   R1·R2 가 아직 돌고 있으면 아래 GPU 검사(train_multi pid·남은 메모리)가 막는다 — 검사를 빼지 마라.
# GIST 항목도 같은 증강을 받는다(_check_image_affine 이 항목 간 다른 값을 거부). 투입 전 data_audit ⑪ 로 카메라별 적용 비율을 확인했다.
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist_geo.sh
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=60000 --wandb.enable=false --batch_size=8"
GA="GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6,GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211"
GB="GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe,GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8"
RUNS=("c100_gist30_geo:all11_tr_hot_gist30_geo:1000:30081:$GA"
      "c100_gist30_geo:all11_tr_hot_gist30_geo:2000:30082:$GB")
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
  die(){ kill $pid 2>/dev/null; sleep 2; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d( |$)" 2>/dev/null; exit 1; }  # 실패 시 학습을 반드시 죽인다(codex 10/11)
  # 역검증(codex 10/10): 파라미터 줄이 나올 때까지 최대 8 분 기다렸다가 프레임·에피소드·파라미터·배치를 값으로 확인, 안 맞으면 죽인다
  # 둘째 런은 첫 런과 데이터 로드를 겹쳐 파라미터 줄까지 4 분 넘게 걸린다(10/10 s2000 이 3 분 제한에 걸려 죽음) → 8 분
  for i in $(seq 1 48); do sleep 10; kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; exit 1; }
    grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류 — kill"; tail -5 $L; die; }; grep -q "num_learnable_params" $L && break; done
  grep -q "num_learnable_params" $L || { echo "!! $d 8 분 안에 파라미터 줄이 없다 — kill"; die; }
  ok=1
  grep -qE "TOTAL +19615 ep +6,461,644 frames" $L || { echo "!! $d TOTAL 이 J14 와 다르다 (TOTAL                                                         19615 ep 6,461,644 frames)"; ok=0; }
  grep -q "num_learnable_params=51628944" $L || { echo "!! $d 파라미터가 51,628,944 가 아니다"; ok=0; }
  grep -q "Effective batch size: 8 x 4 = 32" $L && grep -q "Weighted sampling active" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
  grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
  [ "$(grep -c 'image_affine: keys=' $L)" = 2 ] || { echo "!! $d image_affine spec 줄이 2 가 아니다 (증강이 안 먹었거나 spec 이 다르다)"; ok=0; }
  grep -qF "image_affine: keys=['cam_high'] p=0.5 회전 ±3° 이동 ±0.1/0.1 배율 0.75~1.1" $L || { echo "!! $d cam_high spec 줄이 다르다"; ok=0; }
  grep -qF "image_affine: keys=['cam_left_wrist', 'cam_right_wrist'] p=0.5 회전 ±2° 이동 ±0.05/0.05 배율 0.95~1.05" $L || { echo "!! $d 손목 spec 줄이 다르다"; ok=0; }
  grep -q "image_dropout" $L && { echo "!! $d image_dropout 이 켜졌다 (이 레시피엔 없어야 한다)"; ok=0; }
  [ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; die; }
  echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
done

# 마지막 grep 이 「오류 없음」(=1) 으로 끝나면 스크립트 종료 코드도 1 이 된다 — 띄운 뒤에는 0 으로 끝낸다
exit 0
