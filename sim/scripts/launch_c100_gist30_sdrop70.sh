#!/bin/bash
# 레포 고정본. 큐 J44 (sim §94.63, loop_board J44 행) — J42(§94.62)와 같은 레시피에서 **드롭 비율 p 만 0.3 → 0.7** (J43 p .5 와 함께 같은 시드 세 점) (용량 반응: 영상 기울기가 p 와 함께 오르는가, off0 은 얼마나 커지나).
# 목적: 학습 샘플의 70% 에서 observation.state 의 팔 12관절 칸(ARM, 그리퍼 6·13·베이스 14·15·원핫 제외)을 집계 mean(= 정규화 후 0)으로
#   바꿔, 모델이 팔 위치를 state 에서 베끼지 못하고 영상에서 읽게 만든다. 학습 전용 — 채점·배포 입력은 바뀌지 않는다.
# J42 와의 차이 하나: 매니페스트 all11_tr_hot_gist30_sdrop70.json = all11_tr_hot_gist30_sdrop30.json 의 27 항목 전부에서
#   "p": 0.3 → 0.7 만 바꿈. 에피소드·가중치·통계는 같다 → TOTAL 19615 ep / 6,461,644 frames (J14 와 같음).
#   lr 스케줄 없음(J14 와 같음).
# 4장×8(유효 32), 60K, 15K 마다 저장. 포트 30069. GPU 0·1·2·3 (10/14 사용자 「남는 4개도 써도 됨, reachy 는 무시」 — GPU 0·1 의 reachy STT·Qwen 서비스와 공존, 15G 여유 검사는 그대로).
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist30_sdrop70.sh
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=60000 --wandb.enable=false --batch_size=8"
GA="GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6"
tag=c100_gist30_sdrop70; man=all11_tr_hot_gist30_sdrop70; seed=1000; port=30069; gpus=$GA; d=exp_all11_${tag}_s${seed}
[ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
[ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
[ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }
# codex(10/13): 총량만 맞는 다른 매니페스트를 막는다 — data_audit·codex 가 본 파일의 해시로 고정
[ "$(sha256sum configs/datasets/$man.json | cut -c1-16)" = "7ed1242096956be2" ] || { echo "매니페스트 해시가 7ed1242096956be2 가 아니다 — 검토한 파일이 아니다"; exit 1; }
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
# 역검증: 가중 샘플링 줄이 나올 때까지 최대 8 분(10/13 — 학습 하나와 I/O 를 나눠 쓰면 데이터셋 27개 생성만 83 s, 3 분으로는 모자랐다), 프레임·에피소드·파라미터·배치를 값으로 확인, 안 맞으면 죽인다
for i in $(seq 1 48); do sleep 10; kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }   # codex(10/14): 남은 rank 정리
  grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }; grep -q "Weighted sampling active" $L && break; done   # codex(10/13): 파라미터 줄 직후 나오는 가중 샘플링 줄까지 기다린다
ok=1
grep -qE "TOTAL +19615 ep +6,461,644 frames" $L || { echo "!! $d TOTAL 이 19615 ep / 6,461,644 frames 가 아니다"; ok=0; }
grep -q "state_dropout active: p=0.7 dims=arm(12)" $L || { echo "!! $d state_dropout 이 안 켜졌다 (p=0.7 dims=arm(12) 줄 없음)"; ok=0; }
grep -q "num_learnable_params=51628944" $L || { echo "!! $d 파라미터가 51,628,944 가 아니다"; ok=0; }
grep -q "Effective batch size: 8 x 4 = 32" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
grep -q "Weighted sampling active" $L || { echo "!! $d 가중 샘플링이 안 켜졌다"; ok=0; }
grep -q "lr_schedule active" $L && { echo "!! $d lr_schedule 이 켜졌다 — J14 짝은 스케줄 없음"; ok=0; }
grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
[ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }
echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
exit 0
