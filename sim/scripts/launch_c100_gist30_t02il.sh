#!/bin/bash
# 레포 고정본. 큐 J41 — J14(c100 gist30, 60K, s1000)와 같은 레시피에 **task02 학습/홀드아웃만 재분할**(§94.60, 사용자 10/13 「진행하도록 해」).
# 왜: task02 시연은 ep 0~99 빨간 튜브 / ep 100~132 투명 튜브(실기와 같은 장면). 시간순 홀드아웃(106~132)이 투명 튜브 27 ep 를
#   전부 빼서 J14 학습에 투명 튜브는 6 ep 뿐이었다(§94.59). 새 분할 = ep%5==4 를 홀드아웃(26 ep, 투명 6) · 나머지 107 ep 학습(투명 27).
#   매니페스트 all11_tr_hot_gist30_t02il.json = all11_tr_hot_gist30.json 에서 task02 항목의 episodes 만 다르다. 홀드아웃 all11_task02_ho_hot_il.json.
#   lr 스케줄 없음(J14 와 같음 — J39 cosine 과 섞지 않는다). data_audit: TOTAL 19616 ep / 6,461,932 frames (J14 19615 / 6,461,644).
# 4장×8(유효 32), 60K, 15K 마다 저장. 포트 30066. GPU 1·3·4·5 (J39 자리, J39 후처리 끝난 뒤).
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist30_t02il.sh
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=60000 --wandb.enable=false --batch_size=8"
GA="GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6,GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211"
tag=c100_gist30_t02il; man=all11_tr_hot_gist30_t02il; seed=1000; port=30066; gpus=$GA; d=exp_all11_${tag}_s${seed}
[ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
[ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
[ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }
# codex(10/13): 총량만 맞는 다른 매니페스트를 막는다 — data_audit·codex 가 본 파일의 해시로 고정
[ "$(sha256sum configs/datasets/$man.json | cut -c1-16)" = "525795e12a3df09d" ] || { echo "매니페스트 해시가 525795e12a3df09d 가 아니다 — 검토한 파일이 아니다"; exit 1; }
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
for i in $(seq 1 48); do sleep 10; kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; exit 1; }; grep -q "Weighted sampling active" $L && break; done   # codex(10/13): 파라미터 줄 직후 나오는 가중 샘플링 줄까지 기다린다
ok=1
grep -qE "TOTAL +19616 ep +6,461,932 frames" $L || { echo "!! $d TOTAL 이 19616 ep / 6,461,932 frames 가 아니다"; ok=0; }
grep -q "num_learnable_params=51628944" $L || { echo "!! $d 파라미터가 51,628,944 가 아니다"; ok=0; }
grep -q "Effective batch size: 8 x 4 = 32" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
grep -q "Weighted sampling active" $L || { echo "!! $d 가중 샘플링이 안 켜졌다"; ok=0; }
grep -q "lr_schedule active" $L && { echo "!! $d lr_schedule 이 켜졌다 — J14 짝은 스케줄 없음"; ok=0; }
grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
[ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }
echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
exit 0
