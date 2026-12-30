#!/bin/bash
# 레포 고정본. 큐 J49·J50 (loop_board 큐 · lerobot_trossen docs/data_layout_traps.md §6) — J14(#2) 레시피에서 **우리 데이터의 베이스 미기록 에피소드**를 뺀다.
#   basefix = J49: 매니페스트 all11_tr_hot_gist30_basefix.json = J14 매니페스트에서 우리 4셋의 학습 episodes 만 줄임
#             (에피소드 내내 action[14:16] == 0 인 것: task05 5 · task06 5(48~52, 영상상 이동했는데 명령 0) · task07 67 · task08 103 = 180 ep · 69,794 프레임).
#             GIST 는 라벨(mobile_base_not_captured)로 이미 0 ep. 총 19,435 ep / 6,391,850.
#   t08add  = J50: J49 + kiroaiseoul/task08_takeout_and_put_beaker_0930(새 녹화 90 ep, 베이스 정상, 14D state → zero 패딩)의 시간순 앞 80% 72 ep 를
#             둘째 우리-t08 항목으로. 우리 t08 두 항목 가중치 0.576/0.424(합 1.0 — 단계 몫·GIST 30% 불변). 총 19,507 ep / 6,421,303.
#             t08 에서 J49 와 짝 = 「빼서 줄어든 데이터를 새 녹화로 채우면」 만 다르다.
# 공통: 청크 100 · lr 3e-5 고정 · 4장×8(유효 32) · 60K · 15K 저장 · 시드 1000 · 파라미터 = J14(51,628,944).
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist30_basefix.sh basefix|t08add [GA|GB]
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=60000 --wandb.enable=false --batch_size=8"
GA="GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6"
GB="GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211,GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe"
case "$1" in
  basefix) tag=c100_gist30_basefix; man=all11_tr_hot_gist30_basefix;        hash=b3bd843d76bbda5a; port=30072; nent=27; tot="19435 ep +6,391,850" ;;
  t08add)  tag=c100_gist30_t08add;  man=all11_tr_hot_gist30_basefix_t08add; hash=c90cd32868e7e34c; port=30073; nent=28; tot="19507 ep +6,421,303" ;;
  *) echo "사용: $0 basefix|t08add [GA|GB]"; exit 1 ;;
esac
params=51628944; case "${2:-GA}" in GA) gpus=$GA ;; GB) gpus=$GB ;; *) echo "GPU 묶음은 GA|GB"; exit 1 ;; esac
seed=1000; d=exp_all11_${tag}_s${seed}
[ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
[ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
[ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }
# data_audit·codex 가 본 파일의 해시로 고정
[ "$(sha256sum configs/datasets/$man.json | cut -c1-16)" = "$hash" ] || { echo "매니페스트 해시가 $hash 가 아니다 — 검토한 파일이 아니다"; exit 1; }
# codex(10/14): 검토한 train_multi.py 고정 — 2c313ed 와 다르면 거부
git diff --quiet 2c313ed -- scripts/train_multi.py || { echo "scripts/train_multi.py(작업 트리)가 검토본(2c313ed)과 다르다"; exit 1; }   # codex(10/14): HEAD 가 아니라 실제로 돌 파일
# 매니페스트의 항목 수·base_state 를 직접 확인한다 (로그 표기와 별개로)
python3 -c "import json,sys; m=json.load(open('configs/datasets/$man.json')); sys.exit(0 if len(m)==$nent and all(e.get('base_state')=='zero' for e in m) else 1)" \
  || { echo "$man 이 $nent 항목 전부 base_state zero 가 아니다"; exit 1; }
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
# 역검증: 가중 샘플링 줄이 나올 때까지 최대 8 분, 프레임·에피소드·파라미터·배치·입력 모드를 값으로 확인, 안 맞으면 죽인다
for i in $(seq 1 48); do sleep 10; kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }; grep -q "Weighted sampling active" $L && break; done
ok=1
grep -qE "TOTAL +$tot frames" $L || { echo "!! $d TOTAL 이 $tot frames 가 아니다 — 에피소드 제외가 안 먹었다"; ok=0; }
grep -q "num_learnable_params=$params" $L || { echo "!! $d 파라미터가 $params 가 아니다"; ok=0; }
grep -q "Effective batch size: 8 x 4 = 32" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
grep -q "Weighted sampling active" $L || { echo "!! $d 가중 샘플링이 안 켜졌다"; ok=0; }
grep -q "lr_schedule active" $L && { echo "!! $d lr_schedule 이 켜졌다 — J14 짝은 스케줄 없음"; ok=0; }
grep -q "state_dropout active" $L && { echo "!! $d state_dropout 이 켜졌다 — J14 짝은 드롭아웃 없음"; ok=0; }
grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
# codex(10/14): 합계만이 아니라 바뀐 데이터셋 줄을 직접 — 제외가 t08 에 먹었나(98 ep), J50 은 0930 72 ep 가 들어갔나
grep -qE "task08_takeout_and_put_beaker +98 ep +35,247 frames" $L || { echo "!! $d task08 이 98 ep / 35,247 이 아니다"; ok=0; }
grep -qE "task07_open_refrigerator +156 ep +57,502 frames" $L || { echo "!! $d task07 이 156 ep / 57,502 가 아니다"; ok=0; }
if [ "$1" = t08add ]; then grep -qE "task08_takeout_and_put_beaker_0930 +72 ep +29,453 frames" $L || { echo "!! $d 0930 이 72 ep / 29,453 이 아니다"; ok=0; }
else grep -q "task08_takeout_and_put_beaker_0930" $L && { echo "!! $d J49 에 0930 이 들어갔다"; ok=0; }; fi
n=$(grep -c "\[base_state=zero\]" $L || true); [ "$n" = $nent ] || { echo "!! $d base_state=zero 항목이 $n 개 ($nent 이어야)"; ok=0; }
n=$(grep -c "\[task_onehot=" $L || true); [ "$n" = $nent ] || { echo "!! $d 원핫 항목이 $n 개 ($nent 이어야)"; ok=0; }
[ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }
echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
exit 0
