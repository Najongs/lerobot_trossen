#!/bin/bash
# 레포 고정본. 큐 J45·J46 (loop_board 큐 · lerobot_trossen eval_real_list 「10/15~ 비교 라운드」 C4·C2′) — J14(#2) 레시피에서 **입력 하나만** 바꾼 실기 짝.
#   vel   = J45: 매니페스트 all11_tr_hot_gist30_vel.json = all11_tr_hot_gist30.json 27 항목 전부 base_state "zero" → "vel"
#           (state 14·15 칸에 베이스 속도를 넣는다. 27셋 모두 16D 이고 그 두 칸 std > 0 — 10/14 meta/stats 실측). 27D 그대로라 파라미터는 J14 와 같다.
#           질문: 베이스 속도를 state 에 넣으면 실기에서 나빠지나(시연 state 속도 = 명령 복사 → 누수) — C4.
#   nohot = J46: 매니페스트 all11_tr_nohot_gist30.json = J14 매니페스트에서 task_onehot 만 뺀 것(에피소드·가중치·base_state 같음, 10/14 대조).
#           state 16D(베이스 0) → 파라미터 = J14 − 2×11×512 (state 투영 두 개) = 51,617,680.
#           질문: 원핫 없는 11단계 모델이 단계별 실기에서 #2 보다 나쁜가 — 원핫을 쓸 이유가 실기에 있나.
# 공통: 청크 100 · lr 3e-5 고정(스케줄 없음) · 4장×8(유효 32) · 60K · 15K 마다 저장 · 시드 1000 (J14 s1000 과 같은 시드).
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist30_vel_nohot.sh vel|nohot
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
  vel)   tag=c100_gist30_vel;   man=all11_tr_hot_gist30_vel; hash=539e7626be919ae1;   port=30070; gpus=$GA; params=51628944 ;;
  nohot) tag=c100_gist30_nohot; man=all11_tr_nohot_gist30;   hash=88546020e2921d90; port=30071; gpus=$GB; params=51617680 ;;
  *) echo "사용: $0 vel|nohot"; exit 1 ;;
esac
seed=1000; d=exp_all11_${tag}_s${seed}
[ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
[ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
[ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }
# data_audit·codex 가 본 파일의 해시로 고정
[ "$(sha256sum configs/datasets/$man.json | cut -c1-16)" = "$hash" ] || { echo "매니페스트 해시가 $hash 가 아니다 — 검토한 파일이 아니다"; exit 1; }
# codex(10/14): 검토한 train_multi.py 고정 — 2c313ed 와 다르면 거부
git diff --quiet 2c313ed HEAD -- scripts/train_multi.py || { echo "scripts/train_multi.py 가 검토본(2c313ed)과 다르다"; exit 1; }
# codex(10/14): 로그는 vel 을 표기하지 않으므로(train_multi.py:2178) 매니페스트에서 모드를 직접 확인한다
want=$([ "$1" = vel ] && echo vel || echo zero)
python3 -c "import json,sys; m=json.load(open('configs/datasets/$man.json')); sys.exit(0 if len(m)==27 and all(e.get('base_state')=='$want' for e in m) else 1)" \
  || { echo "$man 의 base_state 가 27 항목 전부 $want 가 아니다"; exit 1; }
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
grep -qE "TOTAL +19615 ep +6,461,644 frames" $L || { echo "!! $d TOTAL 이 19615 ep / 6,461,644 frames 가 아니다"; ok=0; }
grep -q "num_learnable_params=$params" $L || { echo "!! $d 파라미터가 $params 가 아니다"; ok=0; }
grep -q "Effective batch size: 8 x 4 = 32" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
grep -q "Weighted sampling active" $L || { echo "!! $d 가중 샘플링이 안 켜졌다"; ok=0; }
grep -q "lr_schedule active" $L && { echo "!! $d lr_schedule 이 켜졌다 — J14 짝은 스케줄 없음"; ok=0; }
grep -q "state_dropout active" $L && { echo "!! $d state_dropout 이 켜졌다 — J14 짝은 드롭아웃 없음"; ok=0; }
grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
if [ "$1" = vel ]; then
  # vel 은 기본값이라 로그에 표시가 없다 — zero 표시가 **하나도 없어야** 하고 원핫 27 항목은 그대로
  n=$(grep -c "\[base_state=zero\]" $L || true); [ "$n" = 0 ] || { echo "!! $d base_state=zero 항목이 $n 개 — vel 이 안 먹었다"; ok=0; }
  n=$(grep -c "\[task_onehot=" $L || true); [ "$n" = 27 ] || { echo "!! $d 원핫 항목이 $n 개 (27 이어야)"; ok=0; }
else
  n=$(grep -c "\[base_state=zero\]" $L || true); [ "$n" = 27 ] || { echo "!! $d base_state=zero 항목이 $n 개 (27 이어야)"; ok=0; }
  n=$(grep -c "\[task_onehot=" $L || true); [ "$n" = 0 ] || { echo "!! $d 원핫 항목이 $n 개 — 원핫이 남아 있다"; ok=0; }
fi
[ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; pkill -f "output_dir=/raid/kiro-ai/outputs/act/$d" || true; exit 1; }
echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
exit 0
