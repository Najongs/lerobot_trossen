#!/bin/bash
# 레포 고정본. task01·02·03 단계 전문가 — **우리 데이터 전부(홀드아웃 없음) + 120K** (사용자 10/19 「우리 데이터셋 다 써서 해보란말이야.
#   아끼지 말고 말이야 홀드아웃없이」 · 「학습량도 좀 올리고」). launch_solo_t123.sh(J67~J70, 60K·홀드아웃 남김)를 대신한다.
# 레시피 = J47(#51) 그대로(c100 · GIST 0.43 · 원핫 없음 16D · base zero · lr 3e-5 · 일정 lr), 매니페스트·스텝만 다르다:
#   우리 데이터 전 ep + GIST 학습 ∪ GIST 홀드아웃(품질 제외 ep 는 그대로 뺀다). 120K, 15K 마다 저장 -- lr 이 일정하므로
#   60K 체크포인트는 60K 단독 학습과 가중치 갱신 경로가 같다(train_config 의 steps 만 120000) → 60K 를 먼저 올려 10/20 오전 실기, 120K 는 그 뒤.
# 1호기(DGX1) 두 런 -- 넷을 같이 띄우면 CPU 가 막힌다(10/19 21:47 실측 1.6 s/step). t01·t02 상대 EEF 는 2호기(sandia).
#   J72 t02  task02_gist30_solo_all   우리 133 ep + GIST task2 1,841 ep   GPU 0·1
#   J74 t03  task03_gist30_solo_all   우리 117 ep + GIST task3 2,086 ep   GPU 4·5   (GIST no_motion 758·806·334 은 뺐다 -- codex 10/19)
# 사용: MIN_FREE_MIB=15000 scripts/launch_solo_all.sh   (STEPS=20 이면 스모크 -- 출력 이름에 _smoke)
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
STEPS=${STEPS:-120000}; SFX=""; [ "$STEPS" -lt 1000 ] && SFX=_smoke   # 스모크만 접미사 (codex 10/19: 60000 같은 본 길이를 _smoke 로 부르지 않게)
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=$STEPS --wandb.enable=false --batch_size=16"
# nvidia-smi -L (10/19)
G01="GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91"
G23="GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6"
G45="GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211"
G67="GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe"
seed=1000
# tag manifest port gpus "ep frames" params reef
RUNS=(
  "task02_c100_gist30_soloall task02_gist30_solo_all 30095 $G01 1974_857,539 51617680 0"
  "task03_c100_gist30_soloall task03_gist30_solo_all 30096 $G45 2203_329,509 51617680 0"
)
# ── 사전 검사 (네 런 다) -- 하나라도 걸리면 아무것도 띄우지 않는다
for r in "${RUNS[@]}"; do read -r tag man port gpus fr params reef <<< "$r"; d=exp_${tag}_s${seed}${SFX}
  [ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
  [ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
  [ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }
  ss -ltn 2>/dev/null | grep -q ":$port " && { echo "포트 $port 사용 중"; exit 1; }
  for u in ${gpus//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
    || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
    for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
      tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done
done
SHA=$(git rev-parse --short HEAD)
declare -A PIDS
for r in "${RUNS[@]}"; do read -r tag man port gpus fr params reef <<< "$r"; d=exp_${tag}_s${seed}${SFX}; L=/raid/kiro-ai/logs/act/$d.log
  echo "=== launch $(date -Is) git $SHA manifest configs/datasets/$man.json sha256 $(sha256sum configs/datasets/$man.json | cut -c1-16) launcher $(sha256sum "$0" | cut -c1-16)" >> $L
  CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=2 \
    --main_process_port=$port $COMMON --multi.manifest=configs/datasets/$man.json --seed=$seed \
    --output_dir=/raid/kiro-ai/outputs/act/$d >> $L 2>&1 &
  PIDS[$d]=$!; echo "$d -> GPU [$gpus] port $port (pid ${PIDS[$d]})"
done
# 역검증: 파라미터 줄이 나올 때까지 최대 30 분 (rel_eef 통계 패스가 랭크마다 돈다 -- launch_c100_gist30_reef.sh 실측 메인 254 s).
# 한 런을 죽인다: uv pid 와 자식, 랭크(--output_dir 에 그 런 이름 + 끝 공백 없는 접미 구분) -- 대괄호 기법.
# ⚠ task02_..._il 패턴은 task02_..._il_reef 런에도 걸린다 → 출력 경로 끝을 「_s1000${SFX}」 까지 넣고 뒤에 공백을 붙여 가른다.
kill_run() { pkill -P $1 2>/dev/null || true; kill $1 2>/dev/null || true; pkill -f "[o]utput_dir=/raid/kiro-ai/outputs/act/$2( |$)" || true; }
fail=0
for r in "${RUNS[@]}"; do read -r tag man port gpus fr params reef <<< "$r"; d=exp_${tag}_s${seed}${SFX}; L=/raid/kiro-ai/logs/act/$d.log; pid=${PIDS[$d]}
  ep=${fr%%_*}; frames=${fr#*_}
  # 스모크(STEPS=20)는 30 분 안에 정상 종료할 수 있다 -- 「End of training」 이 있으면 죽은 것이 아니라 끝난 것 (10/19 스모크 t03)
  for i in $(seq 1 180); do kill -0 $pid 2>/dev/null || grep -q "End of training" $L || { echo "!! $d 가 죽었다"; tail -5 $L; fail=1; continue 2; }
    grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; kill_run $pid $d; fail=1; continue 2; }
    grep -q "num_learnable_params" $L && grep -q "Weighted sampling active" $L && break; sleep 10; done   # 가중 줄은 파라미터 줄 뒤 DataLoader 에서 나온다 (codex 10/19)
  ok=1
  grep -qE "TOTAL +$ep ep +$frames frames" $L || { echo "!! $d TOTAL 이 $ep ep $frames 가 아니다"; ok=0; }
  grep -q "num_learnable_params=$params" $L || { echo "!! $d 파라미터가 $params 가 아니다"; ok=0; }
  grep -q "Effective batch size: 16 x 2 = 32" $L || { echo "!! $d 유효 배치가 16 x 2 = 32 가 아니다"; ok=0; }
  grep -qE "Weighted sampling active: task0[123]_[a-z_]+=1, task[123]-[a-z-]+=0\.43\s*$" $L || { echo "!! $d 가중치가 우리 1 · GIST 0.43 이 아니다"; ok=0; }
  grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
  grep -q "\[task_onehot=" $L && { echo "!! $d 원핫 줄이 있다 (전문가는 원핫 없음)"; ok=0; }
  [ "$(grep -c '\[base_state=zero\]' $L)" -ge 2 ] || { echo "!! $d [base_state=zero] 가 2줄 미만"; ok=0; }
  grep -qE "env_stage_token|state_free active|state_dropout active|lr_schedule active" $L && { echo "!! $d 레시피 밖 플래그 줄"; ok=0; }
  if [ "$reef" = 1 ]; then grep -q "action_space=rel_eef active" $L || { echo "!! $d rel_eef 줄이 없다"; ok=0; }
  else grep -q "action_space=rel_eef active" $L && { echo "!! $d 관절 런인데 rel_eef 가 켜졌다"; ok=0; }; fi
  if [ $ok = 1 ]; then
    echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L | head -1) · $(grep -o 'num_learnable_params=[0-9]*' $L | head -1)"
  else
    echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; kill_run $pid $d; fail=1
  fi
done
exit $fail
