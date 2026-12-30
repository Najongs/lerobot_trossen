#!/bin/bash
# 레포 고정본. 상대 EEF 행동공간 (arXiv 2509.18644, train_multi.py 모듈 docstring ``action_space``) -- 이 사본의 두 런은 state 유지(J58 레시피).
# 실기 병목: 모델이 카메라로 물체 자리 어긋남을 보정하지 않고 시연 관절 자세로 그대로 간다 (lerobot_trossen
#   docs/najy_attempts_insights_1014.md 인사이트 1). 팔 state 드롭아웃 J42~J44 는 행동이 절대 관절 그대로라 이득 없음.
# 시드 짝 (10/17 오후, J61·J62): J58(rel_eef + state 유지) 레시피 그대로 시드만 2000·3000 -- launch_c100_gist30_reef.sh 의 사본.
#   J58 이 60K 에서 IK 실패 0·조작 8/8 로 실기 1순위가 됐다. sandia J59·J60 이 J57(state 제거) 시드 2000·3000 이라
#   이 둘이 끝나면 state 유무가 시드 3개씩 -- state 효과를 시드 폭과 갈라 읽는다.
#   exp_all11_c100_gist30_reef_s2000  GPU 0~3 포트 30073 · exp_all11_c100_gist30_reef_s3000  GPU 4~7 포트 30074
# 4장×8(유효 32), 60K, 15K 마다 저장. 기대값(프레임·파라미터)은 data_audit 와 스모크(10/16) 실측.
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist30_reef_seeds.sh
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --steps=60000 --wandb.enable=false --batch_size=8"
# nvidia-smi -L (10/16): 0..3 / 4..7
GA="GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6"
GB="GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211,GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe"
FRAMES="19615 ep +6,461,644 frames"   # J14 와 같은 프레임 (data_audit ① 실측)
RUNS=(
  "c100_gist30_reef all11_tr_hot_gist30_reef 30073 $GA 51635600 0 2000"
  "c100_gist30_reef all11_tr_hot_gist30_reef 30074 $GB 51635600 0 3000"
)
# ── 사전 검사 (두 런 다) -- 하나라도 걸리면 아무것도 띄우지 않는다
for r in "${RUNS[@]}"; do read -r tag man port gpus params sf seed <<< "$r"; d=exp_all11_${tag}_s${seed}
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
for r in "${RUNS[@]}"; do read -r tag man port gpus params sf seed <<< "$r"; d=exp_all11_${tag}_s${seed}; L=/raid/kiro-ai/logs/act/$d.log
  echo "=== launch $(date -Is) git $SHA manifest configs/datasets/$man.json sha256 $(sha256sum configs/datasets/$man.json | cut -c1-16)" >> $L
  CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=4 \
    --main_process_port=$port $COMMON --multi.manifest=configs/datasets/$man.json --seed=$seed \
    --output_dir=/raid/kiro-ai/outputs/act/$d >> $L 2>&1 &
  PIDS[$d]=$!; echo "$d -> GPU [$gpus] port $port (pid ${PIDS[$d]})"
done
# 역검증: 파라미터 줄이 나올 때까지 최대 30 분. rel_eef 통계 패스가 메인 랭크 → 나머지 랭크로 두 번 돈다 -- 이 런처를
# steps 20 으로 그대로 돌린 실측(10/17, 두 런 동시): 메인 빌드 254 s · 비메인 6개 빌드+정책 288 s. lerobot_train 의
# wait_for_everyone 두 곳이 NCCL 기본 타임아웃 10 분 안이어야 한다 (torch 2.7 default_pg_nccl_timeout) -- 여유 약 2배.
# 프레임·파라미터·배치·두 플래그 줄을 값으로 확인, 안 맞으면 그 런만 죽인다 (pid kill).
# ⚠ 이 런처를 명령줄에 「--output_dir=…<런 이름>」 이 문자 그대로 들어간 래퍼 셸로 띄우지 마라 -- kill_run 의 pkill 이 그 셸도 죽인다.
# 한 런을 죽인다: uv pid 와 그 자식(accelerate), 그리고 랭크(--output_dir 에 그 런 이름) -- pkill -f 에 문자 그대로의
# 패턴을 쓰면 이 스크립트 자신이 걸리므로 대괄호 기법. reef_s2000 패턴은 reef_s3000 에 안 걸린다.
kill_run() { pkill -P $1 2>/dev/null || true; kill $1 2>/dev/null || true; pkill -f "[o]utput_dir=/raid/kiro-ai/outputs/act/$2" || true; }
fail=0
for r in "${RUNS[@]}"; do read -r tag man port gpus params sf seed <<< "$r"; d=exp_all11_${tag}_s${seed}; L=/raid/kiro-ai/logs/act/$d.log; pid=${PIDS[$d]}
  for i in $(seq 1 180); do kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; fail=1; continue 2; }
    grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; kill_run $pid $d; fail=1; continue 2; }
    grep -q "num_learnable_params" $L && break; sleep 10; done
  ok=1
  grep -qE "TOTAL +$FRAMES" $L || { echo "!! $d TOTAL 이 $FRAMES 가 아니다"; ok=0; }
  grep -q "num_learnable_params=$params" $L || { echo "!! $d 파라미터가 $params 가 아니다"; ok=0; }
  grep -q "Effective batch size: 8 x 4 = 32" $L || { echo "!! $d 유효 배치가 8 x 4 = 32 가 아니다"; ok=0; }
  grep -q "Weighted sampling active" $L || { echo "!! $d 가중 샘플링이 안 켜졌다"; ok=0; }
  grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
  grep -q "action_space=rel_eef active" $L || { echo "!! $d rel_eef 줄이 없다"; ok=0; }
  grep -q "env_stage_token: observation.environment_state 11D" $L || { echo "!! $d ENV 토큰 줄이 없다"; ok=0; }
  if [ "$sf" = 1 ]; then grep -q "state_free active" $L || { echo "!! $d state_free 줄이 없다"; ok=0; }
  else grep -q "state_free active" $L && { echo "!! $d 대조 런인데 state_free 가 켜졌다"; ok=0; }; fi
  if [ $ok = 1 ]; then
    echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L) · $(grep -o 'num_learnable_params=[0-9]*' $L)"
  else
    echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; kill_run $pid $d; fail=1
  fi
done
exit $fail
