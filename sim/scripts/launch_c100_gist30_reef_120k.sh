#!/bin/bash
# 레포 고정본. 상대 EEF 두 레시피(J58 state 유지 · J57 state 제거)를 60K → 120K 로 이어받기 (10/18, J63·J64).
#   왜: 사용자(10/18) 「학습량을 올려서 개선 가능한 부분들 테스트」. 60K 의 약점 -- GIST 장면 t05 IK 실패(J57 94·J58 16/2760),
#   우리 ho t11 출발(J57 .30·J58 .68), 잡기 40틱 전 R²(.58~.72) -- 이 덜 구운 탓인가. 선례 J30(gist30 관절 60K→120K, §94.46):
#   출발 지표는 그대로, 예측 청크 떨림만 30~50% 줄었다. IK 실패가 청크 떨림·튐에서 오면 120K 에서 줄어야 한다.
#   J63 exp_all11_c100_gist30_reef_s1000_120k     (J58 60K 사본에서) GPU 0~3 포트 30075
#   J64 exp_all11_c100_gist30_reef_sf_s1000_120k  (J57 60K 사본에서) GPU 4~7 포트 30076
#   방식은 launch_c100_gist_more.sh R2 와 같다: 60K 체크포인트(training_state 포함)를 **새 디렉터리로 복사**하고 거기서
#   --resume=true --steps=120000. 원본 런(60K public 의 출처)은 건드리지 않는다. resume 은 저장된 전처리기(rel_eef 정규화 통계)·
#   optimizer(두 group 3e-5·1e-5)·rng 를 복원한다; ACT scheduler None. --multi.manifest 는 draccus 전에 떼어지므로 다시 준다.
#   run 디렉터리의 multi_manifest.json·joint_action_stats.json 도 복사한다(_check_action_space_resume 와 로봇 어댑터가 읽는다).
#   저장 75K·90K·105K·120K.
#   codex(10/18) 반영: lerobot_train.py:219 는 resume 에도 정규화 통계를 **현재 데이터셋에서 다시 계산해** 넘긴다(저장본을 쓰지 않는다)
#   → 스모크가 60020 체크포인트의 전·후처리기 텐서를 60K 것과 **정확히** 비교한다. 매니페스트는 원본 사본과 현재 파일이 같아야 띄운다
#   (train_multi 가 사본을 현재 매니페스트로 덮어쓰므로). 복사본 model.safetensors sha256 대조 · missing/unexpected key 줄 0 ·
#   복사를 다 끝낸 뒤에 띄운다(한 런만 뜨고 런처가 죽는 일 방지) · 본런은 같은 런의 스모크 OK 표식이 있어야 뜬다.
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_gist30_reef_120k.sh smoke     (두 런 사본에서 60000→60020, 포그라운드, 끝나면 삭제)
#       MIN_FREE_MIB=15000 scripts/launch_c100_gist30_reef_120k.sh resume    (본런 둘)
#       MIN_FREE_MIB=15000 scripts/launch_c100_gist30_reef_120k.sh continue <s|sf>  (중간 사망 뒤 그 런의 last 에서)
# 역검증(투입 뒤): 파라미터(J58 51635600 · J57 51606416) · TOTAL 19615 ep 6,461,644 frames · 8 x 4 = 32 · Weighted sampling ·
#   rel_eef/ENV 줄 · state_free 는 J64 에만 · 첫 loss < 0.5(가중치 복원; 새 초기화면 ≈4.3).
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
MODE=${1:?smoke|resume|continue}
O=/raid/kiro-ai/outputs/act
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=15000 --wandb.enable=false --batch_size=8"
GA="GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91,GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6"
GB="GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211,GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe"
FRAMES="19615 ep +6,461,644 frames"
# src man port gpus params sf
ALL=(
  "c100_gist30_reef    all11_tr_hot_gist30_reef    30075 $GA 51635600 0"
  "c100_gist30_reef_sf all11_tr_hot_gist30_reef_sf 30076 $GB 51606416 1"
)
case $MODE in
  smoke|resume) RUNS=("${ALL[@]}") ;;
  continue) case ${2:?continue 는 s|sf} in s) RUNS=("${ALL[0]}") ;; sf) RUNS=("${ALL[1]}") ;; *) echo "s|sf"; exit 1 ;; esac ;;
  *) echo "인자는 smoke|resume|continue"; exit 1 ;;
esac
if [ $MODE = smoke ]; then STEPS=60020; SUF=_120k_smoke; COMMON="$COMMON --log_freq=5"; else STEPS=120000; SUF=_120k; fi
name(){ echo exp_all11_${1}_s1000$SUF; }
# ── 사전 검사 -- 하나라도 걸리면 아무것도 띄우지 않는다
for r in "${RUNS[@]}"; do read -r tag man port gpus params sf <<< "$r"; d=$(name $tag); OUT=$O/$d; SRC=$O/exp_all11_${tag}_s1000
  [ $MODE = smoke ] && port=$((port + 10))
  [ -f configs/datasets/$man.json ] || { echo "매니페스트 없음: $man"; exit 1; }
  if [ $MODE = continue ]; then
    [ -f $OUT/checkpoints/last/pretrained_model/train_config.json ] || { echo "이어받을 last 가 없다: $OUT"; exit 1; }
    pgrep -f "[o]utput_dir=$OUT( |$)" >/dev/null && { echo "이미 돌고 있다: $d"; exit 1; }
  else
    [ -e $OUT ] && { echo "이미 있음: $d"; exit 1; }
    [ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
    CK=$SRC/checkpoints/060000
    for f in pretrained_model/train_config.json pretrained_model/model.safetensors pretrained_model/config.json \
      pretrained_model/policy_preprocessor.json pretrained_model/policy_preprocessor_step_3_normalizer_processor.safetensors \
      pretrained_model/policy_postprocessor.json pretrained_model/policy_postprocessor_step_0_unnormalizer_processor.safetensors training_state/optimizer_state.safetensors training_state/optimizer_param_groups.json training_state/rng_state.safetensors training_state/training_step.json; do
      [ -f $CK/$f ] || { echo "60K 체크포인트에 $f 가 없다: $CK"; exit 1; }; done
    [ "$(python3 -c "import json;print(json.load(open('$CK/training_state/training_step.json'))['step'])")" = 60000 ] || { echo "training_step ≠ 60000: $CK"; exit 1; }
    for f in multi_manifest.json joint_action_stats.json; do [ -f $SRC/$f ] || { echo "원본 런에 $f 가 없다: $SRC"; exit 1; }; done
    [ $MODE = resume ] && { [ -f /raid/kiro-ai/logs/act/${d}_smoke.ok ] || { echo "스모크 OK 표식이 없다 — smoke 먼저: ${d}_smoke.ok"; exit 1; }; }
  fi
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$SRC/multi_manifest.json')) == json.load(open('configs/datasets/$man.json')) else 1)" \
    || { echo "원본 런의 매니페스트 사본과 configs/datasets/$man.json 이 다르다"; exit 1; }
  ss -ltn 2>/dev/null | grep -q ":$port " && { echo "포트 $port 사용 중"; exit 1; }
  for u in ${gpus//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
    || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
    for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
      tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done
done
SHA=$(git rev-parse --short HEAD)
# ── 복사를 전부 끝낸 뒤에 띄운다
for r in "${RUNS[@]}"; do read -r tag man port gpus params sf <<< "$r"; d=$(name $tag); OUT=$O/$d; SRC=$O/exp_all11_${tag}_s1000
  if [ $MODE != continue ]; then
    mkdir -p $OUT/checkpoints && cp -r $SRC/checkpoints/060000 $OUT/checkpoints/060000 && ln -s 060000 $OUT/checkpoints/last
    cp $SRC/multi_manifest.json $SRC/joint_action_stats.json $OUT/
    for f in pretrained_model/model.safetensors training_state/optimizer_state.safetensors; do
      [ "$(sha256sum < $SRC/checkpoints/060000/$f)" = "$(sha256sum < $OUT/checkpoints/060000/$f)" ] || { echo "복사본 $f sha256 불일치: $d"; exit 1; }; done
    echo "복사 완료: $OUT/checkpoints/060000 ($(du -sh $OUT/checkpoints/060000 | cut -f1), model·optimizer sha256 일치)"
  else echo "continue $d: $(tr -d ' \n' < $OUT/checkpoints/last/training_state/training_step.json)"; fi
done
declare -A PIDS
for r in "${RUNS[@]}"; do read -r tag man port gpus params sf <<< "$r"; d=$(name $tag); OUT=$O/$d; SRC=$O/exp_all11_${tag}_s1000; L=/raid/kiro-ai/logs/act/$d.log
  [ $MODE = smoke ] && port=$((port + 10))
  echo "=== launch($MODE) $(date -Is) git $SHA src $SRC manifest configs/datasets/$man.json sha256 $(sha256sum configs/datasets/$man.json | cut -c1-16)" >> $L
  CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=4 \
    --main_process_port=$port $COMMON --multi.manifest=configs/datasets/$man.json \
    --config_path=$OUT/checkpoints/last/pretrained_model/train_config.json \
    --resume=true --steps=$STEPS --output_dir=$OUT >> $L 2>&1 &
  PIDS[$d]=$!; echo "$d -> GPU [$gpus] port $port (pid ${PIDS[$d]})"
done
kill_run() { pkill -P $1 2>/dev/null || true; kill $1 2>/dev/null || true; pkill -f "[o]utput_dir=$O/$2( |$)" || true; }
check() {  # $1 log $2 params $3 sf -- 0 이면 OK
  local L=$1 ok=0
  grep -qE "TOTAL +$FRAMES" $L || { echo "!! TOTAL 이 $FRAMES 가 아니다"; ok=1; }
  grep -q "num_learnable_params=$2" $L || { echo "!! 파라미터가 $2 가 아니다"; ok=1; }
  grep -q "Effective batch size: 8 x 4 = 32" $L || { echo "!! 유효 배치 ≠ 8 x 4 = 32"; ok=1; }
  grep -q "Weighted sampling active" $L || { echo "!! 가중 샘플링 꺼짐"; ok=1; }
  grep -qE "falling back|aggregation failed" $L && { echo "!! 정규화 stats 폴백"; ok=1; }
  grep -q "action_space=rel_eef active" $L || { echo "!! rel_eef 줄 없음"; ok=1; }
  grep -q "env_stage_token: observation.environment_state 11D" $L || { echo "!! ENV 토큰 줄 없음"; ok=1; }
  if [ "$3" = 1 ]; then grep -q "state_free active" $L || { echo "!! state_free 줄 없음"; ok=1; }
  else grep -q "state_free active" $L && { echo "!! state 유지 런인데 state_free 가 켜졌다"; ok=1; }; fi
  grep -q "'resume': True" $L || { echo "!! config 덤프에 'resume': True 가 없다"; ok=1; }
  grep -qiE "missing key|unexpected key" $L && { echo "!! 가중치 로드에 missing/unexpected key 줄"; ok=1; }
  return $ok
}
fail=0
if [ $MODE = smoke ]; then
  for r in "${RUNS[@]}"; do read -r tag man port gpus params sf <<< "$r"; d=$(name $tag); OUT=$O/$d; L=/raid/kiro-ai/logs/act/$d.log
    wait ${PIDS[$d]} || { echo "!! $d 스모크 실패"; tail -20 $L; fail=1; }
    echo "--- $d"; grep -E "step:|num_learnable_params|TOTAL|rel_eef active|state_free active" $L | tail -6 | cut -c1-150
    check $L $params $sf || fail=1
    grep -m1 "step:" $L | grep -qE "step:60(\.0)?K" || { echo "!! 첫 step 줄이 60K 대가 아니다"; fail=1; }
    grep -q "Checkpoint policy after step 60020" $L || { echo "!! 60020 체크포인트 저장 줄이 없다"; fail=1; }
    [ "$(python3 -c "import json;print(json.load(open('$OUT/checkpoints/last/training_state/training_step.json'))['step'])" 2>/dev/null)" = 60020 ] || { echo "!! last training_step ≠ 60020"; fail=1; }
    python3 -c "import re,sys; l=[float(m) for m in re.findall(r'loss:([0-9.]+)', open('$L').read())]; print('첫 loss', l[:3]); sys.exit(0 if l and l[0] < 0.5 else 1)" || { echo "!! 첫 loss ≥ 0.5 — 가중치가 복원되지 않았다"; fail=1; }
    # resume 은 정규화 통계를 데이터셋에서 다시 계산한다 -- 60K 저장본과 텐서가 정확히 같아야 같은 행동공간이다
    uv run --no-sync python -c "
import sys
from safetensors.numpy import load_file
import numpy as np
a, b = sys.argv[1], sys.argv[2]; bad = 0
for f in ('policy_preprocessor_step_3_normalizer_processor.safetensors', 'policy_postprocessor_step_0_unnormalizer_processor.safetensors'):
    x, y = load_file(f'{a}/{f}'), load_file(f'{b}/{f}')
    if x.keys() != y.keys(): print('!! 키가 다르다', f); bad = 1; continue
    d = [k for k in x if not np.array_equal(x[k], y[k])]
    print(f, len(x), '텐서', '같음' if not d else f'다름 {d[:5]}'); bad |= bool(d)
sys.exit(bad)" $O/exp_all11_${tag}_s1000/checkpoints/060000/pretrained_model $OUT/checkpoints/060020/pretrained_model \
      || { echo "!! 60020 전·후처리기 통계가 60K 와 다르다"; fail=1; }
    mv $L /raid/kiro-ai/logs/act/$d.log.smoke-$(date +%H%M); rm -rf $OUT
    [ $fail = 0 ] && echo "$(date -Is) git $SHA" > /raid/kiro-ai/logs/act/${d%_smoke}_smoke.ok
  done
  [ $fail = 0 ] && echo "스모크 OK — 사본 삭제, 로그는 *.log.smoke-*" || echo "스모크 역검증 실패"
  exit $fail
fi
for r in "${RUNS[@]}"; do read -r tag man port gpus params sf <<< "$r"; d=$(name $tag); L=/raid/kiro-ai/logs/act/$d.log; pid=${PIDS[$d]}
  for i in $(seq 1 180); do kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; kill_run $pid $d; fail=1; continue 2; }
    grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; kill_run $pid $d; fail=1; continue 2; }
    grep -q "num_learnable_params" $L && break; sleep 10; done
  if check $L $params $sf; then echo "$d 역검증 OK: $(grep -oE 'TOTAL +[0-9]+ ep +[0-9,]+ frames' $L | tail -1) · $(grep -o 'num_learnable_params=[0-9]*' $L | tail -1)"
  else echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; kill_run $pid $d; fail=1; fi
done
exit $fail
