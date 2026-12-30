#!/bin/bash
# 레포 고정본. 큐 J51~J54 (loop_board 큐 · §94.63) — #27(J30, gist30 120K) 에서 이어 받아 **단계 조건 방식만** 바꾼 30K 4런.
#   ctrl     = J51: 그대로 +30K (대조 — 이어 학습·새 옵티마이저 상태 효과)
#   heads    = J52: + 단계별 출력 헤드 + 단계별 디코더 쿼리 오프셋 (scripts/act_stage_heads.py, --multi.stage-heads=true)
#   headspad = J53: + 단계 헤드 + pad_hold (에피소드 끝 패딩을 「머물기」 로 감독)
#   pad      = J54: + pad_hold 만 (J53 의 짝 — 헤드가 있어야 pad_hold 가 출발을 망치지 않는가)
# 공통: --policy.path=#27 120K (가중치·config, 옵티마이저는 새로) · 매니페스트 = #27 과 같은 all11_tr_hot_gist30(.json / _padhold.json — pad_hold 키만 다름)
#       청크 100 · lr 3e-5 고정 · 2장×16(유효 32) · 30K · 10K 저장 · 시드 1000 (#27 과 같음)
# 사용: MIN_FREE_MIB=15000 scripts/launch_c100_stageheads.sh ctrl|heads|headspad|pad
set -e
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
mkdir -p /raid/kiro-ai/logs/act
CK=/raid/kiro-ai/outputs/act/exp_all11_c100_gist30_long_s1000_120k/checkpoints/120000/pretrained_model
COMMON="scripts/train_multi.py --multi.recycle-batches=2000 \
  --policy.path=$CK --policy.device=cuda --policy.push_to_hub=false \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --save_freq=10000 --steps=30000 --wandb.enable=false --batch_size=16"
G01="GPU-3878af6f-5468-7888-1e35-3649eeffcbf8,GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91"
G23="GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8,GPU-ae8bd9a1-2d13-43ad-c51a-1551b823efb6"
G45="GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c,GPU-38e04266-131d-44fa-ce68-dfedf8275211"
G67="GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2,GPU-6908d0d7-3b3e-1c20-4fc4-ef03458209fe"
case "$1" in
  ctrl)     sh=false; man=all11_tr_hot_gist30;         hash=8929a4d63ce012db; gpus=$G01; port=30081; params=51628944; npad=0 ;;
  heads)    sh=true;  man=all11_tr_hot_gist30;         hash=8929a4d63ce012db; gpus=$G23; port=30082; params=52274224; npad=0 ;;
  headspad) sh=true;  man=all11_tr_hot_gist30_padhold; hash=2488cb4d60bc2f93; gpus=$G45; port=30083; params=52274224; npad=27 ;;
  pad)      sh=false; man=all11_tr_hot_gist30_padhold; hash=2488cb4d60bc2f93; gpus=$G67; port=30084; params=51628944; npad=27 ;;
  *) echo "사용: $0 ctrl|heads|headspad|pad"; exit 1 ;;
esac
seed=1000; d=exp_all11_c100_gist30_sh_$1_s${seed}
[ -e /raid/kiro-ai/outputs/act/$d ] && { echo "이미 있음: $d"; exit 1; }
[ -e /raid/kiro-ai/logs/act/$d.log ] && { echo "로그가 이미 있음: $d"; exit 1; }
[ -f $CK/model.safetensors ] || { echo "#27 체크포인트 없음: $CK"; exit 1; }
[ "$(sha256sum configs/datasets/$man.json | cut -c1-16)" = "$hash" ] || { echo "매니페스트 해시가 $hash 가 아니다 — 검토한 파일이 아니다"; exit 1; }
# 검토한 코드 고정 — 작업 트리가 검토본과 다르면 거부 (REVIEWED 는 codex 검토 뒤 커밋)
REVIEWED=${REVIEWED:?REVIEWED=<검토한 커밋> 를 줘라}
git diff --quiet $REVIEWED -- scripts/train_multi.py scripts/act_stage_heads.py || { echo "train_multi.py/act_stage_heads.py 가 검토본($REVIEWED)과 다르다"; exit 1; }
ss -ltn 2>/dev/null | grep -q ":$port " && { echo "포트 $port 사용 중"; exit 1; }
for u in ${gpus//,/ }; do m=$(nvidia-smi --id=$u --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null) \
  || { echo "GPU $u 를 읽지 못했다"; exit 1; }; [ "${m:-0}" -ge "${MIN_FREE_MIB:?MIN_FREE_MIB 를 줘라}" ] || { echo "GPU $u 남은 메모리 ${m} MiB < ${MIN_FREE_MIB}"; exit 1; }
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | awk -F', ' -v u=$u '$1==u{print $2}'); do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q train_multi.py && { echo "GPU $u 에 학습 pid $p 가 떠 있다"; exit 1; }; done; done
SHA=$(git rev-parse --short HEAD); L=/raid/kiro-ai/logs/act/$d.log
echo "=== launch $(date -Is) git $SHA manifest configs/datasets/$man.json sha256 $hash · from $CK · stage_heads=$sh" >> $L
CUDA_VISIBLE_DEVICES=$gpus HF_HUB_OFFLINE=1 nohup uv run accelerate launch --multi_gpu --num_processes=2 \
  --main_process_port=$port $COMMON --multi.manifest=configs/datasets/$man.json --multi.stage-heads=$sh --seed=$seed \
  --output_dir=/raid/kiro-ai/outputs/act/$d >> $L 2>&1 &
pid=$!; echo "$d -> GPU [$gpus] port $port (pid $pid)"
kill_run() { pkill -f "[o]utput_dir=/raid/kiro-ai/outputs/act/$d" || true; }
# 역검증: 첫 loss 줄까지 최대 10 분 — 가중치를 실었나(loss < 0.5; 새 초기화면 ≈4.6), 파라미터·배치·헤드·pad_hold 를 값으로 확인
for i in $(seq 1 60); do sleep 10; kill -0 $pid 2>/dev/null || { echo "!! $d 가 죽었다"; tail -5 $L; kill_run; exit 1; }
  grep -qE "Traceback|SystemExit|Error:" $L && { echo "!! $d 로그에 오류"; tail -5 $L; kill_run; exit 1; }; grep -q " step:" $L && break; done
ok=1
grep -qE "TOTAL +19615 ep +6,461,644 frames" $L || { echo "!! $d TOTAL 이 #27 과 다르다"; ok=0; }
grep -q "num_learnable_params=$params" $L || { echo "!! $d 파라미터가 $params 가 아니다"; ok=0; }
grep -q "Effective batch size: 16 x 2 = 32" $L || { echo "!! $d 유효 배치가 16 x 2 = 32 가 아니다"; ok=0; }
grep -q "Weighted sampling active" $L || { echo "!! $d 가중 샘플링이 안 켜졌다"; ok=0; }
grep -q "'pretrained_path': '$CK'" $L || { echo "!! $d pretrained_path 가 #27 120K 가 아니다"; ok=0; }
grep -qE "lr_schedule active|state_dropout active|image_dropout active" $L && { echo "!! $d #27 짝에 없는 옵션이 켜졌다"; ok=0; }
grep -qE "falling back|aggregation failed" $L && { echo "!! $d 정규화 stats 폴백"; ok=0; }
if [ $sh = true ]; then grep -q "stage_heads active: K=11 .* 새로 붙임" $L || { echo "!! $d 단계 헤드가 안 붙었다"; ok=0; }
else grep -q "stage_heads active" $L && { echo "!! $d 대조군에 단계 헤드가 붙었다"; ok=0; }; fi
n=$(grep -c "\[pad_hold\]" $L || true); [ "$n" = $npad ] || { echo "!! $d pad_hold 항목이 $n 개 ($npad 이어야)"; ok=0; }
n=$(grep -c "\[task_onehot=" $L || true); [ "$n" = 27 ] || { echo "!! $d 원핫 항목이 $n 개 (27 이어야)"; ok=0; }
loss=$(grep -oE " step:[0-9]+ .*loss:[0-9.]+" $L | head -1 | grep -oE "loss:[0-9.]+" | cut -d: -f2)
python3 -c "import sys; sys.exit(0 if float('${loss:-9}') < 0.5 else 1)" || { echo "!! $d 첫 loss $loss ≥ 0.5 — 가중치가 안 실렸다"; ok=0; }
[ $ok = 1 ] || { echo "!! 역검증 실패 — $d 를 죽인다 (pid $pid)"; kill_run; exit 1; }
echo "$d 역검증 OK: $(grep -o 'num_learnable_params=[0-9]*' $L) · 첫 loss $loss · pad_hold $npad · stage_heads $sh"
exit 0
