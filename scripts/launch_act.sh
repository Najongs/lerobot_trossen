#!/usr/bin/env bash
# ACT 실험 하나를 **GPU 1장**에 띄운다.
#
# 왜 DDP 2장이 아니라 1장인가 (2026-09-26 실측, docs/mobile_base_investigation.md §40):
#
#   DDP 2장 x 배치 16   GPU 당 11.0 samples/s
#   단일 1장 x 배치 16   GPU 당 18.8 samples/s (합성 텐서, 데이터로더 제외)
#                        -> 데이터 대기 29% 를 빼도 13.3 samples/s
#
#   DDP 는 매 스텝 all-reduce 로 동기화하고, lerobot 이 find_unused_parameters=True 를
#   하드코딩해(lerobot_train.py:152) 매 iteration 오토그라드 그래프를 한 번 더 훑는다.
#   ACT 에는 조건부 연산이 없어서 -- 학습 로그에 "did not find any unused parameters"
#   경고가 매번 찍힌다 -- 그 비용이 순수 낭비다.
#
#   GPU 8장이면 DDP 4쌍 대신 **단일 8개**를 띄울 수 있다. 실험 병렬도가 2배가 되고,
#   설정 변형을 비교하는 이 작업에서는 그게 런 하나의 속도보다 중요하다.
#
# 배치 32 를 쓰는 이유: 유효 배치를 DDP 2x16 과 같게 맞춘다. 배치 16 의 GPU 메모리가
# 11.2GB 이므로 32 는 약 22GB -- V100 32GB 에 들어간다 (2호기가 RTX 3090 24GB 에서
# 배치 32 로 도는 것이 실증이다).
#
# ⛔ video_backend 는 **pyav 를 쓴다.** torchcodec 을 권했다가 되돌렸다:
#   단일 스레드에서는 pyav 보다 빠르고 픽셀도 100% 동일한데(40 프레임, 최대 절대차
#   0.000000), **멀티프로세스 데이터로더에서 간헐적으로 죽는다.**
#   실측: num_workers=0 은 40 배치 정상(0.49 b/s), num_workers=4 는 배치 하나는
#   통과하고 40 배치를 돌리면 워커에서 RuntimeError 가 난다.
#   2호기도 같은 증상을 봤다 -- 첫 200 스텝은 data_s 0.047(pyav 의 1/4)로 빠르다가 멈춤.
#   학습은 num_workers>0 이 필수이므로 torchcodec 은 쓸 수 없다.
set -u
n=${1:?사용법: $0 <실험이름> <GPU번호> <매니페스트> [추가인자...]}
g=${2:?GPU 번호}
manifest=${3:?매니페스트 이름 (configs/datasets/<이름>.json)}
shift 3

out=/raid/kiro-ai/outputs/act/$n
log=/raid/kiro-ai/logs/act/$n.log
mkdir -p "$(dirname "$log")"
[[ -d "$out" ]] && { echo "⛔ $out 이 이미 있다. 덮어쓰기 전에 확인할 것"; exit 1; }

# 남은 메모리로 고른다 (util 이 아니라) -- 전역 규칙
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$g")
(( free < 24000 )) && { echo "⛔ GPU $g 여유 ${free}MiB -- 배치 32 에 24GB 필요"; exit 1; }

CUDA_VISIBLE_DEVICES=$g nohup .venv/bin/python scripts/train_multi.py \
  --multi.manifest="configs/datasets/${manifest}.json" \
  --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --policy.chunk_size=30 --policy.n_action_steps=30 \
  --dataset.video_backend=pyav --num_workers=8 \
  --dataset.image_transforms.enable=true \
  --output_dir="$out" \
  --batch_size=32 --save_freq=10000 --wandb.enable=false \
  "$@" >>"$log" 2>&1 &
echo "$n -> GPU $g (여유 ${free}MiB) · 배치 32 · pyav · $manifest"
echo "  로그 $log"
