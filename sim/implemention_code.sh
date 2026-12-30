# ---------------------------------------------------------------------------
# Dataset prep (1회성). takeout_and_put_beaker(eval 환경) + task8(다른 환경) 혼합용.
# lerobot 0.4.1은 학습 시점 데이터셋 혼합을 지원하지 않아 디스크에서 미리 병합해야 한다.
# ---------------------------------------------------------------------------
#
# 1) kiro를 h264로 재인코딩. task8이 h264, kiro가 av1이라 features 비교(aggregate.py:45-78)에서
#    걸리고, concatenate_video_files는 stream-copy라 코덱이 섞이면 이어붙일 수 없다.
#    키프레임 간격 g=2는 원본과 맞춰야 랜덤 액세스 디코딩이 정확하다.
# ffmpeg -nostdin -v error -y -i <src>.mp4 -c:v libx264 -crf 23 -pix_fmt yuv420p \
#   -x264-params "keyint=2:min-keyint=2:scenecut=0" -vsync 0 -an -movflags +faststart <dst>.mp4
#   (+ meta/info.json 의 features[*].info["video.codec"] 을 "h264" 로 수정)
#
# 2) task8 메타데이터 수리. info.json이 1549/733931로 stale하고 episode_index 71~74가 비어 있다.
#    episode_index 재번호 + index 재계산 + info.json/stats.json 갱신 -> 1545 ep / 730,881 frames.
#
# 3) 병합. 순서가 중요하다: task8을 반드시 앞에 둔다.
#    kiro는 B프레임 지연이 1프레임(first_dts=-512), task8은 3프레임(-1536)이라
#    kiro 뒤에 task8을 붙이면 DTS가 역행해서 muxer가 거부한다. 반대 순서는 안전.
#    video_files_size_in_mb도 올려야 한다. 기본 500MB를 넘으면 aggregate.py:315가 소스 처리
#    도중 파일을 회전시키는데, :140-141이 컬럼 전체에 회전 후 인덱스를 찍어 매핑이 깨진다.
#    (cam_left_wrist 1054MB, cam_right_wrist 1091MB로 둘 다 초과)
# HF_HUB_OFFLINE=1 uv run python -c "
# from lerobot.datasets.aggregate import aggregate_datasets
# aggregate_datasets(
#     repo_ids=['gistailab/task8-swap-beakers-in-fridge_0804',
#               'kiroaiseoul/takeout_and_put_beaker_h264'],
#     aggr_repo_id='kiroaiseoul/takeout_h264_x_task8',
#     video_files_size_in_mb=8000,
# )"
#
# 병합 결과: 1,646 ep / 771,430 frames
#   episode    0~1544  task8 (다른 환경)  730,881 frames   <- head
#   episode 1545~1645  kiro  (eval 환경)   40,549 frames   <- tail

# ---------------------------------------------------------------------------
# Training code
# ---------------------------------------------------------------------------
# CUDA_VISIBLE_DEVICES=0,1
# 병합 데이터셋은 HF_LEROBOT_HOME 기본 위치에 있으므로 repo_id만으로 찾는다.
# (aggr_root=None -> ~/.cache/huggingface/lerobot/<repo_id>). --dataset.root 불필요.
#
# 혼합 비율 실험은 scripts/train_weighted.py 로 돌린다. lerobot_train은 병합 데이터셋을
# 균등 샘플링해서 비율이 프레임 수 비율(head 94.7% / tail 5.3%)로 고정되는데,
# 이 래퍼가 WeightedRandomSampler를 끼워넣어 원하는 비율로 바꾼다. 학습 코드는 안 건드린다.
#   --mix.head_episodes : 병합 시 앞에 둔 데이터셋의 에피소드 수 (task8 = 1545)
#   --mix.head_frac     : head가 차지할 목표 비중 (0.5 = 50:50)
# 검증됨: 8프로세스 accelerate 샤딩 후 실측 head 50.41% / tail 49.59% (25,600 샘플)

# ---------------------------------------------------------------------------
# 이미지 증강 (환경 변화 취약성 대응)
# ---------------------------------------------------------------------------
# lerobot 기본값이 enable=False라 지금까지 모든 런이 증강 없이 돌았다.
# 기본 세트에는 affine(RandomAffine, ±5도 / 이동 5%)이 들어있는데, 조작 정책에서는
# 액션이 이미지 기하와 묶여 있어 이미지만 변형하면 라벨이 어긋난다. 그래서 색상 계열만 쓴다.
# tfs 는 중첩 경로(--...tfs.affine.weight)를 지원하지 않고 딕셔너리 통째로만 받으므로
# 아래처럼 affine 을 뺀 전체를 넘긴다.
AUG_TFS="{'brightness':{'weight':1.0,'type':'ColorJitter','kwargs':{'brightness':[0.8,1.2]}},\
'contrast':{'weight':1.0,'type':'ColorJitter','kwargs':{'contrast':[0.8,1.2]}},\
'saturation':{'weight':1.0,'type':'ColorJitter','kwargs':{'saturation':[0.5,1.5]}},\
'hue':{'weight':1.0,'type':'ColorJitter','kwargs':{'hue':[-0.05,0.05]}},\
'sharpness':{'weight':1.0,'type':'SharpnessJitter','kwargs':{'sharpness':[0.5,1.5]}}}"
# 증강을 끄고 싶으면 아래 3줄(--dataset.image_transforms.*)을 지우면 된다.

HF_HUB_OFFLINE=1 uv run accelerate launch --num_processes=8 scripts/train_weighted.py \
   --mix.head_episodes=1545 \
   --mix.head_frac=0.5 \
   --policy.type=act \
   --policy.repo_id=kiroaiseoul/takeout_h264_x_task8 \
   --dataset.repo_id=kiroaiseoul/takeout_h264_x_task8 \
   --dataset.image_transforms.enable=true \
   --dataset.image_transforms.max_num_transforms=3 \
   --dataset.image_transforms.tfs="$AUG_TFS" \
   --output_dir=outputs/takeout_x_task8_act_5050_aug \
   --steps=60000 \
   --policy.push_to_hub=false

# 비교 대조군 (이미 있음): outputs/takeout_and_put_beaker_kiro
#   = kiro 단독 학습, 동일 설정(act / 60000 steps / chunk 100).
#   혼합이 도움이 되는지는 이 둘을 같은 eval로 비교해야 판정된다.

# ---------------------------------------------------------------------------
# SmolVLA (동일 데이터 / 동일 비율, 모델만 교체한 대조 실험)
# ---------------------------------------------------------------------------
# ACT의 환경 일반화 약점은 시각 인코더를 4만 프레임으로 처음부터 학습하는 데서 온다.
# SmolVLA는 웹 사전학습 VLM을 동결한 채 액션 익스퍼트(100M)만 학습하므로
# 시점/배경 불변 특징을 이미 갖고 시작한다. task 문장도 입력으로 받는다.
#
# V100 실측 (batch 8 x 8 = 64):
#   학습 파라미터 100M / 전체 450M · 피크 메모리 13.2GB / 32GB · 1.013 s/step
#   -> 60,000 스텝 약 17시간 (ACT 9.5시간)
#
# 주의 1: --mixed_precision=fp16 을 쓰면 죽는다. smolvla_base 가중치가 이미 bfloat16이라
#   fp16 GradScaler가 bf16 그래디언트를 언스케일하지 못한다:
#   RuntimeError: "_amp_foreach_non_finite_check_and_unscale_cuda" not implemented for 'BFloat16'
#   -> --mixed_precision=no 를 쓴다 (이미 bf16이라 따로 켤 필요가 없다).
# 주의 2: smolvla_base 는 카메라 키를 camera1/2/3 으로 기대하므로 --rename_map 이 필수다.
# 주의 3: transformers / num2words 가 필요하다. venv 에 설치돼 있지만 pyproject 에는 없어서
#   uv sync 를 돌리면 사라진다:  uv pip install "transformers>=4.53,<5" num2words
# 한 줄로 둔다. 작은따옴표 안에서는 백슬래시가 줄 이음으로 동작하지 않아 개행이 그대로 들어간다.
RENAME_MAP='{"observation.images.cam_high":"observation.images.camera1","observation.images.cam_left_wrist":"observation.images.camera2","observation.images.cam_right_wrist":"observation.images.camera3"}'

HF_HUB_OFFLINE=1 uv run accelerate launch --num_processes=8 --mixed_precision=no \
   scripts/train_weighted.py \
   --mix.head_episodes=1545 \
   --mix.head_frac=0.5 \
   --policy.path=lerobot/smolvla_base \
   --dataset.repo_id=kiroaiseoul/takeout_h264_x_task8 \
   --rename_map="$RENAME_MAP" \
   --policy.device=cpu \
   --output_dir=outputs/takeout_x_task8_smolvla_5050 \
   --batch_size=8 \
   --steps=60000 \
   --policy.push_to_hub=false

# NOTE: 위 --steps=60000 은 SmolVLA 의 LR 스케줄(scheduler_decay_steps=30000)과 안 맞는다.
#   schedulers.py:121 이 step 을 decay_steps 로 클램프하므로 30,001~60,000 스텝은 전부
#   LR 2.5e-6 에서 돈다(약 8.5시간이 사실상 공회전). 둘 중 하나를 고를 것:
#     --steps=30000                                    (스케줄대로, 약 8.5시간)
#     --steps=60000 --policy.scheduler_decay_steps=60000  (60k 에 걸쳐 코사인 감쇠, 약 17시간)

# 위 ACT 5050 런과 데이터셋·비율이 같으므로 모델만 바꾼 통제 비교가 된다.
# kiro 비중을 더 올리려면 --mix.head_frac 를 낮춘다 (0.75 -> kiro 25%, 0.5 -> kiro 50%).
# SmolVLA 는 이미지 증강을 굳이 안 켜도 된다. 백본이 동결이라 증강 효과가 익스퍼트에만 걸리고,
# 애초에 두 데이터셋 차이는 색상이 아니라 카메라 시점이라 ColorJitter 계열로는 안 닿는다.

# 비율을 바꿔 재실험할 때는 --mix.head_frac 만 바꾸면 된다. 재병합 불필요.
#   --mix.head_frac=0.75  -> head(task8) 75% / tail(kiro) 25%

# 이전 실행 (tube_disposal x2 + pickup_beaker, 가중 샘플러 없이)
AUG_TFS="{'brightness':{'weight':1.0,'type':'ColorJitter','kwargs':{'brightness':[0.8,1.2]}},\
'contrast':{'weight':1.0,'type':'ColorJitter','kwargs':{'contrast':[0.8,1.2]}},\
'saturation':{'weight':1.0,'type':'ColorJitter','kwargs':{'saturation':[0.5,1.5]}},\
'hue':{'weight':1.0,'type':'ColorJitter','kwargs':{'hue':[-0.05,0.05]}},\
'sharpness':{'weight':1.0,'type':'SharpnessJitter','kwargs':{'sharpness':[0.5,1.5]}}}"
   # --dataset.image_transforms.enable=true \
   # --dataset.image_transforms.max_num_transforms=3 \
   # --dataset.image_transforms.tfs="$AUG_TFS" \

CUDA_VISIBLE_DEVICES=0,1,2,3 uv run accelerate launch --num_processes=4 -m lerobot.scripts.lerobot_train \
   --policy.type=act \
   --policy.repo_id=kiroaiseoul/task02_pickup_tubes_14D \
   --dataset.repo_id=kiroaiseoul/task02_pickup_tubes_14D \
   --output_dir=/raid/kiro-ai/outputs/task02_pickup_tubes_14D \
   --steps=50000 \
   --policy.device=cuda \
   --batch_size=16 \
   --policy.push_to_hub=false

CUDA_VISIBLE_DEVICES=4,5,6,7 uv run accelerate launch --num_processes=4 -m lerobot.scripts.lerobot_train \
   --policy.type=act \
   --policy.repo_id=kiroaiseoul/task03_turn_to_face_beaker_14D \
   --dataset.repo_id=kiroaiseoul/task03_turn_to_face_beaker_14D \
   --output_dir=/raid/kiro-ai/outputs/task03_turn_to_face_beaker_14D \
   --steps=50000 \
   --policy.device=cuda \
   --batch_size=16 \
   --policy.push_to_hub=false

# ---------------------------------------------------------------------------
# pickup_tubes: SmolVLA (증강 없음)
# ---------------------------------------------------------------------------
# 데이터셋이 하나뿐이라 혼합 비율을 맞출 게 없다 -> train_weighted.py 가 아니라
# lerobot_train 을 그대로 쓴다.
# 증강은 껐다. SmolVLA 는 시각 인코더가 동결이라 ColorJitter 효과가 익스퍼트에만 걸린다.
# pickup_tubes: 100 ep / 41,784 frames / 카메라 3대(cam_high, cam_left/right_wrist) / 16D
#   -> takeout_and_put_beaker 와 구성이 같아 위의 RENAME_MAP 을 그대로 쓴다.
# 실측(8xV100, batch 8x8=64): 1.013 s/step, 60,000 스텝 약 17시간
# --policy.path 로 체크포인트에서 시작하므로 --policy.type / --policy.repo_id 는 넣지 않는다.
#
# --policy.device=cpu 에 대하여 (GPU 0 VRAM 쏠림 회피)
#   lerobot 0.4.1 의 smolvla 는 VLM 을 로드할 때 config.device 를 그대로 device_map 으로 넘긴다
#   (modeling_smolvla.py:488 -> smolvlm_with_expert.py:80). 그래서 8개 rank 가 전부
#   device_map='cuda' 로 GPU 0 에 먼저 올렸다가 자기 카드로 옮기고, GPU 0 에는 rank 당
#   ~1.2GB 가 남는다. 실측: GPU 0 = 13.6GB, GPU 1~7 = 각 5.1GB (8.5GB 낭비).
#   VLAb 은 같은 자리에 accelerate/분산 감지 가드를 넣어 device_map=None 으로 처리한다
#   (VLAb src/lerobot/policies/smolvla2/smolvlm_with_expert2.py:80-92). 0.4.1 에는 그 가드가 없다.
#   cfg.device 는 device_map 과 factory.py:418 의 policy.to(cfg.device) 두 곳에만 쓰이므로
#   cpu 로 주면 VLM 이 CPU 에 로드되고, 이후 accelerator.prepare 가 각 rank 의 GPU 로 옮긴다
#   (모델 생성 -> 옵티마이저 -> prepare 는 accelerate 의 표준 순서라 안전하다).
#   8-GPU 실측으로 확인됨: GPU0 13,581MiB -> 5,087MiB (다른 카드와 동일), updt_s 는 1.01s 로 불변.
#   문제가 있으면 --policy.device=cpu 한 줄만 지우면 원래 동작으로 돌아간다.

# ---------------------------------------------------------------------------
# takeout_and_put_beaker: SmolVLA (eval 환경 단독, ACT 대조군)
# ---------------------------------------------------------------------------
# outputs/takeout_and_put_beaker_kiro (ACT, 60000 steps) 와 같은 데이터라
# "같은 데이터에서 ACT vs SmolVLA" 비교가 된다.
#
# --policy.path 는 반드시 "정책 체크포인트"여야 한다. 데이터셋 repo 를 넣으면
# 모델 저장소로 존재하지 않아 404 가 난다:
#   RepositoryNotFoundError: ... /kiroaiseoul/takeout_and_put_beaker/resolve/main/config.json
# 데이터셋은 --dataset.repo_id 로만 준다.
RENAME_MAP='{"observation.images.cam_high":"observation.images.camera1","observation.images.cam_left_wrist":"observation.images.camera2","observation.images.cam_right_wrist":"observation.images.camera3"}'
uv run accelerate launch --num_processes=8 --mixed_precision=no \
   -m lerobot.scripts.lerobot_train \
   --policy.path=lerobot/smolvla_base \
   --dataset.repo_id=kiroaiseoul/tube_disposal \
   --rename_map="$RENAME_MAP" \
   --policy.device=cpu \
   --output_dir=outputs/tube_disposal_smolvla \
   --batch_size=8 \
   --steps=60000 \
   --policy.push_to_hub=false

# ---------------------------------------------------------------------------
# SmolVLA 체크포인트 사후 패치 (실로봇 eval 전 필수)
# ---------------------------------------------------------------------------
# lerobot 0.4.1 은 --policy.path 파인튜닝 시 체크포인트 config.json 의
# input/output feature shape 을 smolvla_base 값([6])에서 갱신하지 않는다.
# 학습 자체는 유효하다: 손실은 max_action_dim=32 패딩 전체에 걸리고 정규화 통계도
# 16D 로 저장된다. 문제는 추론뿐이다 — modeling_smolvla.py:266-267 이
# config.action_feature.shape 로 언패딩해서 actions[:, :, :6] 으로 잘라버린다.
# -> 학습 완료 후 config.json 의 state/action shape 을 [6] -> [16] 으로 바꿔야 한다.
# 검증됨(pickup_tubes_smolvla_kiro): 패치 후 select_action 출력 (1,16),
#   학습 프레임 GT 대비 L1 0.0045 (16차원 전부 학습돼 있음).
# pickup_tubes_smolvla_kiro 는 패치 완료. 새 SmolVLA 런이 끝나면 아래를 실행:
# uv run python -c "
# import json, glob, sys
# for p in glob.glob('outputs/<RUN>/checkpoints/0*/pretrained_model/config.json'):
#     c = json.load(open(p))
#     c['input_features']['observation.state']['shape'] = [16]
#     c['output_features']['action']['shape'] = [16]
#     json.dump(c, open(p,'w'), indent=4); print('patched', p)
# "

# ---------------------------------------------------------------------------
# 실로봇 eval (lerobot-record, 로봇 머신에서 실행)
# ---------------------------------------------------------------------------
# ACT 와 동일한 커맨드 형태로 돌아가지만 SmolVLA 는 세 가지가 다르다:
#  1) --policy.path 는 위 패치를 마친 로컬 체크포인트 디렉토리:
#       outputs/pickup_tubes_smolvla_kiro/checkpoints/last/pretrained_model
#     (Hub 에 올렸다면 repo 루트에 config.json 이 있는 형태여야 함)
#  2) --dataset.single_task 가 실제 입력으로 쓰인다 (토크나이즈됨).
#     학습 때 문자열과 정확히 일치해야 한다. ACT 는 라벨일 뿐이지만 SmolVLA 는 조건 입력이다.
#       pickup_tubes            : "Pick up the two tubes from the rack with both hands"
#       takeout_and_put_beaker  : "Take out the stored beaker and put the held beaker into the fridge"
#  3) --dataset.rename_map 필수. 로봇 카메라 키(cam_high/...)를 체크포인트가 기대하는
#     camera1/2/3 으로 바꿔준다. 학습 때 --rename_map 과 같은 내용이며,
#     record 에서는 dataset. 프리픽스가 붙는 점만 다르다 (lerobot_record.py:168,435-439).
#     ※ 로봇 머신의 lerobot 포크(0.4.0)에 --dataset.rename_map 이 있는지 --help 로 먼저 확인.
#  4) 상태 16D 에 x.vel/theta.vel 이 포함돼 있으므로 base 를 상태에 넣는 옵션과
#     --robot.enable_base_motor_torque=true 를 켜야 한다 (액션의 base 속도 실행용).
#
uv run lerobot-record \
  --robot.type=mobileai_robot \
  --robot.left_arm_ip_address=192.168.1.5 \
  --robot.right_arm_ip_address=192.168.1.4 \
  --robot.id=follower \
  --robot.cameras="{cam_high: {...}, cam_left_wrist: {...}, cam_right_wrist: {...}}" \
  --robot.enable_base_motor_torque=true \
  --teleop.type=mobileai_leader_teleop \
  --teleop.left_arm_ip_address=192.168.1.3 \
  --teleop.right_arm_ip_address=192.168.1.2 \
  --teleop.id=leader \
  --dataset.repo_id=${HF_USER}/eval-pickup-tubes-smolvla \
  --dataset.num_episodes=2 \
  --dataset.reset_time_s=90 \
  --dataset.single_task="Pick up the two tubes from the rack with both hands" \
  --dataset.rename_map='{"observation.images.cam_high":"observation.images.camera1","observation.images.cam_left_wrist":"observation.images.camera2","observation.images.cam_right_wrist":"observation.images.camera3"}' \
  --policy.path=outputs/pickup_tubes_smolvla_kiro/checkpoints/last/pretrained_model

# !! 아래 블록은 폐기됨 (2026-09-17). 두 가지 결함이 있다:
#    1) --policy.path=lerobot/smolvla_base 로 주면 베이스 모델의 feature 가 남아
#       16D 데이터를 6D action 으로 학습한다 (factory.py:403 은 비어 있을 때만 채운다).
#    2) --dataset.video_backend 지정이 없어 torchcodec 이 쓰이는데, 새 영상 파일마다
#       약 2.9MB 를 누수해 워커가 16GB 까지 자라고 OOM 으로 죽는다.
#    현재 파이프라인은 파일 맨 아래 "파운데이션 학습 (현행)" 절 참고.
# tmux 실행 코드

tmux new -s foundation

# 세션 안에서 아래를 붙여넣으시면 됩니다.

cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim

export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7

RM='{"observation.images.cam_high":"observation.images.camera1","observation.images.cam_left_wrist":"observation.images.camera2","observation.images.cam_right_wrist":"observation.images.camera3"}'

uv run accelerate launch --multi_gpu --num_processes=7 \
  scripts/train_multi.py \
  --multi.manifest=configs/datasets/foundation.json \
  --policy.path=lerobot/smolvla_base \
  --rename_map="$RM" \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=/raid/kiro-ai/outputs/foundation_smolvla_v2 \
  --batch_size=32 --steps=92000 --save_freq=46000 \
  --num_workers=4 --wandb.enable=false \
  2>&1 | tee /raid/kiro-ai/train_foundation_v2.log

# 평가 (체크포인트 나온 뒤)

# 전체 52개 데이터셋
uv run python scripts/eval_offline.py \
  --checkpoint /raid/kiro-ai/outputs/foundation_smolvla_v2/checkpoints/last/pretrained_model \
  --episodes-per-dataset 5 --stride 20 --max-frames 200 \
  --out /raid/kiro-ai/eval_foundation.json

# 특정 스테이지만 (기존 모델과 직접 비교할 때)
uv run python scripts/eval_offline.py \
  --checkpoint <경로> --datasets kiroaiseoul/task05_tube_disposal

# ===========================================================================
# 파운데이션 학습 (현행) -- 2026-09-17
# ===========================================================================
# 위쪽 블록들은 이력용으로 남겨둔 것이고, 실제로 쓰는 건 이 절이다.
# 모든 실행은 scripts/train_foundation.sh 를 거친다. 거기에 아래가 다 들어 있고
# 각 설정에 왜 그런지 주석이 달려 있다 (전부 실패에서 나온 것이라 바꾸기 전에 확인할 것):
#   - --policy.type=smolvla + --policy.pretrained_path  (--policy.path 로 주면 6D 로 학습됨)
#   - --dataset.video_backend=pyav                      (torchcodec 은 파일당 2.9MB 누수 -> OOM)
#   - CUDA_VISIBLE_DEVICES + train_multi.py 의 _pin_local_device  (안 하면 한 카드에 컨텍스트 쌓임)
#   - --multi.recycle-batches                           (워커 수명 상한)
#   - --save_freq 촘촘하게                              (/raid 4.7TB, 드물게 저장하면 크래시에 며칠 날림)

# ---------------------------------------------------------------------------
# 1) 데이터셋 동기화
# ---------------------------------------------------------------------------
# 받은 직후 0행 parquet 격리 + LeRobotDataset 실제 로딩까지 검증한다.
# 파일 수/용량 대조로는 안 잡히는 결함이 있어서다 (GIST 배포본에 0행 parquet 24개가 있었다).
# _14D 변형은 받지 않는다: observation.state 가 14D(베이스 2축 없음)라 16D 코퍼스와 못 섞는다.
HF_LEROBOT_HOME=/raid/kiro-ai/lerobot uv run python scripts/fetch_datasets.py --groups kiro
# 서드파티까지 받으려면: --groups kiro hub

# ---------------------------------------------------------------------------
# 2) 매니페스트 생성
# ---------------------------------------------------------------------------
# --instructions: 같은 스테이지가 GIST/kiro 에서 다른 문장으로 기록돼 있어(10개 중 8개 불일치)
#   언어 조건화가 쪼개진다. canonical 로 통일한다. 원본 데이터는 안 건드리고 로딩 시 덮어쓴다.
# --outliers: 베이스 속도가 1e20~1e32 로 튀는 에피소드 13개 제외.
# --skip: trossen_PnPblock02 는 팔 관절이 307 rad 까지 간다 (10 에피소드 전부).
# --cap: trossen_folds_v30_256 은 티셔츠 접기 단일 태스크 2.39M frames 라 그냥 두면 21.4% 를
#   먹는다. 256x256 업스케일이기도 해서 5% 로 제한한다.

# (a) 전체 -- GIST + kiro + 서드파티 53개 / 10,518,862 frames
uv run python scripts/make_manifest.py --out configs/datasets/foundation.json \
  --instructions configs/datasets/task_instructions.json --instruction-mode canonical \
  --outliers /raid/kiro-ai/outliers.json \
  --skip mrrl-emcnei/trossen_PnPblock02 \
  --cap JulienRineau/trossen_folds_v30_256=0.05

# (b) 실험실만 -- GIST + kiro 28개 / 7,168,401 frames
# 프레임 수로는 gist 가 91% 라 그대로 두면 kiro(평가 환경과 같은 실험실)가 묻힌다.
uv run python scripts/make_manifest.py --out configs/datasets/foundation_lab.json \
  --instructions configs/datasets/task_instructions.json --instruction-mode canonical \
  --outliers /raid/kiro-ai/outliers.json \
  --gist-share 0.7 --kiro-share 0.3 --hub-share 0.0

# (c) kiro 만 -- 11개 / 644,735 frames (2026-09-21)
# 마지막 단계. GIST 를 빼고 배포 로봇이 실제로 쓰는 실험실 데이터에만 맞춘다.
uv run python scripts/make_manifest.py --out configs/datasets/foundation_kiro.json \
  --instructions configs/datasets/task_instructions.json --instruction-mode canonical \
  --outliers /raid/kiro-ai/outliers.json \
  --gist-share 0.0 --kiro-share 1.0 --hub-share 0.0
#
# 동기화 확인 -- 로컬(/raid/kiro-ai/lerobot/kiroaiseoul/)과 허브가 같은지:
#   HF_HUB_OFFLINE=0 uv run python -c "
#   import json; from huggingface_hub import hf_hub_download
#   for n in ['task01_move_to_tube_rack', ...]:
#       h=json.load(open(hf_hub_download(f'kiroaiseoul/{n}','meta/info.json',repo_type='dataset')))
#       l=json.load(open(f'/raid/kiro-ai/lerobot/kiroaiseoul/{n}/meta/info.json'))
#       print(n, l['total_episodes'], h['total_episodes'])"
#
# ⚠️ 2026-09-21 기준 16D repo 11개는 로컬=허브 로 이미 동기 상태다 (1,741 ep / 644,735 frames).
#    최근 쌓인 33개(task06 +32, task11 +1)는 kiroaiseoul/<task>_14D repo 에만 있는데,
#    그쪽은 state 가 14D(베이스 2축 없음)라 섞으면 관측 분포가 갈라진다 -- action 은 16D 로
#    같지만 state 가 다르다. 16D 로 재업로드되기 전까지는 쓰지 않는다.

# ---------------------------------------------------------------------------
# 3) 학습
# ---------------------------------------------------------------------------
tmux new -s foundation

scripts/train_foundation.sh              # 새로 (전체 코퍼스, GPU 1~7)
scripts/train_foundation.sh resume       # 마지막 체크포인트에서 이어서
scripts/train_foundation.sh phase2       # 1단계 가중치 + 색상 증강 + LR 재설정
scripts/train_foundation.sh phase2-resume  # 2단계 이어서
scripts/train_foundation.sh lab          # GIST+kiro 만, GPU 8장, 112k step (4 epoch)
scripts/train_foundation.sh kiro         # kiro 11개만, lab 마지막 체크포인트에서 100k step
#
# kiro 모드 메모 (2026-09-21):
#   lab 런은 112k 목표였으나 87k 에서 외부 종료됐다. 마지막 체크포인트는 085000 이고
#   kiro 모드는 KIRO_FROM 을 안 주면 그걸 자동으로 집는다. 다른 데서 시작하려면:
#     KIRO_FROM=/raid/kiro-ai/outputs/foundation_smolvla_lab/checkpoints/060000/pretrained_model \
#       scripts/train_foundation.sh kiro
#   100k 는 kiro 644,735 frames 기준 약 39.7 에폭이다 (lab 에서 본 6.5 에폭에 더해 누적 46).
#   홀드아웃을 두지 않았으므로 오프라인 평가가 train set 기준이고 암기와 학습을 구분하지
#   못한다. MAE 하락이 성공률을 보장하지 않으니 체크포인트를 실기로 확인하면서 갈 것.

# 시작 후 확인할 것:
#   lr:  이 9e-06 근처인가            (2.5e-06 이면 LR 설정이 안 먹은 것)
#   첫 체크포인트 config.json 의 action shape 가 [16] 인가
#   nvidia-smi 에서 GPU 마다 프로세스가 1개씩인가  (한 카드에 몰리면 device 주입 실패)
#   ps -eo rss,comm | grep pt_data_worker | sort -rn | head -1   -> 3GB 대면 정상

# ---------------------------------------------------------------------------
# 3b) 태스크별 ACT 전문가  (2026-09-24)
# ---------------------------------------------------------------------------
# 파운데이션(SmolVLA)과 별개로, task01/02/03 을 각각 전담하는 ACT 3개를 굽는다.
# ACT 는 52M 라 SmolVLA(450M)의 1/9 이고 스텝당 0.25s 로 11배 빠르다.
# GPU 2장씩 써서 셋이 동시에 돈다 (GPU 6,7 은 비워 둔다).
#
scripts/train_act_tasks.sh              # 세 개 동시
scripts/train_act_tasks.sh status       # 진행 확인
scripts/train_act_tasks.sh stop         # 중단
scripts/train_act_tasks.sh task01       # 하나만
#
# chunk_size 를 태스크마다 다르게 준다 -- 자기상관 실측이 근거다:
#              lag10   lag30   lag50   lag100     베이스 활성
#   task01 θ̇   +0.84   +0.11   -0.38   -0.20       81.7%   -> chunk 30
#   task03 θ̇   +0.79   -0.03   -0.49   -0.22       74.6%   -> chunk 30
#   task02 팔  +0.93   +0.58   +0.11   -0.54       11.2%   -> chunk 100 (기본)
# 주행 태스크의 theta.vel 은 lag30 에서 이미 0 근처라, 기본 청크 100(3.3초)이면
# 뒷부분이 「지금과 반대 방향」을 예측해야 해서 학습이 어렵다.
# task02 는 사실상 팔 태스크고 에피소드도 14.2초로 길어 100 을 유지한다.
#
# ⚠️ 데이터가 100~133 에피소드로 작아 과적합이 빠를 수 있다. 5000 스텝마다 체크포인트를
#    남기므로 실기 평가로 최적 지점을 고를 것 -- 마지막이 최선이 아닐 수 있다.
# ⚠️ task01 은 회전량 변동계수가 0.03 이다 (100개가 전부 같은 57도 회전). 정책이 그 값을
#    외울 것이고 시작 위치가 다르면 어긋난다. 데이터 한계라 이 학습으로는 해결 안 된다.
#    배경: docs/mobile_base_investigation.md

# ---------------------------------------------------------------------------
# 4) 평가 (오프라인 궤적 재현)
# ---------------------------------------------------------------------------
# 시뮬레이터는 환경 갭이 커서, 녹화된 에피소드를 다시 먹여 예측 궤적을 원본과 비교한다.
# "본 것을 재현하는가" 를 재는 하한선 검사이지 태스크 성공률이 아니다. 다만 체크포인트끼리
# 같은 조건에서 비교할 수 있다.
#
# 기준선 (기존 단일 태스크 모델 tube_disposal_smolvla_kiro2, 자기 학습 데이터에서):
#   팔 관절 MAE 채널 std 대비 2~5% / 그리퍼 개폐 일치율 99.6% / 50스텝 오차 증가 2.7배
uv run python scripts/eval_offline.py \
  --checkpoint /raid/kiro-ai/outputs/foundation_smolvla_lab/checkpoints/last/pretrained_model \
  --manifest configs/datasets/foundation_lab.json \
  --episodes-per-dataset 5 --stride 20 --max-frames 200 \
  --out /raid/kiro-ai/eval_lab.json

# 특정 스테이지만 (기존 모델과 직접 비교)
uv run python scripts/eval_offline.py --checkpoint <경로> \
  --datasets kiroaiseoul/task05_tube_disposal

# ---------------------------------------------------------------------------
# 참고 문서
# ---------------------------------------------------------------------------
#   docs/foundation_dataset_manifest.md    학습에 쓰는 데이터셋 구성과 적용한 보정
#   docs/corpus_distribution_audit.md      분포/정규화 점검 (그리퍼 단위 불일치 등)
#   docs/trossen_16d_public_datasets.md    허브 서드파티 16D 데이터셋 전수 조사
#   configs/datasets/task_instructions.json  11 스테이지 지시문 (배포 시 쓸 문장)
