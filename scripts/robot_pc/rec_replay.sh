#!/usr/bin/env bash
# 리더암 녹화 → 바로 재생 함수 — robot_funcs.sh 다음에 한 번: source ~/Desktop/rec_replay.sh
# 11월 23일 홍보영상 촬영 때 추가. 지우면 원상복구(robot_funcs.sh는 그대로)
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "실행이 아니라 source로 불러야 함수가 남는다 — source ~/Desktop/rec_replay.sh"
  exit 1
fi
type _rid >/dev/null 2>&1 || { echo "robot_funcs.sh를 먼저 — source ~/Desktop/robot_funcs.sh"; return 1; }
DREC_LAST=~/eval_logs/demo/drec_last.txt
# 회차 데이터셋 이름 — kiroaiseoul/demo_rec_<날짜><접미사>_r<번호>, 번호 생략 = 오늘 안 쓴 다음 번호
_drec_repo() {
  local d n=${1:-} base
  d=$(date +%m%d)
  base=kiroaiseoul/demo_rec_${d}${SFX}_r
  if test -z "$n"; then
    n=1
    while test -e ~/.cache/huggingface/lerobot/${base}$(printf %02d $n); do n=$((n+1)); done
  fi
  echo ${base}$(printf %02d $((10#$n)))
}
# drec [번호] — 리더암 텔레옵을 에피소드 하나로 녹화(정책 없음, 베이스 토크 끔 = 베이스는 사람이 민다)
#   → = 저장하고 끝 · ← = 버리고 다시 · ESC = 저장하고 끝, 상한 600초, 끝나면 DGX로
drec() {
  local repo LOG
  _rid || return 2
  repo=$(_drec_repo "$1")
  test -e ~/.cache/huggingface/lerobot/$repo && { echo "$repo 은 이미 씀 — 안 쓴 번호로"; return 2; }
  echo "===== drec ${repo#kiroaiseoul/} ====="
  LOG=~/eval_logs/demo/$(date +%Y%m%d_%H%M)_drec_${repo##*_r}
  env PYTHONUNBUFFERED=1 LEROBOT_BASE_VEL_LOG=$LOG.csv HF_HUB_OFFLINE=1 \
    uv run lerobot-record \
    --robot.type=mobileai_robot \
    --robot.left_arm_ip_address=$L_ARM \
    --robot.right_arm_ip_address=$R_ARM \
    --robot.id=follower \
    --robot.cameras="$CAMS" \
    --robot.enable_base_motor_torque=false \
    --teleop.type=mobileai_leader_teleop \
    --teleop.left_arm_ip_address=$L_LEAD \
    --teleop.right_arm_ip_address=$R_LEAD \
    --teleop.id=leader \
    --display_data=true \
    --dataset.repo_id=$repo \
    --dataset.single_task="Demo recorded by leader arm teleop" \
    --dataset.episode_time_s=600 \
    --dataset.reset_time_s=0 \
    --dataset.num_episodes=1 \
    --dataset.push_to_hub=false \
    > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  test -e ~/.cache/huggingface/lerobot/$repo/meta/tasks.parquet && echo $repo > $DREC_LAST
  dput $repo
}
# drep [번호] [base] — 녹화한 에피소드를 재생, 번호 생략 = 마지막 drec
#   기본은 팔만(베이스 토크 끔 — 베이스는 제자리) · base를 붙이면 베이스 속도도 재생(덜 돌 수 있음)
#   중간에 멈추기 = 비상정지 또는 Ctrl+C
drep() {
  local repo torque=false LOG
  _rid || return 2
  if test -n "$1" && test "$1" != base; then repo=$(_drec_repo "$1"); shift; else repo=$(cat $DREC_LAST 2>/dev/null); fi
  test "$1" = base && torque=true
  test -n "$repo" && test -e ~/.cache/huggingface/lerobot/$repo/meta/tasks.parquet || { echo "drep: 로컬에 저장된 녹화 없음(중단된 회차일 수 있음) — ${repo:-drec 기록 없음}"; return 2; }
  echo "===== drep ${repo#kiroaiseoul/} — 베이스 토크 $torque ====="
  LOG=~/eval_logs/demo/$(date +%Y%m%d_%H%M%S)_drep_${repo##*_r}
  env PYTHONUNBUFFERED=1 LEROBOT_BASE_VEL_LOG=$LOG.csv HF_HUB_OFFLINE=1 \
    uv run lerobot-replay \
    --robot.type=mobileai_robot \
    --robot.left_arm_ip_address=$L_ARM \
    --robot.right_arm_ip_address=$R_ARM \
    --robot.id=follower \
    --robot.enable_base_motor_torque=$torque \
    --dataset.repo_id=$repo \
    --dataset.root=$HOME/.cache/huggingface/lerobot/$repo \
    --dataset.episode=0 \
    --play_sounds=false \
    > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
}
echo "녹화·재생 함수 준비 — drec · drep"
