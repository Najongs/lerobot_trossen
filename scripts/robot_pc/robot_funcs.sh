#!/usr/bin/env bash
# 로봇PC 연속 실행·개입 취득 함수 — 새 터미널마다 한 번: source ~/Desktop/robot_funcs.sh
# 절차·쓰는 법은 바탕화면 연속실행_개입취득_명령어.md
# 이 파일은 리포 scripts/robot_pc/에 두고 바탕화면엔 바로가기(심볼릭 링크) — rrun_from.sh·rec_replay.sh도 같음
# 기기별 값은 ~/.robot_id로 고른다(아래 case). 실행 설정 원본 outputs/chain_all11_recovery.yaml은 기기마다 리포 밖(.gitignore)
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "실행이 아니라 source로 불러야 함수가 남는다 — source ~/Desktop/robot_funcs.sh"
  exit 1
fi
RID=$(cat ~/.robot_id 2>/dev/null)
# LRDIR = 이 기기의 lerobot 리포 — 2호기의 ~/lerobot_trossen은 GIST 폴더라 쓰지 않는다(⚠ 2호기 값은 볼트 절차서 기준, 2호기에서 확인)
case "$RID" in
  robot1) LRDIR=/home/trossen-ai/lerobot_trossen; REC=kiroaiseoul/recovery_manipulation_14D; SFX=; CAMS3="230422273501 230422271234 230322274369" ;;
  robot2) LRDIR=/home/trossen-ai/lerobot_kiro; REC=kiroaiseoul/recovery_manipulation_14D_robot2; SFX=_robot2; CAMS3="230422271108 230322270834 230422271279" ;;
  *) LRDIR=/home/trossen-ai/lerobot_trossen; REC=; SFX=; CAMS3=; echo "로봇 표식 없음(~/.robot_id) — 몇 호기인지 확인 뒤 echo robot1 > ~/.robot_id 하고 이 블록 다시" ;;
esac
cd "$LRDIR"
mkdir -p ~/eval_logs/demo ~/eval_logs/recovery outputs/demo outputs/recovery ~/.ssh
L_ARM=192.168.1.5
R_ARM=192.168.1.4
L_LEAD=192.168.1.3
R_LEAD=192.168.1.2
# 카메라 — 머리 · 왼손 · 오른손 시리얼(위 CAMS3 순서)
read -r CAM_HIGH CAM_L CAM_R <<< "$CAMS3"
CAMS="{cam_high: {type: intelrealsense, serial_number_or_name: \"$CAM_HIGH\", width: 640, height: 480, fps: 30}, cam_left_wrist: {type: intelrealsense, serial_number_or_name: \"$CAM_L\", width: 640, height: 480, fps: 30}, cam_right_wrist: {type: intelrealsense, serial_number_or_name: \"$CAM_R\", width: 640, height: 480, fps: 30}}"
# 정책 — 1·2호기 공용(볼트 절차서 기준), 새 체크포인트가 나오면 이 한 줄만 바꾼다. 기기마다 달라지면 위 case로 옮긴다
POL=/home/trossen-ai/models/pi0full_bs32_all11_14D_ft1101_s10k
DGX=kiro-ai@172.16.201.166
IOR_DIR=/raid/kiro-ai/ior-datasets
SSHO="-o ConnectTimeout=5 -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=300"
_rid() { test -n "$REC" || { echo "로봇 표식 없음 — 실행 안 함, ~/.robot_id 확인"; return 2; }; echo "로봇 $RID"; }
pre() {
  _rid || return 2
  for ip in $L_ARM $R_ARM $L_LEAD $R_LEAD; do
    ping -c1 -W1 $ip >/dev/null 2>&1 && echo "OK $ip" || echo "NG $ip"; done
  uv run python -c "import pyrealsense2 as rs; [print('CAM', d.get_info(rs.camera_info.serial_number)) for d in rs.context().devices]"
  ssh $SSHO $DGX "df -h $IOR_DIR | tail -1" && echo "DGX OK" || echo "DGX NG — 와이파이가 robot인지 확인"
}
# tele — 리더암으로 팔 텔레옵(녹화 없음, 베이스 토크 끔), 끝내기 Ctrl+C
tele() {
  _rid || return 2
  uv run lerobot-teleoperate \
    --robot.type=mobileai_robot \
    --robot.left_arm_ip_address=$L_ARM \
    --robot.right_arm_ip_address=$R_ARM \
    --robot.id=follower \
    --robot.cameras="$CAMS" \
    --teleop.type=mobileai_leader_teleop \
    --teleop.left_arm_ip_address=$L_LEAD \
    --teleop.right_arm_ip_address=$R_LEAD \
    --teleop.id=leader \
    --display_data=true
}
# pev <단계 01~11> [번호] — 단계 하나 pi0를 에피소드 10개(사이 리셋 90초), 06만 베이스 토크 끔, 녹화는 DGX로, 번호 생략 = 다음 안 쓴 번호
#   10월 26일 함수를 지금 정책(POL)·이음매 8틱으로 — 판별기·시작 자세·정렬 없음, 에피소드는 120초 또는 → 키로 끝
pev() {
  local s=$1 n d task torque=true repo
  _rid || return 2
  case "$s" in
    01) task="Move to the tube rack" ;;
    02) task="Pick up the two tubes from the rack with both hands" ;;
    03) task="Turn in place to face the beaker" ;;
    04) task="Pour the liquid from the tubes into the leftmost beaker" ;;
    05) task="Drop the two empty tubes into the tube disposal tray" ;;
    06) task="Grab and shake the filled beaker, then move to the front of the fridge"; torque=false ;;
    07) task="Open the fridge door while holding the beaker" ;;
    08) task="Take out the stored beaker and put the held beaker into the fridge" ;;
    09) task="Close the fridge door while holding the beaker" ;;
    10) task="Move to the beaker storage shelf" ;;
    11) task="Place the beaker on the shelf" ;;
    *) echo "단계는 01~11 두 자리"; return 2 ;;
  esac
  d=$(date +%m%d)
  n=$(printf "%02d" "${2:-$(_next outputs/demo/pev_none_ kiroaiseoul/eval_demo_${d}${SFX}_task${s}_r)}")
  repo=kiroaiseoul/eval_demo_${d}${SFX}_task${s}_r${n}
  echo "===== pev task${s} ${d}${SFX} r${n} — $task ====="
  test -e ~/.cache/huggingface/lerobot/$repo && { echo "task${s} r${n} 은 이미 씀 — 안 쓴 번호로"; return 2; }
  LOG=~/eval_logs/demo/$(date +%Y%m%d_%H%M)_pev_task${s}_r${n}
  env PYTHONUNBUFFERED=1 LEROBOT_BASE_VEL_LOG=$LOG.csv LEROBOT_INTERVENTION_SERIAL_ENCODING=1 \
    LEROBOT_CHUNK_PREFETCH_TICKS=12 LEROBOT_CHUNK_RTC=1 LEROBOT_CHUNK_SEAM_BLEND_TICKS=8 HF_HUB_OFFLINE=1 \
    uv run lerobot-record \
    --robot.type=mobileai_robot \
    --robot.left_arm_ip_address=$L_ARM \
    --robot.right_arm_ip_address=$R_ARM \
    --robot.id=follower \
    --robot.cameras="$CAMS" \
    --robot.enable_base_motor_torque=$torque \
    --teleop.type=mobileai_leader_teleop \
    --teleop.left_arm_ip_address=$L_LEAD \
    --teleop.right_arm_ip_address=$R_LEAD \
    --teleop.id=leader \
    --display_data=true \
    --dataset.repo_id=$repo \
    --dataset.single_task="$task" \
    --policy.path=$POL \
    --dataset.episode_time_s=120 \
    --dataset.reset_time_s=90 \
    --dataset.num_episodes=10 \
    --dataset.fps=21 \
    --dataset.push_to_hub=false \
    > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  dput $repo
}
dput() {
  local repo=$1 src=~/.cache/huggingface/lerobot/$1
  test -e "$src/meta/info.json" || { echo "dput: 로컬에 $repo 없음"; return 2; }
  ssh $SSHO $DGX "test ! -e $IOR_DIR/$repo || test -e $IOR_DIR/$repo/.from_robotpc"
  case $? in
    0) ;;
    255) echo "dput: DGX 접속 실패 — 녹화본은 로컬에 그대로, 와이파이를 robot으로 바꾼 뒤 dput $repo"; return 2 ;;
    *) echo "dput: DGX에 같은 이름의 다른 데이터셋 — 안 올림"; return 2 ;;
  esac
  ssh $SSHO $DGX "mkdir -p $IOR_DIR/$repo" \
    && rsync -a --partial --info=progress2 -e "ssh $SSHO" "$src/" "$DGX:$IOR_DIR/$repo/" \
    && ssh $SSHO $DGX "touch $IOR_DIR/$repo/.from_robotpc && grep -o '\"total_episodes\": [0-9]*' $IOR_DIR/$repo/meta/info.json" \
    && echo "DPUT OK $IOR_DIR/$repo"
}
# hpush <repo_id> — 허브에 공개로, 허브를 로컬과 똑같이 맞춤(로컬에서 지운 파일은 허브에서도 지움)
hpush() {
  local repo=$1
  test -n "$repo" || { echo "hpush: repo 없음 — ~/.robot_id 확인"; return 2; }
  test -e ~/.cache/huggingface/lerobot/$repo/meta/info.json || { echo "hpush: 로컬에 $repo 없음"; return 2; }
  HF_HUB_OFFLINE=0 uv run python -c '
import sys
from huggingface_hub import HfApi
from lerobot.datasets.lerobot_dataset import LeRobotDataset
repo = sys.argv[1]
ds = LeRobotDataset(repo)
api = HfApi()
api.create_repo(repo, repo_type="dataset", private=False, exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=ds.root, repo_type="dataset",
                  ignore_patterns=["images/"], delete_patterns=["data/**", "meta/**", "videos/**"])
ds.push_to_hub(private=False)
print(f"HPUSH OK https://huggingface.co/datasets/{repo} ({ds.meta.total_episodes} episodes)")
' "$repo"
}
# hpull <repo_id> — 로컬에 없을 때만 허브에서 받음
hpull() {
  local repo=$1
  test -n "$repo" || { echo "hpull: repo 없음 — ~/.robot_id 확인"; return 2; }
  test -e ~/.cache/huggingface/lerobot/$repo/meta/info.json && { echo "hpull: 로컬에 이미 있음 — $repo"; return 0; }
  HF_HUB_OFFLINE=0 uv run python -c '
import sys
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset(sys.argv[1])
print(f"HPULL OK {ds.root} ({ds.meta.total_episodes} episodes)")
' "$repo"
}
# _short <repo_id> — 허브에 아직 없는 에피소드 중 60프레임(2초) 미만이 있으면 번호를 찍고 1, 없으면 0
_short() {
  HF_HUB_OFFLINE=0 uv run python -c '
import sys, glob, json, os
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
repo, rec = sys.argv[1], sys.argv[1]
root = os.path.expanduser("~/.cache/huggingface/lerobot/" + repo)
try:
    hub = json.load(open(hf_hub_download(repo, "meta/info.json", repo_type="dataset")))["total_episodes"]
except Exception as e:
    print("짧은 개입 점검 건너뜀 — 허브 개수를 못 읽음(%s)" % type(e).__name__)
    sys.exit(0)
short = []
for f in sorted(glob.glob(root + "/meta/episodes/**/*.parquet", recursive=True)):
    t = pq.read_table(f, columns=["episode_index", "length"]).to_pydict()
    short += [(e, n) for e, n in zip(t["episode_index"], t["length"]) if e >= hub and n < 60]
if not short:
    print("짧은 개입 없음 — 허브에 없는 에피소드 기준")
    sys.exit(0)
print("⚠ 60프레임 미만 개입 — " + " ".join("%d(%d)" % x for x in short) + " · 허브에 안 올림")
print("  지우기: §5 첫 블록에 EP=" + ",".join(str(e) for e, _ in short))
print("  그대로 올리기: hpush " + rec)
sys.exit(1)
' "$1"
}
# _next <설정 앞부분> <데이터셋 앞부분> — 쓴 번호 중 가장 큰 것 + 1, 설정·데이터셋이 둘 다 없는 번호
_next() {
  local n=1 f
  for f in $1*.yaml; do
    [[ $f =~ _r([0-9]+)\.yaml$ ]] && (( 10#${BASH_REMATCH[1]} >= n )) && n=$(( 10#${BASH_REMATCH[1]} + 1 ))
  done
  while test -e "$1$(printf %02d $n).yaml" || test -e ~/.cache/huggingface/lerobot/$2$(printf %02d $n); do n=$((n+1)); done
  echo $n
}
# chain [번호] — 1~11단계 체인, 개입 없음, 체인 녹화는 DGX로, 번호 생략 = 다음 안 쓴 번호
chain() {
  local n d cfg repo
  _rid || return 2
  d=$(date +%m%d)
  n=$(printf "%02d" "${1:-$(_next outputs/demo/chain_all11_demo_${d}${SFX}_r kiroaiseoul/eval_chain_all11_demo_${d}${SFX}_r)}")
  echo "===== chain ${d}${SFX} r${n} ====="
  cfg=outputs/demo/chain_all11_demo_${d}${SFX}_r${n}.yaml
  repo=kiroaiseoul/eval_chain_all11_demo_${d}${SFX}_r${n}
  test -e "$cfg" && { echo "chain ${d} r${n} 은 이미 씀 — 안 쓴 번호로"; return 2; }
  sed -e "s#^  repo_id: kiroaiseoul/eval_chain_all11_recovery_r00\$#  repo_id: $repo#" \
      -e "s#^  policy_path: kiroaiseoul/pi0full_bs32_s30k_all11_14D\$#  policy_path: $POL#" \
      outputs/chain_all11_recovery.yaml > "$cfg"
  _mid "$cfg" || { echo "1단계 이동을 셋으로 못 나눔"; return 2; }
  _s5hold "$cfg" || { echo "5단계 판별기 유지 시간을 못 넣음"; return 2; }
  grep -q "$repo" "$cfg" || { echo "설정의 repo_id 줄을 못 바꿈"; return 2; }
  test "$(grep -c "^  policy_path: $POL\$" "$cfg")" = 8 || { echo "설정의 정책 8곳을 POL로 못 바꿈"; return 2; }
  LOG=~/eval_logs/demo/$(date +%Y%m%d_%H%M)_chain_r${n}
  env PYTHONUNBUFFERED=1 LEROBOT_INTERVENTION_SERIAL_ENCODING=1 \
    LEROBOT_CHUNK_PREFETCH_TICKS=12 LEROBOT_CHUNK_RTC=1 LEROBOT_CHUNK_SEAM_BLEND_TICKS=8 HF_HUB_OFFLINE=1 \
    uv run python -m stage_runner --config_path "$cfg" > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  dput $repo
}
# _s5hold <설정> — 5단계(튜브 버리기) 판별기에 유지 시간 S5HOLD초(기본 3.0)를 넣음 — 점수가 그만큼 연속으로 문턱 위여야 끝
#   판별기가 「끝」으로 본 뒤 약 2.4초 더 돌아, 그 사이 문제가 보이면 스페이스로 개입할 수 있게(판별기 기본 0.6초)
#   12월 7일 rrun3 r05 — 튜브가 그리퍼에 남았는데 7초에 끝나 개입 못 함. 사용자 「판정 받고 몇초 기다렸다가 끝내는건?」·「모든 명령」
#   점수가 중간에 문턱 아래로 내려가면 다시 셈, 끝내 못 채우면 시간 상한 24.65초로 끝. S5HOLD=0이면 안 넣음
#   5단계가 없는 설정(chainf 06~ 등)은 그대로. 되돌리기 = robot_funcs.sh.bak_20261207_before_s5hold
_s5hold() {
  test "${S5HOLD:-3.0}" = 0 && return 0
  grep -q '^    model_path: .*/20261101_scene/s5$' "$1" || return 0
  sed -i "s#^    model_path: .*/20261101_scene/s5\$#&\n    hold_s: ${S5HOLD:-3.0}#" "$1"
  grep -q "^    hold_s: ${S5HOLD:-3.0}\$" "$1"
}
# _mid <설정> — MID=1이면 1단계 이동(s1·s1_2 꼴, 녹화 행 0~410)을 셋으로 나눔(12월 7일 사용자 「진행해보자」)
#   s1 회전 구간(행 0~165) → s1_turn_align 녹화 165번 화면 기준 방향만 맞춤 → s1_fwd 직진 구간(행 166~410)
#   회전에서 생긴 방향 오차를 직진 전에 지움 — 12월 7일 rrun3 r01 2바퀴가 회전에서 약 10~13° 덜 돌고 1.6 m 직진해 탁자에 붙음
#   거리는 고치지 않음(dist_tol_cm 300 — 남은 직진 길이를 바꾸지 않게), 대략 헤딩 끔(165번 화면의 랙이 작아 덩어리 추정이 불안)
#   165번 기준으로 회전 중 화면 앞 10°까지 정밀 추정 맞는 점 53~215개(로봇 없이 확인), 20° 넘으면 추정 불가 → 그대로 다음 단계
#   MIDYAW=<도> — 방향 맞춤의 목표를 녹화 165번 화면에서 그만큼 옮김(+ = 위에서 볼 때 반시계, 더 돈 쪽). 없으면 1, 0이면 설정에 아무 줄도 안 넣음(12월 8일 사용자 「약간만 더 돈 상태로 직진 출발」 · 「1도 좋다. 이대로 기본값 만들어줘」)
#     직진 1.6 m 동안 시계 방향으로 흐름 — 12월 7~8일 15바퀴 랙 앞 첫 측정이 전부 음수(중앙 −5.6°, −9.8°~−1.0°). 예: MIDYAW=4 rrun3
#     실행기에 align.yaw_offset_deg가 있어야 함(org 이슈 #116) — 없는 판이면 로봇 연결 전에 설정 오류로 멈춤. 범위 −10~10
#   MIDTOL=<도> — 방향 맞춤의 허용 오차(목표에서 이만큼 안이면 안 돌고 직진). 없으면 1.0, 범위 1~5(12월 8일 사용자 「목표 2 허용오차 1」)
#     줄이면 보정 회전이 잦아짐 — 12월 7~8일 첫 측정 17번 기준 목표 1°·허용 ±1°(기본)면 9번, 목표 없음·허용 ±2°면 3번. 예: MIDYAW=2 MIDTOL=1.5 rrun3
#     12월 8일 실기 — 목표 4°·2°는 랙 앞 첫 측정이 +12.7°·+13.6° · +5.9°·+9.9°로 넘어감, 목표 1°·허용 ±1°는 −2.8°(한 바퀴). 옛 동작(목표 없음·허용 ±2°)은 MIDYAW=0 MIDTOL=2 rrun3
#     작은 명령은 덜 돎 — 정렬 회전 594건 중 1.5~2° 명령 11건은 화면상 회전이 명령의 0.45배(중앙), 1.5° 미만 명령은 실기 기록 없음
#   MID 없거나 0이면 아무것도 안 바꿈 — 단 여러 바퀴 함수(chain2·chain3·rrun2·rrun3)는 MID가 없으면 1로 침(기본 켬, 12월 7일). 되돌리기 = robot_funcs.sh.bak_20261207_before_mid
_mid() {
  test "${MID:-0}" = 1 || { test -z "${MIDYAW:-}" || echo "⚠ MIDYAW=${MIDYAW} 무시 — 1단계 이동 중간 방향 맞춤이 꺼져 있음(MID=1일 때만)"; test -z "${MIDTOL:-}" || echo "⚠ MIDTOL=${MIDTOL} 무시 — 1단계 이동 중간 방향 맞춤이 꺼져 있음(MID=1일 때만)"; return 0; }
  python3 -c '
import re, sys
p = sys.argv[1]
yaw = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].strip() else 1.0
assert -10.0 <= yaw <= 10.0, "MIDYAW는 -10~10도"
offset = "    yaw_offset_deg: " + repr(yaw) + "\n" if yaw else ""
tol = float(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].strip() else 1.0
assert 1.0 <= tol <= 5.0, "MIDTOL은 1~5도"
head, rest = open(p).read().split("\nstages:\n", 1)
stages, teleop = rest.split("\nteleop:", 1)
blocks = [b.rstrip("\n") + "\n" for b in re.split(r"(?m)^(?=- id: )", stages) if b.startswith("- id: ")]
out, n = [], 0
for b in blocks:
    m = re.match(r"- id: s1(_[0-9]+)?\n", b)
    if not m or "  executor: base_replay\n" not in b:
        out.append(b)
        continue
    suf = m.group(1) or ""
    name = re.search(r"(?m)^  name: (\S+)$", b).group(1)
    assert name.startswith("move_to_tube_rack"), name
    lap = name[len("move_to_tube_rack"):]
    assert re.search(r"(?m)^    from_row: 0$", b) and re.search(r"(?m)^    until_row: 410$", b), "s1 재생 행 범위가 0~410이 아님"
    turn = b.replace("    until_row: 410\n", "    until_row: 165\n", 1)
    turn = re.sub(r"(?m)^  name: \S+$", "  name: turn_toward_tube_rack" + lap, turn, count=1)
    check = ("- id: s1_turn_align" + suf + "\n  name: check_heading_toward_rack" + lap + "\n  executor: base_align\n"
             "  terminator:\n    type: timeout\n    timeout_s: 40\n  align:\n"
             "    reference_dataset: kiroaiseoul/replay_base_chain_1025c\n    episode: 0\n    frame: 165\n    camera: cam_high\n"
             "    landmark_roi: [297, 12, 30, 20]\n    landmark_distance_m: 2.27\n    yaw_tol_deg: " + repr(tol) + "\n    dist_tol_cm: 300.0\n"
             "    max_moves: 3\n    coarse_heading: false\n" + offset)
    fwd = re.sub(r"(?m)^  start_pose:\n(?:    .*\n)+", "", b, count=1)
    fwd = fwd.replace("- id: s1" + suf + "\n", "- id: s1_fwd" + suf + "\n", 1)
    fwd = re.sub(r"(?m)^  name: \S+$", "  name: drive_to_tube_rack" + lap, fwd, count=1)
    fwd = fwd.replace("    from_row: 0\n", "    from_row: 166\n", 1)
    assert "start_pose" not in fwd and "from_row: 166" in fwd
    out += [turn, check, fwd]
    n += 1
assert n >= 1, "나눌 1단계 이동이 없음"
open(p, "w").write(head + "\nstages:\n" + "".join(out).rstrip("\n") + "\nteleop:" + teleop)
print("1단계 이동 중간 방향 맞춤 켬 —", n, "바퀴 · s1 회전 → s1_turn_align → s1_fwd 직진"
      + (" · 목표 방향 %+.1f° (+ = 반시계로 더 돎)" % yaw if yaw else "")
      + " · 허용 ±%.1f°" % tol)
' "$1" "${MIDYAW:-}" "${MIDTOL:-}"
}
# _laps <설정> <바퀴 수> — outputs/chain_all11_recovery.yaml의 19개 블록 뒤에, 바퀴마다 출발 자리 정렬(s0_align_<k>)과
#   그 바퀴(id s1_<k> 꼴·이름 _lap<k>)를 붙여 <설정>에 씀 — 바퀴 수 2~5
#   바퀴가 늘면 이 회차 설정 파일만 바퀴당 20단계씩 길어진다(손으로 고치는 원본 설정은 그대로)
#   instruction은 그대로라 개입 라벨은 첫 바퀴와 같다 — chain2·rrun2·chain3·rrun3이 같이 씀
_laps() {
  python3 -c '
import re, sys
head, rest = open(sys.argv[1]).read().split("\nstages:\n", 1)
stages, teleop = rest.split("\nteleop:", 1)
blocks = [b.rstrip("\n") + "\n" for b in re.split(r"(?m)^(?=- id: )", stages) if b.startswith("- id: ")]
assert len(blocks) == 19
laps = int(sys.argv[4])
assert 2 <= laps <= 5, "바퀴 수는 2~5"
def lap(b, k):
    return re.sub(r"(?m)^  name: (\S+)$", r"  name: \1_lap%d" % k, re.sub(r"^- id: (\S+)", r"- id: \1_%d" % k, b, count=1), count=1)
# 두 번째 바퀴부터 바퀴마다 맨 앞 = 출발 자리 정렬 — 선반 앞 정렬 블록을 복사해 만든다. LAP2가 고른다(12월 7일 사용자 — 기본 side)
#   LAP2=shelf — 기준 화면도 그대로(1025c 프레임 2245, 11단계 직전 자리): 11단계 중 토크 꺼짐으로 돌아간 만큼만 되돌린다
#   11월 2일 판은 기준을 출발 화면(프레임 0)으로 바꿨는데, 출발 자리와 11단계 직전 자리는 방향·앞뒤가 같고 옆으로 약 7 cm
#   (발 바깥 끝 0.72 m로 환산) 달라 회전·직진만 하는 정렬이 그 옆 차이를 회전으로 메워 틀어진 채 출발했다
shelf = [b for b in blocks if b.startswith("- id: s10_align\n")]
assert len(shelf) == 1
start, n = re.subn(r"^- id: s10_align\n  name: \S+\n", "- id: s0_align_K\n  name: align_at_start_lapK\n", shelf[0], count=1)
assert n == 1 and re.search(r"(?m)^    frame: 2245$", start)
# LAP2=side(기본) — 옆 보정판(org 이슈 112, PR 113으로 main 1ae953a): 기준을 출발 화면(프레임 0)으로 돌리고,
#   옆으로 밀린 만큼 「돌기 → 후진 → 되돌려 돌기 → 전진」으로 비켜 간다. 30° 돌기 전에 팔을 1단계 이동 자세로(11단계 직후 팔이 선반 위)
#   12월 7일 chain2 r02에서 옆 -5.0 cm를 한 번 비켜 가 -0.2 cm로 정렬. 되돌리기 = robot_funcs.sh.bak_20261207_before_lap2default
assert sys.argv[3] in ("side", "shelf"), "LAP2는 side 또는 shelf"
if sys.argv[3] == "side":
    start, m = re.subn(r"(?m)^    frame: 2245$", "    frame: 0", start, count=1)
    start, t = re.subn(r"(?m)^    timeout_s: 60$", "    timeout_s: 80", start, count=1)
    start, a = re.subn(r"(?m)^  align:\n", "  align:\n    edge_first: true\n    lateral: true\n    lateral_width_m: 0.72\n", start, count=1)
    s1 = [b for b in blocks if b.startswith("- id: s1\n")]
    pose = re.search(r"(?m)^  start_pose:\n(?:    .*\n)+", s1[0]) if len(s1) == 1 else None
    assert m == 1 and t == 1 and a == 1 and pose
    start = start.replace("  align:\n", pose.group(0) + "  align:\n", 1)
out = list(blocks)
for k in range(2, laps + 1):
    out.append(start.replace("- id: s0_align_K\n", "- id: s0_align_%d\n" % k, 1).replace("  name: align_at_start_lapK\n", "  name: align_at_start_lap%d\n" % k, 1))
    out += [lap(b, k) for b in blocks]
open(sys.argv[2], "w").write(head + "\nstages:\n" + "".join(out).rstrip("\n") + "\nteleop:" + teleop)
' outputs/chain_all11_recovery.yaml "$1" "${LAP2:-side}" "$2"
}
_twolap() { _laps "$1" 2; }
# _lapword <바퀴 수> — 안내 줄에 쓰는 말(2 = 두)
_lapword() { case $1 in 2) echo 두 ;; 3) echo 세 ;; 4) echo 네 ;; 5) echo 다섯 ;; *) echo "$1" ;; esac; }
# chain2 [번호] — 1~11단계를 두 바퀴 이어서(11단계 뒤 바로 1단계부터), 두 번째 바퀴 단계 이름은 s1_2 꼴, 녹화는 한 에피소드로 DGX에
#   출발 위치는 대강 맞는다고 가정 — 바퀴 사이에 멈추지 않는다. chain3 = 세 바퀴(세 번째 바퀴는 s1_3 꼴)
# 여러 바퀴 함수(chain2·chain3·rrun2·rrun3)는 1단계 이동 중간 방향 맞춤(_mid)이 기본 켬 — 끄려면 MID=0 chain2 꼴
chain2() { MID=${MID:-1} _chainl 2 "$@"; }
chain3() { MID=${MID:-1} _chainl 3 "$@"; }
# _chainl <바퀴 수> [번호] — chain2·chain3 본체
_chainl() {
  local L=$1 w n d cfg repo
  shift
  w=$(_lapword $L)
  _rid || return 2
  d=$(date +%m%d)
  n=$(printf "%02d" "${1:-$(_next outputs/demo/chain${L}_all11_demo_${d}${SFX}_r kiroaiseoul/eval_chain${L}_all11_demo_${d}${SFX}_r)}")
  echo "===== chain${L} ${d}${SFX} r${n} — ${w} 바퀴 ====="
  cfg=outputs/demo/chain${L}_all11_demo_${d}${SFX}_r${n}.yaml
  repo=kiroaiseoul/eval_chain${L}_all11_demo_${d}${SFX}_r${n}
  test -e "$cfg" && { echo "chain${L} ${d} r${n} 은 이미 씀 — 안 쓴 번호로"; return 2; }
  _laps "$cfg" $L || { echo "설정을 ${w} 바퀴로 못 만듦"; return 2; }
  _mid "$cfg" || { echo "1단계 이동을 셋으로 못 나눔"; return 2; }
  _s5hold "$cfg" || { echo "5단계 판별기 유지 시간을 못 넣음"; return 2; }
  sed -i -e "s#^  repo_id: kiroaiseoul/eval_chain_all11_recovery_r00\$#  repo_id: $repo#" \
      -e "s#^  policy_path: kiroaiseoul/pi0full_bs32_s30k_all11_14D\$#  policy_path: $POL#" "$cfg"
  grep -q "$repo" "$cfg" || { echo "설정의 repo_id 줄을 못 바꿈"; return 2; }
  test "$(grep -c "^  policy_path: $POL\$" "$cfg")" = $((8 * L)) || { echo "설정의 정책 $((8 * L))곳을 POL로 못 바꿈"; return 2; }
  LOG=~/eval_logs/demo/$(date +%Y%m%d_%H%M)_chain${L}_r${n}
  env PYTHONUNBUFFERED=1 LEROBOT_INTERVENTION_SERIAL_ENCODING=1 \
    LEROBOT_CHUNK_PREFETCH_TICKS=12 LEROBOT_CHUNK_RTC=1 LEROBOT_CHUNK_SEAM_BLEND_TICKS=8 HF_HUB_OFFLINE=1 \
    uv run python -m stage_runner --config_path "$cfg" > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  dput $repo
}
# rrun [번호] — 1~11단계 체인, 개입 켬, 개입은 $REC에 이어 써서 허브로, 체인 녹화는 저장 안 함, 번호 생략 = 다음 안 쓴 번호
rrun() {
  local n cfg
  _rid || return 2
  n=$(printf "%02d" "${1:-$(_next outputs/recovery/chain_all11_recovery${SFX}_r kiroaiseoul/eval_chain_all11_recovery${SFX}_r)}")
  echo "===== rrun${SFX} r${n} ====="
  cfg=outputs/recovery/chain_all11_recovery${SFX}_r${n}.yaml
  test -e "$cfg" && { echo "r${n} 은 이미 씀 — 안 쓴 번호로"; return 2; }
  sed -e "s#^  repo_id: kiroaiseoul/eval_chain_all11_recovery_r00\$#  repo_id: kiroaiseoul/eval_chain_all11_recovery${SFX}_r${n}#" \
      -e "s#^  fps: 21\$#  fps: 21\n  save: false#" \
      -e "s#^  policy_path: kiroaiseoul/pi0full_bs32_s30k_all11_14D\$#  policy_path: $POL#" \
      outputs/chain_all11_recovery.yaml > "$cfg"
  _mid "$cfg" || { echo "1단계 이동을 셋으로 못 나눔"; return 2; }
  _s5hold "$cfg" || { echo "5단계 판별기 유지 시간을 못 넣음"; return 2; }
  grep -q "^  save: false\$" "$cfg" || { echo "설정에 save: false 를 못 넣음"; return 2; }
  test "$(grep -c "^  policy_path: $POL\$" "$cfg")" = 8 || { echo "설정의 정책 8곳을 POL로 못 바꿈"; return 2; }
  LOG=~/eval_logs/recovery/$(date +%Y%m%d_%H%M)_recovery_r${n}
  env PYTHONUNBUFFERED=1 LEROBOT_INTERVENTION_REPO_ID=$REC LEROBOT_INTERVENTION_SERIAL_ENCODING=1 \
    LEROBOT_CHUNK_PREFETCH_TICKS=12 LEROBOT_CHUNK_RTC=1 LEROBOT_CHUNK_SEAM_BLEND_TICKS=8 HF_HUB_OFFLINE=1 \
    uv run python -m stage_runner --config_path "$cfg" > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  _short $REC && hpush $REC
}
# rrun2 [번호] — rrun을 두 바퀴로(11단계 뒤 바로 1단계부터), 개입은 $REC에 이어 써서 허브로, 체인 녹화는 저장 안 함
#   번호는 rrun과 따로 자동, 바퀴 사이에 멈추지 않는다(chain2와 같음). rrun3 = 세 바퀴, 번호는 rrun2와 따로
# rrun2·rrun3은 1단계 이동 중간 방향 맞춤(_mid)이 기본 켬 — 12월 7일 rrun3 r03에서 세 바퀴 모두 이상 없음, 사용자 「기본으로 켜줘」·「셋 다 켜줘」. 끄려면 MID=0 rrun3 꼴
rrun2() { MID=${MID:-1} _rrunl 2 "$@"; }
rrun3() { MID=${MID:-1} _rrunl 3 "$@"; }
# _rrunl <바퀴 수> [번호] — rrun2·rrun3 본체
_rrunl() {
  local L=$1 w n cfg
  shift
  w=$(_lapword $L)
  _rid || return 2
  n=$(printf "%02d" "${1:-$(_next outputs/recovery/chain${L}_all11_recovery${SFX}_r kiroaiseoul/eval_chain${L}_all11_recovery${SFX}_r)}")
  echo "===== rrun${L}${SFX} r${n} — ${w} 바퀴 ====="
  cfg=outputs/recovery/chain${L}_all11_recovery${SFX}_r${n}.yaml
  test -e "$cfg" && { echo "rrun${L} r${n} 은 이미 씀 — 안 쓴 번호로"; return 2; }
  _laps "$cfg" $L || { echo "설정을 ${w} 바퀴로 못 만듦"; return 2; }
  _mid "$cfg" || { echo "1단계 이동을 셋으로 못 나눔"; return 2; }
  _s5hold "$cfg" || { echo "5단계 판별기 유지 시간을 못 넣음"; return 2; }
  sed -i -e "s#^  repo_id: kiroaiseoul/eval_chain_all11_recovery_r00\$#  repo_id: kiroaiseoul/eval_chain${L}_all11_recovery${SFX}_r${n}#" \
      -e "s#^  fps: 21\$#  fps: 21\n  save: false#" \
      -e "s#^  policy_path: kiroaiseoul/pi0full_bs32_s30k_all11_14D\$#  policy_path: $POL#" "$cfg"
  grep -q "eval_chain${L}_all11_recovery${SFX}_r${n}" "$cfg" || { echo "설정의 repo_id 줄을 못 바꿈"; return 2; }
  grep -q "^  save: false\$" "$cfg" || { echo "설정에 save: false 를 못 넣음"; return 2; }
  test "$(grep -c "^  policy_path: $POL\$" "$cfg")" = $((8 * L)) || { echo "설정의 정책 $((8 * L))곳을 POL로 못 바꿈"; return 2; }
  LOG=~/eval_logs/recovery/$(date +%Y%m%d_%H%M)_recovery${L}_r${n}
  env PYTHONUNBUFFERED=1 LEROBOT_INTERVENTION_REPO_ID=$REC LEROBOT_INTERVENTION_SERIAL_ENCODING=1 \
    LEROBOT_CHUNK_PREFETCH_TICKS=12 LEROBOT_CHUNK_RTC=1 LEROBOT_CHUNK_SEAM_BLEND_TICKS=8 HF_HUB_OFFLINE=1 \
    uv run python -m stage_runner --config_path "$cfg" > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  _short $REC && hpush $REC
}
# rstage <02|07> [번호] — 단계 하나만 개입 켜고 돌림(로봇을 그 단계 앞에 직접 세워 둠), 번호 생략 = 단계마다 다음 안 쓴 번호
#   정책은 RunPod 첫 학습 30k(리커버리 없음) 고정 — POL과 무관(11월 2일 사용자 요청, 회복 개입 영상용)
#   개입은 학습용 $REC가 아니라 회차마다 영상용 데이터셋 recovery_video_s<단계>_<날짜>_r<번호>에 → DGX로만, 허브엔 안 올림
#   전체 녹화는 저장 안 함(rrun과 같음) — 영상은 리더암으로 넘겨받은 구간만
#   새 데이터셋을 만들 때 허브에 같은 이름이 있는지 물어야 해서 이 함수만 온라인(HF_HUB_OFFLINE=0) — 정책은 로컬 경로라 받지 않음
#   P30 = 허브 캐시의 30k 판(스냅숏 이름은 허브 커밋 해시라 같은 판을 받았으면 기기마다 같음 — ⚠ 2호기에서 확인)
P30=/home/trossen-ai/.cache/huggingface/hub/models--kiroaiseoul--pi0full_bs32_s30k_all11_14D/snapshots/90f57e2797c45c05400c497cf24b34da51c4d8c5
rstage() {
  local s=$1 n d cfg vrepo
  _rid || return 2
  case "$s" in 02|07) ;; *) echo "rstage 단계: 02 · 07"; return 2 ;; esac
  test -e "$P30/model.safetensors" || { echo "30k 판이 로컬에 없음 — $P30"; return 2; }
  d=$(date +%m%d)
  n=$(printf "%02d" "${2:-$(_next outputs/recovery/rstage_s${s}_${d}${SFX}_r kiroaiseoul/recovery_video_s${s}_${d}${SFX}_r)}")
  echo "===== rstage s${s} ${d}${SFX} r${n} — 정책 30k(리커버리 없음) · 개입은 영상용 데이터셋 ====="
  cfg=outputs/recovery/rstage_s${s}_${d}${SFX}_r${n}.yaml
  vrepo=kiroaiseoul/recovery_video_s${s}_${d}${SFX}_r${n}
  test -e "$cfg" && { echo "rstage s${s} r${n} 은 이미 씀 — 안 쓴 번호로"; return 2; }
  python3 -c '
import re, sys
head, rest = open(sys.argv[1]).read().split("\nstages:\n", 1)
stages, teleop = rest.split("\nteleop:", 1)
sid = "- id: s%d\n" % int(sys.argv[3])
one = [b for b in re.split(r"(?m)^(?=- id: )", stages) if b.startswith(sid)]
assert len(one) == 1
open(sys.argv[2], "w").write(head + "\nstages:\n" + one[0].rstrip("\n") + "\nteleop:" + teleop)
' outputs/chain_all11_recovery.yaml "$cfg" "$s" || { echo "설정에서 ${s}단계를 못 뽑음"; return 2; }
  sed -i -e "s#^  repo_id: kiroaiseoul/eval_chain_all11_recovery_r00\$#  repo_id: kiroaiseoul/eval_rstage_s${s}_${d}${SFX}_r${n}#" \
      -e "s#^  fps: 21\$#  fps: 21\n  save: false#" \
      -e "s#^  policy_path: kiroaiseoul/pi0full_bs32_s30k_all11_14D\$#  policy_path: $P30#" "$cfg"
  grep -q "eval_rstage_s${s}_" "$cfg" || { echo "설정의 repo_id 줄을 못 바꿈"; return 2; }
  grep -q "^  save: false\$" "$cfg" || { echo "설정에 save: false 를 못 넣음"; return 2; }
  test "$(grep -c "^  policy_path: $P30\$" "$cfg")" = 1 || { echo "설정의 정책을 30k 로컬 경로로 못 바꿈"; return 2; }
  LOG=~/eval_logs/recovery/$(date +%Y%m%d_%H%M)_rstage_s${s}_r${n}
  env PYTHONUNBUFFERED=1 LEROBOT_INTERVENTION_REPO_ID=$vrepo LEROBOT_INTERVENTION_SERIAL_ENCODING=1 \
    LEROBOT_CHUNK_PREFETCH_TICKS=12 LEROBOT_CHUNK_RTC=1 LEROBOT_CHUNK_SEAM_BLEND_TICKS=8 HF_HUB_OFFLINE=0 \
    uv run python -m stage_runner --config_path "$cfg" > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  test -e ~/.cache/huggingface/lerobot/$vrepo/meta/info.json || { echo "개입이 저장되지 않음 — 올릴 것 없음"; return 0; }
  dput $vrepo
}
# s2run <조건> [번호] — 2단계만(로봇을 랙 앞에 세워 둠), 녹화는 DGX로, 번호 생략 = 조건마다 다음 안 쓴 번호
#   조건 — both = RTC + 5차 이음매 8틱(chain과 같음) · rtc = RTC만 · blend = 5차 이음매만 · off = 둘 다 끔
#   청크 선행 추론 12틱은 넷 다 켬
s2run() {
  local c=$1 rtc blend n d cfg repo
  _rid || return 2
  case "$c" in
    both) rtc=1; blend=8 ;;
    rtc) rtc=1; blend=0 ;;
    blend) rtc=0; blend=8 ;;
    off) rtc=0; blend=0 ;;
    *) echo "s2run 조건: both · rtc · blend · off"; return 2 ;;
  esac
  d=$(date +%m%d)
  n=$(printf "%02d" "${2:-$(_next outputs/demo/s2_${d}${SFX}_${c}_r kiroaiseoul/eval_s2_${d}${SFX}_${c}_r)}")
  echo "===== s2run ${c} ${d}${SFX} r${n} — RTC ${rtc} · 5차 이음매 ${blend} ====="
  cfg=outputs/demo/s2_${d}${SFX}_${c}_r${n}.yaml
  repo=kiroaiseoul/eval_s2_${d}${SFX}_${c}_r${n}
  test -e "$cfg" && { echo "s2run ${c} r${n} 은 이미 씀 — 안 쓴 번호로"; return 2; }
  python3 -c '
import re, sys
head, rest = open(sys.argv[1]).read().split("\nstages:\n", 1)
stages, teleop = rest.split("\nteleop:", 1)
s2 = [b for b in re.split(r"(?m)^(?=- id: )", stages) if b.startswith("- id: s2\n")]
assert len(s2) == 1
open(sys.argv[2], "w").write(head + "\nstages:\n" + s2[0].rstrip("\n") + "\nteleop:" + teleop)
' outputs/chain_all11_recovery.yaml "$cfg" || { echo "설정에서 2단계를 못 뽑음"; return 2; }
  sed -i -e "s#^  repo_id: kiroaiseoul/eval_chain_all11_recovery_r00\$#  repo_id: $repo#" \
      -e "s#^  policy_path: kiroaiseoul/pi0full_bs32_s30k_all11_14D\$#  policy_path: $POL#" "$cfg"
  grep -q "$repo" "$cfg" || { echo "설정의 repo_id 줄을 못 바꿈"; return 2; }
  test "$(grep -c "^  policy_path: $POL\$" "$cfg")" = 1 || { echo "설정의 정책을 POL로 못 바꿈"; return 2; }
  LOG=~/eval_logs/demo/$(date +%Y%m%d_%H%M)_s2_${c}_r${n}
  env PYTHONUNBUFFERED=1 LEROBOT_INTERVENTION_SERIAL_ENCODING=1 \
    LEROBOT_CHUNK_PREFETCH_TICKS=12 LEROBOT_CHUNK_RTC=$rtc LEROBOT_CHUNK_SEAM_BLEND_TICKS=$blend \
    LEROBOT_CHUNK_EXECUTION_LOG=$LOG.chunk.csv HF_HUB_OFFLINE=1 \
    uv run python -m stage_runner --config_path "$cfg" > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  dput $repo
}
echo "함수 준비 — 로봇 ${RID:-표식 없음} · 정책 ${POL##*/} · tele · pev · chain · chain2 · chain3 · rrun · rrun2 · rrun3 · rstage · s2run · pre · dput · hpush · hpull"
