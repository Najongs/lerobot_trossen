# rrun_from.sh — rrun·chain을 중간 단계부터, robot_funcs.sh 다음에 source
#   2026-11-23 홍보영상 촬영용으로 추가(윤준원 요청) — robot_funcs.sh는 그대로, 이 파일만 지우면 원상복구
# 시작 단계 02~11 — 바로 앞이 정렬이면 그 정렬부터(02 ← 랙 앞 정렬 · 04 ← 비커 앞 정렬 · 07 ← 냉장고 앞 정렬
#   · 08 ← 비커 바꾸기 전 정렬 · 11 ← 선반 앞 정렬), 01부터는 그냥 chain·rrun
# _fromfirst <시작 단계> — 그 시작 단계에서 처음 도는 단계 id
_fromfirst() {
  case "$1" in
    02) echo s1_align ;; 03) echo s3 ;; 04) echo s3_align ;; 05) echo s5 ;; 06) echo s6 ;;
    07) echo s6_align ;; 08) echo s7_align ;; 09) echo s9 ;; 10) echo s10 ;; 11) echo s10_align ;;
    *) echo "시작 단계: 02~11 두 자리(01부터는 그냥 chain·rrun)" >&2; return 2 ;;
  esac
}
# _fromcut <설정> <첫 단계 id> — outputs/chain_all11_recovery.yaml의 19개 블록에서 첫 단계 앞을 빼 <설정>에 씀
_fromcut() {
  python3 -c '
import re, sys
head, rest = open(sys.argv[1]).read().split("\nstages:\n", 1)
stages, teleop = rest.split("\nteleop:", 1)
blocks = [b.rstrip("\n") + "\n" for b in re.split(r"(?m)^(?=- id: )", stages) if b.startswith("- id: ")]
ids = [re.match(r"- id: (\S+)", b).group(1) for b in blocks]
assert len(blocks) == 19 and sys.argv[3] in ids, ids
open(sys.argv[2], "w").write(head + "\nstages:\n" + "".join(blocks[ids.index(sys.argv[3]):]).rstrip("\n") + "\nteleop:" + teleop)
' outputs/chain_all11_recovery.yaml "$1" "$2"
}
# chainf <시작 단계 02~11> [번호] — chain과 같은 설정(개입 없음·리더암 안 씀·체인 녹화는 DGX로)에서 시작 단계 앞을 뺀다
chainf() {
  local s=$1 first n d cfg repo
  _rid || return 2
  first=$(_fromfirst "$s") || return 2
  d=$(date +%m%d)
  n=$(printf "%02d" "${2:-$(_next outputs/demo/chain_all11_demo_${d}${SFX}_from${s}_r kiroaiseoul/eval_chain_all11_demo_${d}${SFX}_from${s}_r)}")
  echo "===== chainf ${d}${SFX} from${s} r${n} — ${first}부터 ====="
  cfg=outputs/demo/chain_all11_demo_${d}${SFX}_from${s}_r${n}.yaml
  repo=kiroaiseoul/eval_chain_all11_demo_${d}${SFX}_from${s}_r${n}
  test -e "$cfg" && { echo "chainf ${s} r${n} 은 이미 씀 — 안 쓴 번호로"; return 2; }
  _fromcut "$cfg" "$first" || { echo "설정에서 ${first}부터 못 뽑음"; return 2; }
  _s5hold "$cfg" || { echo "5단계 판별기 유지 시간을 못 넣음"; return 2; }
  sed -i -e "s#^  repo_id: kiroaiseoul/eval_chain_all11_recovery_r00\$#  repo_id: $repo#" \
      -e "s#^  policy_path: kiroaiseoul/pi0full_bs32_s30k_all11_14D\$#  policy_path: $POL#" "$cfg"
  grep -q "$repo" "$cfg" || { echo "설정의 repo_id 줄을 못 바꿈"; return 2; }
  test "$(grep -c "^  policy_path: $POL\$" "$cfg")" = "$(grep -c '^  policy_path: ' "$cfg")" || { echo "설정의 정책을 전부 POL로 못 바꿈"; return 2; }
  LOG=~/eval_logs/demo/$(date +%Y%m%d_%H%M)_chain_from${s}_r${n}
  env PYTHONUNBUFFERED=1 LEROBOT_INTERVENTION_SERIAL_ENCODING=1 \
    LEROBOT_CHUNK_PREFETCH_TICKS=12 LEROBOT_CHUNK_RTC=1 LEROBOT_CHUNK_SEAM_BLEND_TICKS=8 HF_HUB_OFFLINE=1 \
    uv run python -m stage_runner --config_path "$cfg" > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  dput $repo
}
# rrunf <시작 단계 02~11> [번호] — rrun과 같은 설정(개입 켬·체인 녹화 저장 안 함·개입은 $REC에 이어 써서 허브로)에서 시작 단계 앞을 뺀다
rrunf() {
  local s=$1 first n cfg repo
  _rid || return 2
  first=$(_fromfirst "$s") || return 2
  n=$(printf "%02d" "${2:-$(_next outputs/recovery/chain_all11_recovery_from${s}${SFX}_r kiroaiseoul/eval_chain_all11_recovery_from${s}${SFX}_r)}")
  echo "===== rrunf from${s}${SFX} r${n} — ${first}부터 ====="
  cfg=outputs/recovery/chain_all11_recovery_from${s}${SFX}_r${n}.yaml
  repo=kiroaiseoul/eval_chain_all11_recovery_from${s}${SFX}_r${n}
  test -e "$cfg" && { echo "rrunf ${s} r${n} 은 이미 씀 — 안 쓴 번호로"; return 2; }
  _fromcut "$cfg" "$first" || { echo "설정에서 ${first}부터 못 뽑음"; return 2; }
  _s5hold "$cfg" || { echo "5단계 판별기 유지 시간을 못 넣음"; return 2; }
  sed -i -e "s#^  repo_id: kiroaiseoul/eval_chain_all11_recovery_r00\$#  repo_id: $repo#" \
      -e "s#^  fps: 21\$#  fps: 21\n  save: false#" \
      -e "s#^  policy_path: kiroaiseoul/pi0full_bs32_s30k_all11_14D\$#  policy_path: $POL#" "$cfg"
  grep -q "$repo" "$cfg" || { echo "설정의 repo_id 줄을 못 바꿈"; return 2; }
  grep -q "^  save: false\$" "$cfg" || { echo "설정에 save: false 를 못 넣음"; return 2; }
  test "$(grep -c "^  policy_path: $POL\$" "$cfg")" = "$(grep -c '^  policy_path: ' "$cfg")" || { echo "설정의 정책을 전부 POL로 못 바꿈"; return 2; }
  LOG=~/eval_logs/recovery/$(date +%Y%m%d_%H%M)_recovery_from${s}_r${n}
  env PYTHONUNBUFFERED=1 LEROBOT_INTERVENTION_REPO_ID=$REC LEROBOT_INTERVENTION_SERIAL_ENCODING=1 \
    LEROBOT_CHUNK_PREFETCH_TICKS=12 LEROBOT_CHUNK_RTC=1 LEROBOT_CHUNK_SEAM_BLEND_TICKS=8 HF_HUB_OFFLINE=1 \
    uv run python -m stage_runner --config_path "$cfg" > >(tee -a "$LOG.log") 2>&1
  echo "RC=$?  LOG=$LOG.log"
  _short $REC && hpush $REC
}
echo "중간 시작 함수 준비 — chainf · rrunf 02~11"
