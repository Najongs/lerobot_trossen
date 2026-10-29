#!/usr/bin/env bash
# task01 한 번 — ① ACT 정책이 랙 쪽으로 간다(odom 판정으로 끊음) ② 랙을 감지해 남은 회전·직진을 계획 ③ 실행·재측정 반복(arrive.py correct --by rack)
# 🚨 베이스가 움직인다. 출발 표시에 세운 뒤:
#   TROSSEN_PC=pc1 scripts/run_task.sh            # 기준 t01
#   DRY_RUN=1 TROSSEN_PC=pc1 scripts/run_task.sh  # 정책은 명령만, 보정은 가짜 베이스
set -euo pipefail
cd "$(dirname "$0")/.."
R=${R:-kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000}   # README 정책 #76
NAME=${NAME:-t01}
ARRIVE_GATE=odom ARRIVE_STATS=configs/t01_demo_endpoints.json scripts/run_policy.sh "$R" 1 100 1
echo "== 정책 끝 → 랙 감지·보정 ($NAME)"
./run.sh scripts/arrive.py correct --name "$NAME" --by rack --yes $([[ "${DRY_RUN:-0}" == 1 ]] && echo --dry-run)
