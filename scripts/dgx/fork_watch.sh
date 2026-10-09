#!/bin/bash
# fork 새 커밋(내 SHA 제외) · 5라운드 상태 줄 변화 · 5라운드 학습 로그 이상 중 하나가 생기면 알리고 끝난다.
cd /home/kiro-ai/NAJY; a=$(git -C trossen-ai-simulation rev-parse najongs/main); b=$(git -C lerobot_trossen rev-parse najongs/main)
ST=/raid/kiro-ai/eval/v5_status.txt; last=$(wc -l < $ST 2>/dev/null || echo 0)
V=/raid/kiro-ai/logs/act; declare -A off
for f in $V/exp_all11_v5_*.log; do off[$f]=$(wc -l < $f); done
while true; do sleep 180
  git -C trossen-ai-simulation fetch -q najongs 2>/dev/null; git -C lerobot_trossen fetch -q najongs 2>/dev/null
  na=$(git -C trossen-ai-simulation log --format='%h %an %s' $a..najongs/main 2>/dev/null | grep -v -F -f /raid/kiro-ai/eval/_watch_my_shas.txt)
  nb=$(git -C lerobot_trossen log --format='%h %an %s' $b..najongs/main 2>/dev/null | grep -v -F -f /raid/kiro-ai/eval/_watch_my_shas.txt)
  if [ -n "$na$nb" ]; then echo "새 커밋 $(date -Is)"; [ -n "$na" ] && echo "[sim]" && echo "$na"; [ -n "$nb" ] && echo "[lerobot]" && echo "$nb"; exit 0; fi
  n=$(wc -l < $ST 2>/dev/null || echo 0); [ "$n" != "$last" ] && { echo "v5 상태 $(date -Is)"; cat $ST; exit 0; }
  for f in "${!off[@]}"; do
    bad=$(tail -n +$((off[$f]+1)) $f | grep -m3 -E "Traceback|out of memory|loss:nan|loss:inf|Killed")
    [ -n "$bad" ] && { echo "학습 이상 $(date -Is) $f"; echo "$bad"; exit 0; }
  done
done
