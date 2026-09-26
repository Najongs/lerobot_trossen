#!/usr/bin/env bash
# 실험을 중단하되 **산출물은 남긴다.** stop_exp.sh 는 체크포인트까지 지우는데,
# 이미 채점에 쓴 체크포인트는 판정의 증거라 지우면 재현이 불가능해진다.
# 종료 절차는 stop_exp.sh 와 같다 (런처와 랭크가 세션 ID 가 달라 SID 를 모아 죽인다).
n=$1
[[ -z "$n" ]] && { echo "사용법: $0 <실험이름>"; exit 1; }
pat="output_dir=/raid/kiro-ai/outputs/act/$n"
for round in 1 2 3; do
  pids=$(pgrep -f "$pat" 2>/dev/null)
  [[ -z "$pids" ]] && break
  sids=$(for p in $pids; do ps -o sid= -p "$p" 2>/dev/null; done | tr -d ' ' | sort -u)
  sig=$([[ $round -eq 1 ]] && echo TERM || echo KILL)
  for s in $sids; do kill -$sig -- "-$s" 2>/dev/null; done
  for p in $pids; do kill -$sig "$p" 2>/dev/null; done
  sleep $([[ $round -eq 1 ]] && echo 10 || echo 4)
done
left=$(pgrep -cf "$pat" 2>/dev/null); left=${left:-0}
echo "$n 중단 (체크포인트 보존, 잔여 $left)"
[[ "$left" -gt 0 ]] && exit 1 || exit 0
