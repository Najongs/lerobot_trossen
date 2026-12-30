#!/bin/bash
# J72·J74(1호기) 단계 전문가 — 우리 데이터 전부·120K. 홀드아웃이 없으므로 채점 대신 **60K 를 먼저 public**(10/20 오전 실기용),
# 120K 끝나면 120K public. 상태 $ST. 사용: setsid nohup scripts/dgx/solo_all_after.sh >/dev/null 2>&1 < /dev/null &
ST=/raid/kiro-ai/eval/solo_all_status.txt
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
# run 허브이름 앞부분(뒤에 _60k_s1000 / _120k_s1000)
RUNS=(
  "exp_task02_c100_gist30_soloall_s1000 NAJY_act_task02_c100_gist30_soloall_16D"
  "exp_task03_c100_gist30_soloall_s1000 NAJY_act_task03_c100_gist30_soloall_16D"
)
alive(){ pgrep -f "[o]utput_dir=/raid/kiro-ai/outputs/act/$1( |\$)" >/dev/null; }
up(){ local r=$1 step=$2 name=$3 C=/raid/kiro-ai/outputs/act/$1/checkpoints/$2/pretrained_model
  until [ -f $C/model.safetensors ]; do sleep 120
    if ! alive $r && [ ! -f $C/model.safetensors ]; then echo "$(date -Is) DIED $r (before $step) :: $(grep -E 'Traceback|Error|nan' /raid/kiro-ai/logs/act/$r.log | tail -1)" >> $ST; return 1; fi; done
  sleep 90   # 저장이 끝나도록
  out=$(HF_HUB_OFFLINE=0 timeout 1500 uv run --no-sync python scripts/hub_upload_ckpt.py $r $((10#$step)) --name $name --public 2>&1 | grep -E "^OK|^!!|Error" | tail -2)
  echo "$(date -Is) UPLOAD $r $step :: $out" >> $ST; }
one(){ read -r r base <<< "$1"
  up $r 060000 ${base}_60k_s1000 || return
  up $r 120000 ${base}_120k_s1000; }
echo "$(date -Is) START waiter (git $(git rev-parse --short HEAD))" >> $ST
for r in "${RUNS[@]}"; do one "$r" & done; wait; echo "$(date -Is) ALLDONE" >> $ST
