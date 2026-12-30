#!/bin/bash
# GIST 혼합 두 시드: 15K → 사본 확인 → public → 우리 홀드아웃 + GIST 홀드아웃 start_chunk_check(first). 상태 $ST.
ST=/raid/kiro-ai/eval/c100_gist_long_status.txt; cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
RUNS=(exp_all11_c100_gist30_long_s1000 exp_all11_c100_gist30_long_s2000); NAMES=(NAJY_act_all11_c100_gist30_27D_60k_s1000 NAJY_act_all11_c100_gist30_27D_60k_s2000)
G=(GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8 GPU-3878af6f-5468-7888-1e35-3649eeffcbf8)
one(){ local i=$1 r=${RUNS[$1]}; local L=/raid/kiro-ai/logs/act/$r.log; local D=/raid/kiro-ai/outputs/act/$r; local C=$D/checkpoints/060000/pretrained_model
  local w=0; until [ -f $L ] && grep -q "=== launch" $L; do sleep 60; w=$((w+1)); [ $w -gt 1440 ] && { echo "$(date -Is) NOLAUNCH $r" >> $ST; return; }; done
  echo "$(date -Is) LAUNCHED $r" >> $ST
  until grep -q "End of training" $L && [ -f $C/model.safetensors ]; do sleep 60; if grep -qE "Traceback|out of memory|loss:nan" $L && ! pgrep -f "output_dir=$D" >/dev/null; then echo "$(date -Is) DIED $r" >> $ST; return; fi; done
  sleep 20; [ -f $D/multi_manifest.json ] || python3 -c "import json;json.dump(json.load(open('configs/datasets/all11_tr_hot_gist30.json')),open('$D/multi_manifest.json','w'),indent=1,ensure_ascii=False)"
  out=$(HF_HUB_OFFLINE=0 timeout 1500 uv run --no-sync python scripts/hub_upload_ckpt.py $r 60000 --name ${NAMES[$i]} --public 2>&1 | grep -E "^OK|^!!|Error" | tail -2); echo "$(date -Is) UPLOAD $r :: $out" >> $ST
  export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${G[$i]}; local T=${r#exp_all11_}
  timeout 2400 uv run --no-sync python scripts/start_chunk_check.py --checkpoint $C --out /raid/kiro-ai/eval/STARTCHUNK_${T}_60k_first.json > /raid/kiro-ai/eval/startchunk_${T}_60k.log 2>&1
  timeout 3000 uv run --no-sync python scripts/start_chunk_check.py --checkpoint $C --manifest-dir configs/datasets/gist_ho --out /raid/kiro-ai/eval/STARTCHUNK_gistho_${T}_60k.json > /raid/kiro-ai/eval/startchunk_gistho_${T}_60k.log 2>&1
  echo "$(date -Is) SCORED $r :: ours err=$(grep -cE 'Traceback|없다' /raid/kiro-ai/eval/startchunk_${T}_60k.log) gist err=$(grep -cE 'Traceback|없다' /raid/kiro-ai/eval/startchunk_gistho_${T}_60k.log)" >> $ST; }
for i in 0 1; do one $i & done; wait; echo "$(date -Is) ALLDONE" >> $ST
