#!/bin/bash
# J28 GIST30+드롭아웃 두 시드 후처리: 끝나면 매니페스트 사본 확인 → public → 우리 홀드아웃 + GIST 홀드아웃 start_chunk_check(first) → 상태 파일.
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
RUNS=(exp_all11_c100_gist30_drop_s1000 exp_all11_c100_gist30_drop_s2000); NAMES=(NAJY_act_all11_c100_gist30_drop_27D_60k_s1000 NAJY_act_all11_c100_gist30_drop_27D_60k_s2000)
G=(GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8 GPU-3878af6f-5468-7888-1e35-3649eeffcbf8)
ST=/raid/kiro-ai/eval/c100_gist_drop_status.txt
one(){ i=$1; r=${RUNS[$i]}; L=/raid/kiro-ai/logs/act/$r.log; O=/raid/kiro-ai/outputs/act/$r; C=$O/checkpoints/060000/pretrained_model; T=c100_gist30_drop_s${r##*_s}
  w=0; until [ -f $L ] && grep -q "=== launch" $L; do sleep 60; w=$((w+1)); [ $w -gt 120 ] && { echo "$(date -Is) NOLAUNCH $r" >> $ST; return 1; }; done
  echo "$(date -Is) LAUNCHED $r" >> $ST
  until grep -q "End of training" $L && [ -f $C/model.safetensors ]; do sleep 120; if grep -qE "Traceback|out of memory|loss:nan" $L && ! pgrep -f "output_dir=$O" >/dev/null; then echo "$(date -Is) FAILED $r" >> $ST; return 1; fi; done
  sleep 30
  [ -f $O/multi_manifest.json ] || { cp configs/datasets/all11_tr_hot_gist30_drop.json $O/multi_manifest.json; echo "$(date -Is) MANIFEST 사본 복원 $r" >> $ST; }
  out=$(HF_HUB_OFFLINE=0 timeout 1500 uv run --no-sync python scripts/hub_upload_ckpt.py $r 60000 --name ${NAMES[$i]} --public 2>&1 | grep -E "^OK|^!!|Error|https://" | tail -2 | tr '\n' ' ')
  echo "$(date -Is) UPLOAD $r :: $out" >> $ST
  CUDA_VISIBLE_DEVICES=${G[$i]} HF_HUB_OFFLINE=1 timeout 2400 uv run --no-sync python scripts/start_chunk_check.py --checkpoint $C --out /raid/kiro-ai/eval/STARTCHUNK_${T}_60k_first.json > /raid/kiro-ai/eval/startchunk_${T}_60k.log 2>&1
  CUDA_VISIBLE_DEVICES=${G[$i]} HF_HUB_OFFLINE=1 timeout 3000 uv run --no-sync python scripts/start_chunk_check.py --checkpoint $C --manifest-dir configs/datasets/gist_ho --out /raid/kiro-ai/eval/STARTCHUNK_gistho_${T}_60k.json > /raid/kiro-ai/eval/startchunk_gistho_${T}_60k.log 2>&1
  echo "$(date -Is) SCORED $r :: ours err=$(grep -cE 'Traceback|없다' /raid/kiro-ai/eval/startchunk_${T}_60k.log) gist err=$(grep -cE 'Traceback|없다' /raid/kiro-ai/eval/startchunk_gistho_${T}_60k.log)" >> $ST
}
for i in 0 1; do one $i & done; wait; echo "$(date -Is) ALLDONE" >> $ST
