#!/bin/bash
# J31(R3) GIST30+세 카메라 기하 증강 두 시드 후처리: 끝나면 매니페스트 사본 확인 → public → 우리 홀드아웃 + GIST 홀드아웃 + far-start 홀드아웃
# start_chunk_check(first) → 상태 파일. 채점 GPU 는 각 런이 쓰던 묶음의 첫 장(s1000 = GPU 1, s2000 = GPU 6 — launch_c100_gist_geo.sh).
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
RUNS=(exp_all11_c100_gist30_geo_s1000 exp_all11_c100_gist30_geo_s2000); NAMES=(NAJY_act_all11_c100_gist30_geo_27D_60k_s1000 NAJY_act_all11_c100_gist30_geo_27D_60k_s2000)
G=(GPU-dca1ea06-db90-d2df-3db5-40e5dd8f4a91 GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2)
ST=/raid/kiro-ai/eval/c100_gist_geo_status.txt
one(){ i=$1; r=${RUNS[$i]}; L=/raid/kiro-ai/logs/act/$r.log; O=/raid/kiro-ai/outputs/act/$r; C=$O/checkpoints/060000/pretrained_model; T=c100_gist30_geo_s${r##*_s}
  w=0; until [ -f $L ] && grep -q "=== launch" $L; do sleep 60; w=$((w+1)); [ $w -gt 1440 ] && { echo "$(date -Is) NOLAUNCH $r" >> $ST; return 1; }; done
  echo "$(date -Is) LAUNCHED $r" >> $ST
  until grep -q "End of training" $L && [ -f $C/model.safetensors ]; do sleep 120; if ! pgrep -f "output_dir=$O( |$)" >/dev/null; then sleep 90; pgrep -f "output_dir=$O( |$)" >/dev/null || grep -q "End of training" $L || { echo "$(date -Is) FAILED $r (프로세스 없음: $(grep -cE "Traceback|out of memory|loss:nan" $L) 오류 줄)" >> $ST; return 1; }; fi; done
  sleep 30
  [ -f $O/multi_manifest.json ] || { cp configs/datasets/all11_tr_hot_gist30_geo.json $O/multi_manifest.json; echo "$(date -Is) MANIFEST 사본 복원 $r" >> $ST; }
  out=$(HF_HUB_OFFLINE=0 timeout 1500 uv run --no-sync python scripts/hub_upload_ckpt.py $r 60000 --name ${NAMES[$i]} --public 2>&1 | grep -E "^OK|^!!|Error|https://" | tail -2 | tr '\n' ' ')
  echo "$(date -Is) UPLOAD $r :: $out" >> $ST
  CUDA_VISIBLE_DEVICES=${G[$i]} HF_HUB_OFFLINE=1 timeout 2400 uv run --no-sync python scripts/start_chunk_check.py --checkpoint $C --out /raid/kiro-ai/eval/STARTCHUNK_${T}_60k_first.json > /raid/kiro-ai/eval/startchunk_${T}_60k.log 2>&1
  CUDA_VISIBLE_DEVICES=${G[$i]} HF_HUB_OFFLINE=1 timeout 3000 uv run --no-sync python scripts/start_chunk_check.py --checkpoint $C --manifest-dir configs/datasets/gist_ho --out /raid/kiro-ai/eval/STARTCHUNK_gistho_${T}_60k.json > /raid/kiro-ai/eval/startchunk_gistho_${T}_60k.log 2>&1
  mkdir -p /raid/kiro-ai/eval/FAR
  CUDA_VISIBLE_DEVICES=${G[$i]} HF_HUB_OFFLINE=1 timeout 3000 uv run --no-sync python scripts/start_chunk_check.py --checkpoint $C --manifest-dir configs/datasets/far_start_ho --out /raid/kiro-ai/eval/FAR/STARTCHUNK_far_${T}_60k.json > /raid/kiro-ai/eval/FAR/far_${T}_60k.log 2>&1
  echo "$(date -Is) SCORED $r :: ours err=$(grep -cE 'Traceback|없다' /raid/kiro-ai/eval/startchunk_${T}_60k.log) gist err=$(grep -cE 'Traceback|없다' /raid/kiro-ai/eval/startchunk_gistho_${T}_60k.log) far err=$(grep -cE 'Traceback|없다' /raid/kiro-ai/eval/FAR/far_${T}_60k.log)" >> $ST
}
for i in 0 1; do one $i & done; wait; echo "$(date -Is) ALLDONE" >> $ST
