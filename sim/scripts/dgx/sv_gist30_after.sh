#!/bin/bash
# J18 SmolVLA gist30 60K 후처리: 끝나면 매니페스트 사본 확인 → public 업로드 → 상태 파일. 실패 신호는 상태 파일에 적는다.
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
r=sv_all11_gist30_s1000; N=NAJY_smolvla_all11_gist30_60k_s1000
L=/raid/kiro-ai/logs/smolvla/$r.log; O=/raid/kiro-ai/outputs/smolvla/$r; C=$O/checkpoints/060000/pretrained_model
ST=/raid/kiro-ai/eval/sv_gist30_status.txt
w=0; until [ -f $L ] && grep -q "=== launch(main)" $L; do sleep 60; w=$((w+1)); [ $w -gt 120 ] && { echo "$(date -Is) NOLAUNCH" >> $ST; exit 1; }; done
echo "$(date -Is) LAUNCHED $r" >> $ST
until grep -q "End of training" $L && [ -f $C/model.safetensors ]; do
  sleep 120
  if grep -qE "Traceback|out of memory|loss:nan" $L && ! pgrep -f "output_dir=$O" >/dev/null; then echo "$(date -Is) FAILED $r (로그 오류 + 프로세스 없음)" >> $ST; exit 1; fi
  if ! pgrep -f "output_dir=$O" >/dev/null && ! grep -q "End of training" $L; then sleep 120; pgrep -f "output_dir=$O" >/dev/null || { echo "$(date -Is) DIED $r (프로세스 없음, End of training 없음)" >> $ST; exit 1; }; fi
done
sleep 30
[ -f $O/multi_manifest.json ] || { cp configs/datasets/all11_tr_nohot_gist30.json $O/multi_manifest.json && echo "$(date -Is) MANIFEST 사본 없어 git 매니페스트로 복원" >> $ST; }
grep -q '"task_onehot"' $O/multi_manifest.json && echo "$(date -Is) !! 매니페스트 사본에 task_onehot 이 있다" >> $ST
out=$(HF_HUB_OFFLINE=0 timeout 1800 uv run --no-sync python scripts/hub_upload_ckpt.py $r 60000 --root /raid/kiro-ai/outputs/smolvla --name $N --public 2>&1 | grep -E "^OK|^!!|Error|https://" | tail -2 | tr '\n' ' ')
echo "$(date -Is) UPLOAD $r :: $out" >> $ST
echo "$(date -Is) ALLDONE" >> $ST
