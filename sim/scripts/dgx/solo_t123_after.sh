#!/bin/bash
# J67~J70 단계 전문가 후처리: 15K·30K·45K·60K 체크포인트마다 그 단계만 start_chunk_check(first) — 우리 홀드아웃 + GIST 홀드아웃,
# 60K 에서 public 업로드. 상태 $ST. t02 는 il 홀드아웃(26 ep)과 #51·#2 공통 미학습 5 ep(109·114·119·124·129) 두 벌 (loop_board J68 「채점 누수 주의」).
# 채점 GPU = 그 런의 첫 장(학습 13G + 채점 수 G, 32G 안). 사용: setsid nohup scripts/dgx/solo_t123_after.sh >/dev/null 2>&1 &
ST=/raid/kiro-ai/eval/solo_t123_status.txt; E=/raid/kiro-ai/eval; H=$E/solo_ho
cd /home/kiro-ai/NAJY/vla/lerobot_trossen/sim
# run 단계 첫GPU 우리홀드아웃_dir목록(:구분, 빈칸=기본) 허브이름
RUNS=(
  "exp_task01_c100_gist30_solo_s1000 1 GPU-3878af6f-5468-7888-1e35-3649eeffcbf8 - NAJY_act_task01_c100_gist30_solo_16D_60k_s1000"
  "exp_task02_c100_gist30_solo_il_s1000 2 GPU-d967908d-8c2e-f7eb-01f7-cc4e587eace8 $H/t02il:$H/t02c5 NAJY_act_task02_c100_gist30_solo_il_16D_60k_s1000"
  "exp_task02_c100_gist30_solo_il_reef_s1000 2 GPU-abfacb29-09e7-bc78-9161-ab2165e3c22c $H/t02il:$H/t02c5 NAJY_act_task02_c100_gist30_solo_il_reef_16D_60k_s1000"
  "exp_task03_c100_gist30_solo_s1000 3 GPU-b427b26c-f159-20e1-d4f3-ea9b9a3c51f2 - NAJY_act_task03_c100_gist30_solo_16D_60k_s1000"
)
alive(){ pgrep -f "[o]utput_dir=/raid/kiro-ai/outputs/act/$1( |\$)" >/dev/null; }
one(){ read -r r stg gpu dirs name <<< "$1"; local L=/raid/kiro-ai/logs/act/$r.log D=/raid/kiro-ai/outputs/act/$r T=${r#exp_}; T=${T%_s1000}
  for step in 015000 030000 045000 060000; do local C=$D/checkpoints/$step/pretrained_model k=$((10#$step / 1000))k
    until [ -f $C/model.safetensors ]; do sleep 120
      if ! alive $r && [ ! -f $C/model.safetensors ]; then echo "$(date -Is) DIED $r (before $k) :: $(grep -E 'Traceback|Error|nan' $L | tail -1)" >> $ST; return; fi; done
    sleep 60   # 저장이 끝나도록
    export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu
    local res=""
    for dd in ${dirs//:/ }; do local md="" tag=ours; [ "$dd" != - ] && { md="--manifest-dir $dd"; tag=$(basename $dd); }
      timeout 2400 uv run --no-sync python scripts/start_chunk_check.py --checkpoint $C --stages $stg $md --out $E/STARTCHUNK_solo_${T}_${tag}_${k}.json > $E/startchunk_solo_${T}_${tag}_${k}.log 2>&1
      res="$res $tag=$?"; done
    timeout 3000 uv run --no-sync python scripts/start_chunk_check.py --checkpoint $C --stages $stg --manifest-dir configs/datasets/gist_ho --out $E/STARTCHUNK_gistho_solo_${T}_${k}.json > $E/startchunk_gistho_solo_${T}_${k}.log 2>&1
    echo "$(date -Is) SCORED $r $k ::$res gist=$?" >> $ST
  done
  until grep -q "End of training" $L; do sleep 60; alive $r || break; done
  out=$(HF_HUB_OFFLINE=0 timeout 1500 uv run --no-sync python scripts/hub_upload_ckpt.py $r 60000 --name $name --public 2>&1 | grep -E "^OK|^!!|Error" | tail -2)
  echo "$(date -Is) UPLOAD $r :: $out" >> $ST; }
echo "$(date -Is) START waiter (git $(git rev-parse --short HEAD))" >> $ST
for r in "${RUNS[@]}"; do one "$r" & done; wait; echo "$(date -Is) ALLDONE" >> $ST
