# scripts/dgx — 1호기(DGX1) 세션 자동화 (2호기 = sandia 는 자기 체크아웃에서 돈다) (2026-10-09 레포로 옮김)

10/08~09 세션이 scratchpad 에 두고 쓰던 것을 그대로 옮겼다. **새 세션은 이 스크립트를 scratchpad 로 복사하거나 여기서 바로 쓴다.**
루프의 정본 설명은 `docs/multi_server_setup.md` 「GPU 송수신 루프」, 현재 위치는 lerobot_trossen `docs/notes/2026-10-09-handoff_najy.md`.

| 파일 | 역할 | 쓰는 법 |
|---|---|---|
| `fork_watch.sh` | fork 두 레포(sim·lerobot_trossen)에 **남의 커밋**이 오거나 학습 로그에 NaN·OOM·Traceback 이 찍히면 한 줄 찍고 끝난다(3분 간격). 내 커밋은 `/raid/kiro-ai/eval/_watch_my_shas.txt` 의 SHA 로 뺀다 — **push 할 때마다 `git rev-parse --short HEAD >> 그 파일`** | `bash scripts/dgx/fork_watch.sh` 를 백그라운드로(2 h 상한 → 알림 뒤 다시 건다). 끝나면 다시 걸어야 한다 |
| `score_c100.sh <run> <GPU UUID> [STEP]` | 체크포인트 하나 채점: `start_chunk_check` first·trim · cond_diag both · 출발·끝 정지 · 진행도(17D 면) → `/raid/kiro-ai/eval/score<K>k_<run>.log` | 학습과 GPU 를 나눠 써도 된다(수 GB) |
| `after_train_template.sh` | 런 둘이 끝나면 매니페스트 사본 확인 → `hub_upload_ckpt.py --public` → 우리/GIST 홀드아웃 `start_chunk_check`. RUNS·NAMES·G·STEP 을 바꿔 쓴다. 상태는 `/raid/kiro-ai/eval/<이름>_status.txt` | `setsid nohup bash … &` 로 떼어 둔다 |
| `gist_ho_baseline.sh` | 우리 데이터만 본 모델을 GIST 홀드아웃(`configs/datasets/gist_ho`)에 넣는 기준선 | — |

규칙(host.md): 학습 런처 `scripts/launch_*.sh` 는 Claude 가 직접 띄운다 — 큐 문서에 먼저 적고, 띄운 뒤 로그 역검증(파라미터·프레임·플래그·시드)을 같은 세션에 남긴다.

데이터 품질 감사(10/10): `CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --no-sync python scripts/data_quality_audit.py --workers 16` → `/raid/kiro-ai/eval/DQ/`(태스크별 CSV·`DQ_summary.md`·`sheets/` 콘택트시트). 에피소드 통계 + DTW 메도이드 거리 + 태스크별 백분위 플래그. 백분위 규칙은 정해진 비율로 걸리니 **flag_n≥2 와 그룹 전체 신호**를 본다. timestamp 는 합성(frame_index/30)이라 실제 Hz 는 못 잰다 — 초 환산은 HZ=21.

