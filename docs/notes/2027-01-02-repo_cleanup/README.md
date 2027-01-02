# 레포 정리 (2027-01-02)

소유자 회의(2026-12-31) 말: 「outputs도 정리할건 정리하고 전체적으로 각자 레포 정리하는 게 필요해보임. 너무 작업을 많이해서 난잡함.」 · 「아래 세 줄까지 줄이자」
걸음은 넷입니다 — ① 지우기 ② 폴더 이름 맞추기 ③ 옛 글 옮기기 ④ 옛 실험 기록 옮기기.

## ① 지우기

후보 1,449개를 하나씩 갈랐습니다: **지움 14개 · 남김 1,435개** — 줄마다의 판정과 까닭은 [`candidates.tsv`](candidates.tsv) 에 있습니다(경로는 옮기기 전 이름).

| 지운 것 | 개수 | 까닭 |
|---|---:|---|
| `base_arrival` 논문 그림의 고르지 않은 후보 | 10 | `base_arrival/scripts/fig_final.py` 를 사본에서 돌려 다시 그려지는 것을 확인했습니다. 내용은 같고 글자 자리만 몇 화소 다릅니다. 고른 두 장과 캡션 없는 판 두 장은 남겼습니다 |
| `sim/assets/archive` 의 `export.log` | 2 | 설계 도구의 내보내기 기록 |
| `sim/MUJOCO_LOG.TXT` | 1 | 시뮬레이터가 저절로 쓰는 경고 기록 — 다시 안 올라가게 `sim/.gitignore` 에 넣었습니다 |
| `sim/docs/images/training_screenshot.png` | 1 | 부르는 글이 없는 2월 터미널 화면 |

| 남긴 것 | 까닭 |
|---|---|
| 실기 · 오프라인 평가 기록 1,053개 | 결과 글의 근거이고 로봇 회차는 다시 못 만듭니다 |
| 학습 판정표 55개(`results_2ho`) | 볼트의 근거 글이 이름으로 부릅니다 |
| `sim/assets/archive/` 모형 40개(0.3 MB) | 손으로 만든 실험실 모형이라 다시 못 만듭니다 |
| `sim/.github/` | 조직 레포에서 온 틀 — 지우면 그쪽에 넘길 때 차이에 섞입니다 |
| 코드와 딸린 글 206개 | 「먼저 볼 것」이 아니어서 낱낱이 열어 보지는 않았습니다 |

깃 밖에서 지운 것:
- 병합이 끝난 작업 폴더 `fix-ens-manifest` · `apmap` — main 에 없는 커밋 0, 고친 것 0, 쥔 프로세스 0 을 보고 걷었습니다.
- 병합이 끝난 로컬 가지 여섯(끝 커밋): `apmap-status` `03f11d3` · `feat/env-stage-token` `b13cd67` · `feature/chain-runner` `a80b75c` · `fix/chain-codex` `6376205` · `fix/reset-loop-hz` `5253da1` · `worktree-fix-ens-manifest` `0a1ccc0`.
- 캐시(`__pycache__` · `.ruff_cache` · `.pytest_cache`)와 깨진 영상 `sim/episode_0_grid.mp4`(258바이트). 환경 `.venv` · `sim/.venv` 와 `sim/data` 는 그대로입니다.

지운 추적 파일은 커밋 이력에 남아 있어, 받아 오는 크기는 줄지 않고 보이는 목록만 가벼워집니다.

## ② 폴더 이름 맞추기

뿌리 폴더 여섯 가운데 이름을 바꿀 것은 없었고, 사전에 없는 둘(`sim/` · `base_arrival/`)과 `packages/` 는 뿌리 `README.md` 의 「폴더와 환경」 표에 뜻이 있습니다.

| 폴더 | 판정 | 까닭 |
|---|---|---|
| `scripts/` · `docs/` · `configs/` | 그대로 | 사전 이름이거나 흔한 이름입니다 |
| `packages/` | 그대로 | 로봇 플러그인 묶음 — `pyproject.toml` 이 이 이름으로 읽습니다 |
| `sim/` | 그대로 | 다른 레포의 학습이 `sim/.venv` 를 쓰고 있고, 학습 런처 허용 규칙이 `sim/scripts/launch_` 로 적혀 있습니다 |
| `base_arrival/` | 그대로 | 환경이 따로 없는 도착 판정 묶음 — 시험과 `run.sh` 가 제 자리를 기준으로 돕니다 |
| `exp/` | 새로 만듦 | 실험 기록 자리(④) |

## ③ · ④ 옮김 표

옛 자리 → 새 자리는 [`moves.tsv`](moves.tsv) 한 장에 있습니다(118줄 · 파일 1,015개, 글마다 레포와 볼트가 적은 줄 수 포함). 옮기기 직전 커밋의 꼬리표는 `before-repo-tidy-moves` 입니다.

- ③ 계속 고쳐 쓰는 글 8개만 `docs/` 바로 아래에 남았고, 그날 쓴 기록은 `docs/notes/` 로 갔습니다. 차례는 [`docs/README.md`](../../README.md) 입니다.
- ④ 실기 11회분과 학습 · 비교 실험이 `exp/01` ~ `exp/19` 로 갔고 목록은 [`EXPERIMENTS.md`](../../../EXPERIMENTS.md) 입니다. 옛 실험에는 사전 등록 글이 따로 없어, 폴더마다 무엇이 그 몫을 했는지만 적었습니다.
- 학습 실험의 기록 원문 `sim/docs/mobile_base_investigation.md` 는 쪼개지 않았습니다. 볼트와 다른 글이 절 번호로 부르고, 한 글 안에서 앞 판정을 뒤 절이 고치기 때문입니다.
- 도착 판정의 회차 원본 `base_arrival/data/eval_logs_1029_pc1/` 은 그 폴더의 스크립트가 읽는 자료라 제자리에 두었습니다.

일부러 옛 이름을 남긴 곳:
- 기록 파일(로그 · 표 · `json`) 안의 경로 — 그때 찍힌 그대로가 증거입니다.
- 학습 런처 `sim/scripts/launch_*.sh` 의 주석 — 허용 규칙이 걸린 파일이라 건드리지 않았습니다.
- `sim/.github/CONTRIBUTING.md` 의 링크 하나(`../01_git-github/pr-code-review.md`) — 조직 틀에 처음부터 없던 글입니다.

확인한 것:
- 마크다운 링크 가운데 깨진 것은 위의 조직 틀 하나뿐입니다.
- 그림 스크립트 셋을 사본에서 돌렸습니다 — `fig_final.py` · `fig_overlay.py` 는 끝까지, `fig_paper.py` 는 그림 7 의 글씨 점검에서 멈춥니다. 옮기기 전 판도 같은 자리에서 멈춥니다.
- `scripts/eval_najy_post.sh` 는 이제 회차 요약을 `exp/<번호>_eval_najy_<연월일>/logs/` 에 둡니다. 폴더를 고르는 부분만 따로 돌려 봤고, 로봇 PC 에서 통째로 돌려 보지는 않았습니다.

## 서버 `/raid` 의 옛 산출물 — 모델 여덟은 지움, 나머지는 남김

소유자가 01-02 물음 264 에 「a」로 답하셨습니다. 모델 여덟(7.6G)을 지웠고, 모두 허깅페이스에 사본이 있습니다. 지우기 직전에 학습 이어하기 파일(`training_state`)까지 파일마다 크기와 해시를 견주었습니다(92개 모두 같음).

| 지운 폴더 (`sim/outputs/`) | 허깅페이스 사본 (`kiroaiseoul/`) | 공개 |
|---|---|---|
| `pickup_tubes_kiro` | `pickup_tubes_kiro_60k` | 공개(8월부터) |
| `pickup_tubes_kiro_aug` | `pickup_tubes_kiro_60k_aug` | 공개(8월부터) |
| `task01_move_to_tube_rack_kiro` | `task01_move_to_tube_rack_kiro_60k` | 공개(8월부터) |
| `tube_disposal_smolvla_kiro2` | `tube_disposal_smolvla_kiro_60k` | 공개(8월부터) |
| `pickup_tubes_smolvla_kiro` | `pickup_tubes_smolvla_kiro_30k` | 비공개(01-02 올림) |
| `takeout_and_put_beaker_smolvla_kiro` | `takeout_and_put_beaker_smolvla_kiro_30k` | 비공개(01-02 올림) |
| `tube_disposal_smolvla_kiro` | `tube_disposal_smolvla_kiro_30k` | 비공개(01-02 올림) |
| `takeout_x_task8_act_5050` | `takeout_x_task8_act_5050_60k` | 비공개(01-02 올림) |

사본은 옛 `checkpoints/last/` 아래와 같은 꼴입니다. `sim/implemention_code.sh` 231 · 260줄의 예시 명령이 부르던 `outputs/pickup_tubes_smolvla_kiro/…` 는 이제 없으니, 다시 돌리려면 먼저 받습니다.

아래는 물을 때의 표입니다. ㉠ · ㉡ 은 지웠고, ㉢ ~ ㉥ 은 답에 들어 있지 않아 모두 남겼습니다.

| 무엇 | 크기 | 확인한 것 | 추천 |
|---|---|---|---|
| ㉠ 학습 모델 넷 — `outputs/` 의 `pickup_tubes_kiro` · `pickup_tubes_kiro_aug` · `task01_move_to_tube_rack_kiro` · `tube_disposal_smolvla_kiro2` | 3.1G | 허브의 같은 이름 `…_60k` 모델과 해시가 같음 | 서버 것을 지움 |
| ㉡ 학습 모델 넷 — `pickup_tubes_smolvla_kiro` · `takeout_and_put_beaker_smolvla_kiro` · `tube_disposal_smolvla_kiro` · `takeout_x_task8_act_5050` | 4.5G | 허브에 사본 없음, 볼트가 이름으로 부름 | 허브에 비공개로 올려 견준 뒤 지움 |
| ㉢ 9월 낱개 기록 40개(`train_foundation*.log` · `convert*` · `hunt*` · `outlier*` 등, 09-04 ~ 09-27) | 30M | 이 프로젝트 것 — 로그와 목록 속 경로 · 데이터 이름이 `trossen-ai-simulation` 과 이 로봇 데이터이고, 이름 단서가 없는 몇은 같은 날 같은 변환 · 학습 작업의 도우미 [추정]. 사본 없음 | 소유자 답대로 |
| ㉣ 폴더 다섯 — `hf_experts`(1.6G) · `hf_experts_041`(10-08) · `lerobot_probe`(10-14) · `_orphan_videos` · `_stale_backup`(09-04) | 3.1G | 앞의 셋은 이 프로젝트의 단계별 모델과 데이터 점검. `_stale_backup` 은 9 · 10단계 데이터의 옛 판, `_orphan_videos` 는 `cupstack` 영상으로 사본이 있는지 모름 | 소유자 답대로 |
| ㉤ `data_gist`(17G) · `/raid/kiro-ai/eval/` | — | 허브에 없고 학습 목록과 기준선 모델이 씀 | 남김 |
| ㉥ `stage_classifier`(600M, 10-25 ~ 11-01) · `robotpc-handoff`(9.8M, 12-07) | 0.6G | 앞은 `configs/chain_all11_*.yaml` 이 부르는 단계 판별 모델, 뒤는 12-07 로봇 녹화 한 회차로 사본이 있는지 모름 | 남김 |
