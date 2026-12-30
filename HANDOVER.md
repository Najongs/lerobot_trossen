# 인수인계 — lerobot_trossen (2026-12-30 KST · 옛 세션 fb429dab)
## 1. 하던 일
트로젠 레포 셋을 하나로 합쳤다(소유자 12-30 레포 정리). 예: 옛 `trossen-ai-simulation/scripts/launch_solo_all.sh` 는 이제 `sim/scripts/launch_solo_all.sh` 이고, 안의 `cd` 도 새 자리를 가리킨다. 폴더와 환경의 짝은 `README.md` 「폴더와 환경」, 분기는 `BRANCH.md`.

| 폴더 | 환경 |
|---|---|
| 뿌리 · `base_arrival/` | 뿌리 `.venv` (lerobot 0.4.4 · torch 2.10) |
| `sim/` | `sim/.venv` → 옛 폴더 `trossen-ai-simulation/.venv` 로 가는 링크 (lerobot 0.4.1 · torch 2.7 · mujoco) |
## 2. 다음 한 걸음
없음(대기). 소유자가 디벨롭 후보 셋 중 하나를 고르시면 `docs/DEVELOP_2026-12-30.md` 2절 그 후보의 「첫 걸음」부터. 지도에서 가설이 오면 `docs/ops_review_20261223.md` 2절 표로 모델 자리를 확인하고 3절 1번부터.
## 3. 도는 것
없음.
## 4. 감시와 기다림
없음.
## 5. 소유자 말
- 12-30 「공개로 지금 당장은 나가도 상관없음. 일단 합치고 마지막에 변경해도 됨.」 — 합쳐서 소유자가 직접 올리셨다. 비공개 전환은 정비 끝에 소유자 손.
- 12-22 「68 a  리치 몫 풀고 진행해」 — 주간 디벨롭 검토를 돌리기로 함.
- 12-22 다른 사람이 지운 데이터셋은 「나 말고 다른 사람이 지움 일단 냅둬.」 — 더 조회 · 조치하지 않는다.
- 11-11 「일단 대기하고 …」 — 그대로 대기.
## 6. 열린 것
- 소유자: 레포 비공개 전환 · 학습 런처 허용 규칙(지금은 옛 경로 `cd …/trossen-ai-simulation && scripts/launch_…` 에만 걸려 있어 `sim/` 에서 치면 막힐 수 있다) · 레포 `CLAUDE.md` 의 「학습 정본은 private 레포」 줄이 낡음.
- 디벨롭 후보 고르기는 비서 아침 글에서. 다시 열 때 정할 것은 `STATUS.md` 「열린 결정」.
## 7. 건드리면 안 되는 것
- 옛 폴더 `/home/kiro-ai/NAJY/trossen-ai-simulation` — `sim/.venv` · `sim/data` 가 그리로 가는 링크다. 지우면 `sim/` 이 안 돌고, 링크 없이 `uv run` 을 치면 17G 를 새로 깔아 디스크가 찬다. 안 올린 `configs/datasets/foundation_turn2.json` 도 거기에만 있다.
- DGX_1 `/raid/kiro-ai/eval/models/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000` — 1단계 기준선 모델. 허브와 학습 폴더에는 없다. `/raid/kiro-ai/eval/real/` 의 실기 회차 데이터셋도 허브 사본이 없다.
## 8. 글에 없는 것
- 이동형 시뮬 환경(`MobileAiTransferCube-v0`)은 옛 폴더에서도 똑같이 실패한다(keyframe qpos 33 대 40) — 합치기 탓이 아니다. 고정형은 돈다.
- `sim/` 에서는 `export UV_NO_SYNC=1` 을 먼저 친다. 환경 안의 시뮬 패키지는 옛 폴더 코드를 가리켜서, `sim/packages/` 를 고쳤으면 `PYTHONPATH` 가 필요하다(`README.md`).
- 합친 뒤 학습은 띄워 보지 않았다 — 런처가 부르는 파일이 다 있는 것까지만 봤다.
- 다른 서버는 폴더를 안 바꿨다. 옛 이력은 `git log bf8d90d`(시뮬) · `git log 80c0687`(도착 판정).
- 실기 회차 데이터셋의 행동 칸은 보낸 명령이 아니라 정책 출력이고, 베이스 실측 칸은 없다(상태 14칸은 팔뿐).
- 시연 파일의 30 Hz 표시는 그대로 쓰면 회전량이 57°로 나온다 — 21 Hz 로 봐야 82°다.
- 10-20 회차의 `basevel.csv` 는 DGX_1 에서 못 찾았다. 10-29 것만 `base_arrival` 레포에 있다.
- HF 캐시에 폴더가 있다고 가중치가 있는 것은 아니다.
## 9. 읽을 곳
`STATUS.md` → `README.md` 「폴더와 환경」 → `BRANCH.md` → `docs/DEVELOP_2026-12-30.md` → `docs/ops_review_20261223.md` → `docs/teacher_data_t01_1111.md`.
