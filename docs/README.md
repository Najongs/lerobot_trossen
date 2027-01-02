# 글 차례

계속 고쳐 쓰는 글은 `docs/` 바로 아래(이름에 날짜 없음), 그날 쓴 기록은 `docs/notes/<날짜>-<이름>.md` 에 둡니다. 실험 기록은 [`EXPERIMENTS.md`](../EXPERIMENTS.md) 에서 찾습니다.
옛 이름으로 찾을 때는 [옮김 표](notes/2027-01-02-repo_cleanup/moves.tsv)를 봅니다(2027-01-02 에 옮겼습니다).

## 계속 고쳐 쓰는 글

| 글 | 무엇 |
|---|---|
| [`najy_overview.md`](najy_overview.md) | 전체 현황 한 장 — 학습 결론 · 실기 현황 · 무엇이 어디 있나 |
| [`eval_najy.md`](eval_najy.md) | 실기 순서표와 명령(정본) |
| [`eval_najy_session_guide.md`](eval_najy_session_guide.md) | 실기 회차를 세션이 진행하는 법 — 역할 · 기록 꼴 |
| [`eval_real_list.md`](eval_real_list.md) | 학습한 모델의 실기 목록 한 표 |
| [`eval_scoreboard.md`](eval_scoreboard.md) | 태스크마다의 실기 성공률 누적표 |
| [`act_checkpoints_najy.md`](act_checkpoints_najy.md) | 다단계 ACT 모델이 무엇을 받아 도는가 |
| [`data_layout_traps.md`](data_layout_traps.md) | 차원은 맞는데 뜻이 틀린 데이터 함정 |
| [`offline_eval_findings_act.md`](offline_eval_findings_act.md) | 로봇 없이 잰 판정 요약 — 확정 · 보류 · 철회 |

## 그날 쓴 기록

| 날짜 | 글 | 무엇 |
|---|---|---|
| 2026-10-06 | [`handoff_najy.md`](notes/2026-10-06-handoff_najy.md) | DGX_1 에서 이 레포를 열 때의 인수인계 |
| 2026-10-08 | [`eval_queue.md`](notes/2026-10-08-eval_queue.md) | 10-08 실기 순서 |
| 2026-10-08 | [`najy_plan.md`](notes/2026-10-08-najy_plan.md) | 흔들린 시작에서 70% 를 내려는 계획 |
| 2026-10-09 | [`handoff_najy.md`](notes/2026-10-09-handoff_najy.md) | 다단계 ACT 인계 — 목표 · 확정 교훈 · 후보 모델 |
| 2026-10-09 | [`model_selection.md`](notes/2026-10-09-model_selection.md) | ACT 냐 SmolVLA 냐 — 같은 조건으로 맞대는 설계 |
| 2026-10-14 | [`model_selection.md`](notes/2026-10-14-model_selection.md) | 실기 세 날 뒤의 모델 선정안 |
| 2026-10-14 | [`najy_attempts_insights.md`](notes/2026-10-14-najy_attempts_insights.md) | 그때까지의 시도 · 성과 · 얻은 것 |
| 2026-10-21 | [`recording_t01_add.md`](notes/2026-10-21-recording_t01_add.md) | 1단계 추가 녹화 순서 |
| 2026-11-10 | [`najy_synthesis.md`](notes/2026-11-10-najy_synthesis.md) | 지금까지 한 것 종합과 다음 방향 |
| 2026-11-11 | [`goal_direction.md`](notes/2026-11-11-goal_direction.md) | 이 연구로 끝에 무엇을 보일까 |
| 2026-11-11 | [`paper_plan.md`](notes/2026-11-11-paper_plan.md) | 논문 계획(보류) |
| 2026-11-11 | [`research_status_plan.md`](notes/2026-11-11-research_status_plan.md) | 연구 진행 현황과 계획 |
| 2026-11-11 | [`teacher_data_t01.md`](notes/2026-11-11-teacher_data_t01.md) | 도착 보정기를 선생으로 쓰는 수집 순서(보류) |
| 2026-12-23 | [`ops_review/`](notes/2026-12-23-ops_review/README.md) | 운영 · 시스템 점검과 다시 열 때의 차례 |
| 2026-12-30 | [`develop/`](notes/2026-12-30-develop/README.md) | 주간 디벨롭 — 다음 후보 셋 |
| 2027-01-02 | [`repo_cleanup/`](notes/2027-01-02-repo_cleanup/README.md) | 레포 정리 기록과 옛 이름 → 새 자리 표 |

## 학습 · 시뮬레이션 글 (`sim/docs/`)

| 글 | 무엇 |
|---|---|
| [`loop_board.md`](../sim/docs/loop_board.md) | 학습 런 종합 표와 큐(정본) |
| [`mobile_base_investigation.md`](../sim/docs/mobile_base_investigation.md) | 베이스 조사 — 학습 실험의 기록 원문 |
| [`multi_server_setup.md`](../sim/docs/multi_server_setup.md) | 여러 서버에서 나눠 학습하기 |
| [`real_robot_eval.md`](../sim/docs/real_robot_eval.md) | 학습 쪽에서 본 실기 평가 안내 |
| [`foundation_dataset_manifest.md`](../sim/docs/foundation_dataset_manifest.md) | 학습 데이터 52개의 구성 |
| [`corpus_distribution_audit.md`](../sim/docs/corpus_distribution_audit.md) | 그 데이터의 분포 · 단위 점검 |
| [`trossen_16d_public_datasets.md`](../sim/docs/trossen_16d_public_datasets.md) | 같은 로봇의 공개 데이터 목록 |
| [`action_observation_dim.md`](../sim/docs/action_observation_dim.md) | 동작 · 관측 차원 |
| [`policy_pipeline_workflow.md`](../sim/docs/policy_pipeline_workflow.md) | 수집에서 평가까지의 흐름 |
| [`training_evaluation_workflow.md`](../sim/docs/training_evaluation_workflow.md) | 학습 · 평가 안내 |
| [`act_training_eval_troubleshooting.md`](../sim/docs/act_training_eval_troubleshooting.md) | 고정형 로봇 ACT 학습 · 평가 막힌 곳 |
| [`dataset_recording_troubleshooting.md`](../sim/docs/dataset_recording_troubleshooting.md) | 녹화 · 보기 막힌 곳 |
| [`lerobot_huggingface_guide.md`](../sim/docs/lerobot_huggingface_guide.md) | LeRobot 과 허브 쓰는 법 |
| [`isaac_sim_integration.md`](../sim/docs/isaac_sim_integration.md) | Isaac Sim 붙이기 |
| [`sim_teleop_strategy.md`](../sim/docs/sim_teleop_strategy.md) | 시뮬레이션 원격 조작을 어디에 쓰나 |
| [`teleop_performance_tuning.md`](../sim/docs/teleop_performance_tuning.md) | 원격 조작 속도 높이기 |
| [`camera-rendering-troubleshooting.md`](../sim/docs/camera-rendering-troubleshooting.md) | 카메라 화면 막힌 곳 |
| [`archive/project_status.md`](../sim/docs/archive/project_status.md) | 옛 것 — 4월의 시뮬레이션 현황 |
| [`archive/repo_integration_plan.md`](../sim/docs/archive/repo_integration_plan.md) | 옛 것 — 레포 합치기 구상 |
| [`archive/vendor_repo_refactoring_notes.md`](../sim/docs/archive/vendor_repo_refactoring_notes.md) | 옛 것 — 공식 레포에서 배울 점 |

## 도착 판정 논문 글 (`base_arrival/docs/`)

| 글 | 무엇 |
|---|---|
| [`abstract_ko.md`](../base_arrival/docs/abstract_ko.md) | 초록(한국어) |
| [`abstract_en.md`](../base_arrival/docs/abstract_en.md) | 초록(영어) |
| [`poster_ko.md`](../base_arrival/docs/poster_ko.md) | 포스터 본문 |
| [`notes/2026-10-29-handoff_pc1.md`](../base_arrival/docs/notes/2026-10-29-handoff_pc1.md) | 10-29 로봇 PC 인수인계 |
