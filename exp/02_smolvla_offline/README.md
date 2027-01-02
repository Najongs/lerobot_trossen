# SmolVLA 추론 설정을 로봇 없이 비교 (2026-09-22)

- 무엇으로: SmolVLA · 녹화 에피소드 재생과 폐루프 근사 (`scripts/offline_eval/`)
- 한 줄 결론: 추론 설정으로 얻을 것은 작습니다 — 같은 task06 에피소드에서 ACT 의 팔 오차가 SmolVLA 의 3분의 1이라, 성공률을 크게 올리려면 과제 전용 추가 학습이 필요합니다.
- 상태: 끝
- 자리: 결과 글 [`RESULT.md`](RESULT.md) · 회차 기록 `logs/`
- 권장 설정은 `commit=30, fade=5, K=4`
- 사전 등록: 없음
