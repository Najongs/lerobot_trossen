# 도착 뒤 랙을 보고 방향 바로잡기 (2026-10-29)

- 무엇으로: task01 전용 모델(#76) + 랙 깊이로 재는 회전 보정(`base_arrival/`) · 21회 · Trossen PC1
- 한 줄 결론: 정책 끝의 방향 오차 평균 5.80° 가 보정 뒤 0.55° 로 줄었고 21회 중 20회가 1° 안입니다. 보정에 쓴 같은 카메라로 잰 값이라 독립 측정은 아닙니다.
- 상태: 끝
- 자리: 결과 글 [`RESULT.md`](RESULT.md) · 그림 `figs/`
- 회차 원본은 [`base_arrival/data/eval_logs_1029_pc1/`](../../base_arrival/data/eval_logs_1029_pc1/), 그림 그리는 스크립트는 `base_arrival/scripts/fig_*.py`
- 사전 등록: 없음
