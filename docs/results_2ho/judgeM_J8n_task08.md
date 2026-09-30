# J8n_task08 — base_step_mae

- **all11nohot** 0.0033 (파일 3개) — t8_all11_nohot_task08ho_060000 0.0039, t8_all11_nohot_task08ho_070000 0.0036, t8_all11_nohot_task08ho_080000 0.0024
- **all11hot** 0.0028 (파일 3개) — t8_all11_hot_task08ho_060000 0.0035, t8_all11_hot_task08ho_070000 0.0029, t8_all11_hot_task08ho_080000 0.0020

바닥 (같은 40 에피소드): 평균 프로파일 **0.0018** · 정지 0.0017

- all11nohot: 바닥 대비 +83.8%
- all11hot: 바닥 대비 +56.1%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot +0.0005 [+0.0002, +0.0008]  문턱 미만 — 판정 안 함
```
