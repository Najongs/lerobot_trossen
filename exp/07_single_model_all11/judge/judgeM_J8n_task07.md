# J8n_task07 — base_step_mae

- **all11nohot** 0.0044 (파일 3개) — t8_all11_nohot_task07ho_060000 0.0043, t8_all11_nohot_task07ho_070000 0.0041, t8_all11_nohot_task07ho_080000 0.0050
- **all11hot** 0.0037 (파일 3개) — t8_all11_hot_task07ho_060000 0.0037, t8_all11_hot_task07ho_070000 0.0037, t8_all11_hot_task07ho_080000 0.0038

바닥 (같은 40 에피소드): 평균 프로파일 **0.0035** · 정지 0.0033

- all11nohot: 바닥 대비 +27.2%
- all11hot: 바닥 대비 +6.2%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot +0.0007 [+0.0005, +0.0010]  문턱 미만 — 판정 안 함
```
