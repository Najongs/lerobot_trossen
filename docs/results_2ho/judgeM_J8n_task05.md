# J8n_task05 — base_step_mae

- **all11nohot** 0.0034 (파일 3개) — t8_all11_nohot_task05ho_060000 0.0035, t8_all11_nohot_task05ho_070000 0.0033, t8_all11_nohot_task05ho_080000 0.0034
- **all11hot** 0.0039 (파일 3개) — t8_all11_hot_task05ho_060000 0.0040, t8_all11_hot_task05ho_070000 0.0033, t8_all11_hot_task05ho_080000 0.0043

바닥 (같은 15 에피소드): 평균 프로파일 **0.0035** · 정지 0.0030

- all11nohot: 바닥 대비 -2.5%
- all11hot: 바닥 대비 +11.3%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot -0.0005 [-0.0011, +0.0000]  문턱 미만 — 판정 안 함
```
