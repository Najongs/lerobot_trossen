# J8n_task09 — base_step_mae

- **all11nohot** 0.0029 (파일 3개) — t8_all11_nohot_task09ho_060000 0.0030, t8_all11_nohot_task09ho_070000 0.0029, t8_all11_nohot_task09ho_080000 0.0027
- **all11hot** 0.0030 (파일 3개) — t8_all11_hot_task09ho_060000 0.0032, t8_all11_hot_task09ho_070000 0.0031, t8_all11_hot_task09ho_080000 0.0026

바닥 (같은 40 에피소드): 평균 프로파일 **0.0105** · 정지 0.0023

- all11nohot: 바닥 대비 -72.8%
- all11hot: 바닥 대비 -71.8%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot -0.0001 [-0.0002, -0.0000]  문턱 미만 — 판정 안 함
```
