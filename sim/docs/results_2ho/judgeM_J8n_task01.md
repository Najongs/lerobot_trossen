# J8n_task01 — base_step_mae

- **all11nohot** 0.0425 (파일 3개) — t8_all11_nohot_task01ho_060000 0.0429, t8_all11_nohot_task01ho_070000 0.0462, t8_all11_nohot_task01ho_080000 0.0386
- **all11hot** 0.0398 (파일 3개) — t8_all11_hot_task01ho_060000 0.0381, t8_all11_hot_task01ho_070000 0.0434, t8_all11_hot_task01ho_080000 0.0380
- **loco4** 0.0448 (파일 6개) — t7_loco4_hot_s2_task01ho_020000 0.0483, t7_loco4_hot_s2_task01ho_025000 0.0488, t7_loco4_hot_s2_task01ho_030000 0.0423, t7_loco4_hot_task01ho_020000 0.0427, t7_loco4_hot_task01ho_025000 0.0413, t7_loco4_hot_task01ho_030000 0.0455

바닥 (같은 20 에피소드): 평균 프로파일 **0.0540** · 정지 0.1817

- all11nohot: 바닥 대비 -21.3%
- all11hot: 바닥 대비 -26.2%
- loco4: 바닥 대비 -17.0%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot +0.0027 [+0.0009, +0.0045]  문턱 미만 — 판정 안 함
all11nohot − loco4  -0.0023 [-0.0050, +0.0004]  문턱 미만 — 판정 안 함
all11hot − loco4  -0.0050 [-0.0078, -0.0021]  문턱 미만 — 판정 안 함
```
