# J8_task01 — base_step_mae

- **all11** 0.0398 (파일 3개) — t8_all11_hot_task01ho_060000 0.0381, t8_all11_hot_task01ho_070000 0.0434, t8_all11_hot_task01ho_080000 0.0380
- **loco4** 0.0448 (파일 6개) — t7_loco4_hot_s2_task01ho_020000 0.0483, t7_loco4_hot_s2_task01ho_025000 0.0488, t7_loco4_hot_s2_task01ho_030000 0.0423, t7_loco4_hot_task01ho_020000 0.0427, t7_loco4_hot_task01ho_025000 0.0413, t7_loco4_hot_task01ho_030000 0.0455

바닥 (같은 20 에피소드): 평균 프로파일 **0.0540** · 정지 0.1817

- all11: 바닥 대비 -26.2%
- loco4: 바닥 대비 -17.0%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
 all11 − loco4  -0.0050 [-0.0078, -0.0021]  문턱 미만 — 판정 안 함
```
