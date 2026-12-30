# J7c_task01 — base_step_mae

- **single30k** 0.0709 (파일 3개) — t7c_task01_zero30k_task01ho_020000 0.0738, t7c_task01_zero30k_task01ho_025000 0.0694, t7c_task01_zero30k_task01ho_030000 0.0694
- **hot** 0.0448 (파일 6개) — t7_loco4_hot_s2_task01ho_020000 0.0483, t7_loco4_hot_s2_task01ho_025000 0.0488, t7_loco4_hot_s2_task01ho_030000 0.0423, t7_loco4_hot_task01ho_020000 0.0427, t7_loco4_hot_task01ho_025000 0.0413, t7_loco4_hot_task01ho_030000 0.0455

바닥 (같은 20 에피소드): 평균 프로파일 **0.0540** · 정지 0.1817

- single30k: 바닥 대비 +31.2%
- hot: 바닥 대비 -17.0%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
single30k − hot    +0.0261 [+0.0187, +0.0335]  hot 가 낫다
```
