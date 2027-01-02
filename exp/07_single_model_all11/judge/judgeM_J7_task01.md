# J7_task01 — base_step_mae

- **single** 0.0611 (파일 8개) — t3_task01ho_zero_007500 0.0688, t3_task01ho_zero_010000 0.0696, t3_task01ho_zero_s2_007500 0.0588, t3_task01ho_zero_s2_010000 0.0588, t3b_task01ho_zero_s3_007500 0.0603, t3b_task01ho_zero_s3_010000 0.0590, t3b_task01ho_zero_s4_007500 0.0617, t3b_task01ho_zero_s4_010000 0.0521
- **hot** 0.0448 (파일 6개) — t7_loco4_hot_s2_task01ho_020000 0.0483, t7_loco4_hot_s2_task01ho_025000 0.0488, t7_loco4_hot_s2_task01ho_030000 0.0423, t7_loco4_hot_task01ho_020000 0.0427, t7_loco4_hot_task01ho_025000 0.0413, t7_loco4_hot_task01ho_030000 0.0455
- **nohot** 0.0488 (파일 6개) — t7_loco4_nohot_s2_task01ho_020000 0.0448, t7_loco4_nohot_s2_task01ho_025000 0.0445, t7_loco4_nohot_s2_task01ho_030000 0.0472, t7_loco4_nohot_task01ho_020000 0.0480, t7_loco4_nohot_task01ho_025000 0.0597, t7_loco4_nohot_task01ho_030000 0.0486

바닥 (같은 20 에피소드): 평균 프로파일 **0.0540** · 정지 0.1817

- single: 바닥 대비 +13.1%
- hot: 바닥 대비 -17.0%
- nohot: 바닥 대비 -9.6%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
single − hot    +0.0163 [+0.0116, +0.0216]  hot 가 낫다
single − nohot  +0.0123 [+0.0078, +0.0173]  nohot 가 낫다
   hot − nohot  -0.0040 [-0.0061, -0.0018]  문턱 미만 — 판정 안 함
```
