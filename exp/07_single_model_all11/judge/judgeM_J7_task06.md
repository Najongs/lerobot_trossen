# J7_task06 — base_step_mae

- **single** 0.0413 (파일 4개) — t6_task06ho_zero_007500 0.0394, t6_task06ho_zero_010000 0.0354, t6_task06ho_zero_s2_007500 0.0457, t6_task06ho_zero_s2_010000 0.0446
- **hot** 0.0314 (파일 6개) — t7_loco4_hot_s2_task06ho_020000 0.0302, t7_loco4_hot_s2_task06ho_025000 0.0339, t7_loco4_hot_s2_task06ho_030000 0.0303, t7_loco4_hot_task06ho_020000 0.0324, t7_loco4_hot_task06ho_025000 0.0314, t7_loco4_hot_task06ho_030000 0.0300
- **nohot** 0.0344 (파일 6개) — t7_loco4_nohot_s2_task06ho_020000 0.0324, t7_loco4_nohot_s2_task06ho_025000 0.0316, t7_loco4_nohot_s2_task06ho_030000 0.0315, t7_loco4_nohot_task06ho_020000 0.0382, t7_loco4_nohot_task06ho_025000 0.0368, t7_loco4_nohot_task06ho_030000 0.0362

바닥 (같은 40 에피소드): 평균 프로파일 **0.0635** · 정지 0.0680

- single: 바닥 대비 -35.0%
- hot: 바닥 대비 -50.6%
- nohot: 바닥 대비 -45.8%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
single − hot    +0.0099 [+0.0086, +0.0114]  hot 가 낫다
single − nohot  +0.0068 [+0.0055, +0.0084]  문턱 미만 — 판정 안 함
   hot − nohot  -0.0031 [-0.0040, -0.0022]  문턱 미만 — 판정 안 함
```
