# J8n_task06 — base_step_mae

- **all11nohot** 0.0328 (파일 3개) — t8_all11_nohot_task06ho_060000 0.0371, t8_all11_nohot_task06ho_070000 0.0312, t8_all11_nohot_task06ho_080000 0.0300
- **all11hot** 0.0343 (파일 3개) — t8_all11_hot_task06ho_060000 0.0378, t8_all11_hot_task06ho_070000 0.0321, t8_all11_hot_task06ho_080000 0.0330
- **loco4** 0.0314 (파일 6개) — t7_loco4_hot_s2_task06ho_020000 0.0302, t7_loco4_hot_s2_task06ho_025000 0.0339, t7_loco4_hot_s2_task06ho_030000 0.0303, t7_loco4_hot_task06ho_020000 0.0324, t7_loco4_hot_task06ho_025000 0.0314, t7_loco4_hot_task06ho_030000 0.0300

바닥 (같은 40 에피소드): 평균 프로파일 **0.0635** · 정지 0.0680

- all11nohot: 바닥 대비 -48.4%
- all11hot: 바닥 대비 -46.0%
- loco4: 바닥 대비 -50.6%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot -0.0015 [-0.0032, -0.0000]  문턱 미만 — 판정 안 함
all11nohot − loco4  +0.0014 [+0.0003, +0.0025]  문턱 미만 — 판정 안 함
all11hot − loco4  +0.0029 [+0.0015, +0.0046]  문턱 미만 — 판정 안 함
```
