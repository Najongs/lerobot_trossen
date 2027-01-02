# JSVnoaug_task01 — base_step_mae

- **smolvla** 0.0527 (파일 3개) — sv_loco4_noaug_task01ho_020000 0.0550, sv_loco4_noaug_task01ho_025000 0.0512, sv_loco4_noaug_task01ho_030000 0.0518
- **act_hot** 0.0448 (파일 6개) — t7_loco4_hot_s2_task01ho_020000 0.0483, t7_loco4_hot_s2_task01ho_025000 0.0488, t7_loco4_hot_s2_task01ho_030000 0.0423, t7_loco4_hot_task01ho_020000 0.0427, t7_loco4_hot_task01ho_025000 0.0413, t7_loco4_hot_task01ho_030000 0.0455
- **act_nohot** 0.0488 (파일 6개) — t7_loco4_nohot_s2_task01ho_020000 0.0448, t7_loco4_nohot_s2_task01ho_025000 0.0445, t7_loco4_nohot_s2_task01ho_030000 0.0472, t7_loco4_nohot_task01ho_020000 0.0480, t7_loco4_nohot_task01ho_025000 0.0597, t7_loco4_nohot_task01ho_030000 0.0486

바닥 (같은 20 에피소드): 평균 프로파일 **0.0540** · 정지 0.1817

- smolvla: 바닥 대비 -2.5%
- act_hot: 바닥 대비 -17.0%
- act_nohot: 바닥 대비 -9.6%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla − act_hot +0.0079 [+0.0034, +0.0120]  act_hot 가 낫다
smolvla − act_nohot +0.0039 [-0.0005, +0.0081]  문턱 미만 — 판정 안 함
act_hot − act_nohot -0.0040 [-0.0061, -0.0018]  문턱 미만 — 판정 안 함
```
