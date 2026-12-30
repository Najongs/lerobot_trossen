# JSVnoaug_task06 — base_step_mae

- **smolvla** 0.0412 (파일 3개) — sv_loco4_noaug_task06ho_020000 0.0419, sv_loco4_noaug_task06ho_025000 0.0414, sv_loco4_noaug_task06ho_030000 0.0404
- **act_hot** 0.0314 (파일 6개) — t7_loco4_hot_s2_task06ho_020000 0.0302, t7_loco4_hot_s2_task06ho_025000 0.0339, t7_loco4_hot_s2_task06ho_030000 0.0303, t7_loco4_hot_task06ho_020000 0.0324, t7_loco4_hot_task06ho_025000 0.0314, t7_loco4_hot_task06ho_030000 0.0300
- **act_nohot** 0.0344 (파일 6개) — t7_loco4_nohot_s2_task06ho_020000 0.0324, t7_loco4_nohot_s2_task06ho_025000 0.0316, t7_loco4_nohot_s2_task06ho_030000 0.0315, t7_loco4_nohot_task06ho_020000 0.0382, t7_loco4_nohot_task06ho_025000 0.0368, t7_loco4_nohot_task06ho_030000 0.0362

바닥 (같은 40 에피소드): 평균 프로파일 **0.0635** · 정지 0.0680

- smolvla: 바닥 대비 -35.1%
- act_hot: 바닥 대비 -50.6%
- act_nohot: 바닥 대비 -45.8%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla − act_hot +0.0098 [+0.0077, +0.0122]  act_hot 가 낫다
smolvla − act_nohot +0.0068 [+0.0045, +0.0093]  문턱 미만 — 판정 안 함
act_hot − act_nohot -0.0031 [-0.0040, -0.0022]  문턱 미만 — 판정 안 함
```
