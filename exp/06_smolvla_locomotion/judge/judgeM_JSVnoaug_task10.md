# JSVnoaug_task10 — base_step_mae

- **smolvla** 0.0828 (파일 3개) — sv_loco4_noaug_task10ho_020000 0.0846, sv_loco4_noaug_task10ho_025000 0.0807, sv_loco4_noaug_task10ho_030000 0.0831
- **act_hot** 0.0645 (파일 6개) — t7_loco4_hot_s2_task10ho_020000 0.0610, t7_loco4_hot_s2_task10ho_025000 0.0672, t7_loco4_hot_s2_task10ho_030000 0.0637, t7_loco4_hot_task10ho_020000 0.0644, t7_loco4_hot_task10ho_025000 0.0702, t7_loco4_hot_task10ho_030000 0.0606
- **act_nohot** 0.0691 (파일 6개) — t7_loco4_nohot_s2_task10ho_020000 0.0593, t7_loco4_nohot_s2_task10ho_025000 0.0695, t7_loco4_nohot_s2_task10ho_030000 0.0610, t7_loco4_nohot_task10ho_020000 0.0742, t7_loco4_nohot_task10ho_025000 0.0720, t7_loco4_nohot_task10ho_030000 0.0785

바닥 (같은 21 에피소드): 평균 프로파일 **0.1346** · 정지 0.1404

- smolvla: 바닥 대비 -38.5%
- act_hot: 바닥 대비 -52.1%
- act_nohot: 바닥 대비 -48.7%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla − act_hot +0.0183 [+0.0127, +0.0244]  act_hot 가 낫다
smolvla − act_nohot +0.0137 [+0.0081, +0.0195]  act_nohot 가 낫다
act_hot − act_nohot -0.0046 [-0.0072, -0.0019]  문턱 미만 — 판정 안 함
```
