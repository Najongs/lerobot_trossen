# JSV_task03 — base_step_mae

- **smolvla** 0.0602 (파일 3개) — sv_loco4_task03ho_020000 0.0631, sv_loco4_task03ho_025000 0.0580, sv_loco4_task03ho_030000 0.0594
- **act_hot** 0.0518 (파일 6개) — t7_loco4_hot_s2_task03ho_020000 0.0539, t7_loco4_hot_s2_task03ho_025000 0.0513, t7_loco4_hot_s2_task03ho_030000 0.0503, t7_loco4_hot_task03ho_020000 0.0565, t7_loco4_hot_task03ho_025000 0.0473, t7_loco4_hot_task03ho_030000 0.0515
- **act_nohot** 0.0506 (파일 6개) — t7_loco4_nohot_s2_task03ho_020000 0.0474, t7_loco4_nohot_s2_task03ho_025000 0.0489, t7_loco4_nohot_s2_task03ho_030000 0.0500, t7_loco4_nohot_task03ho_020000 0.0541, t7_loco4_nohot_task03ho_025000 0.0546, t7_loco4_nohot_task03ho_030000 0.0487

바닥 (같은 24 에피소드): 평균 프로파일 **0.0537** · 정지 0.0778

- smolvla: 바닥 대비 +12.0%
- act_hot: 바닥 대비 -3.6%
- act_nohot: 바닥 대비 -5.8%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla − act_hot +0.0084 [+0.0039, +0.0135]  act_hot 가 낫다
smolvla − act_nohot +0.0096 [+0.0044, +0.0151]  act_nohot 가 낫다
act_hot − act_nohot +0.0012 [-0.0018, +0.0041]  문턱 미만 — 판정 안 함
```
