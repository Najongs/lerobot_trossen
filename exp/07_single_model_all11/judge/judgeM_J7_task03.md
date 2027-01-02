# J7_task03 — base_step_mae

- **single** 0.0607 (파일 4개) — task03ho_zero_010000 0.0608, task03ho_zero_020000 0.0573, task03ho_zero_s2_010000 0.0634, task03ho_zero_s2_020000 0.0614
- **hot** 0.0518 (파일 6개) — t7_loco4_hot_s2_task03ho_020000 0.0539, t7_loco4_hot_s2_task03ho_025000 0.0513, t7_loco4_hot_s2_task03ho_030000 0.0503, t7_loco4_hot_task03ho_020000 0.0565, t7_loco4_hot_task03ho_025000 0.0473, t7_loco4_hot_task03ho_030000 0.0515
- **nohot** 0.0506 (파일 6개) — t7_loco4_nohot_s2_task03ho_020000 0.0474, t7_loco4_nohot_s2_task03ho_025000 0.0489, t7_loco4_nohot_s2_task03ho_030000 0.0500, t7_loco4_nohot_task03ho_020000 0.0541, t7_loco4_nohot_task03ho_025000 0.0546, t7_loco4_nohot_task03ho_030000 0.0487

바닥 (같은 24 에피소드): 평균 프로파일 **0.0537** · 정지 0.0778

- single: 바닥 대비 +13.1%
- hot: 바닥 대비 -3.6%
- nohot: 바닥 대비 -5.8%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
single − hot    +0.0089 [+0.0051, +0.0128]  hot 가 낫다
single − nohot  +0.0101 [+0.0058, +0.0150]  nohot 가 낫다
   hot − nohot  +0.0012 [-0.0018, +0.0041]  문턱 미만 — 판정 안 함
```
