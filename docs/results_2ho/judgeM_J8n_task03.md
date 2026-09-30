# J8n_task03 — base_step_mae

- **all11nohot** 0.0422 (파일 3개) — t8_all11_nohot_task03ho_060000 0.0426, t8_all11_nohot_task03ho_070000 0.0421, t8_all11_nohot_task03ho_080000 0.0419
- **all11hot** 0.0494 (파일 3개) — t8_all11_hot_task03ho_060000 0.0537, t8_all11_hot_task03ho_070000 0.0465, t8_all11_hot_task03ho_080000 0.0480
- **loco4** 0.0518 (파일 6개) — t7_loco4_hot_s2_task03ho_020000 0.0539, t7_loco4_hot_s2_task03ho_025000 0.0513, t7_loco4_hot_s2_task03ho_030000 0.0503, t7_loco4_hot_task03ho_020000 0.0565, t7_loco4_hot_task03ho_025000 0.0473, t7_loco4_hot_task03ho_030000 0.0515

바닥 (같은 24 에피소드): 평균 프로파일 **0.0537** · 정지 0.0778

- all11nohot: 바닥 대비 -21.5%
- all11hot: 바닥 대비 -8.0%
- loco4: 바닥 대비 -3.6%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot -0.0072 [-0.0110, -0.0033]  all11nohot 가 낫다
all11nohot − loco4  -0.0096 [-0.0153, -0.0042]  all11nohot 가 낫다
all11hot − loco4  -0.0024 [-0.0064, +0.0013]  문턱 미만 — 판정 안 함
```
