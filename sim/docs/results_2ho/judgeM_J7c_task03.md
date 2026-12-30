# J7c_task03 — base_step_mae

- **single30k** 0.0583 (파일 3개) — t7c_task03_zero30k_task03ho_020000 0.0569, t7c_task03_zero30k_task03ho_025000 0.0578, t7c_task03_zero30k_task03ho_030000 0.0601
- **hot** 0.0518 (파일 6개) — t7_loco4_hot_s2_task03ho_020000 0.0539, t7_loco4_hot_s2_task03ho_025000 0.0513, t7_loco4_hot_s2_task03ho_030000 0.0503, t7_loco4_hot_task03ho_020000 0.0565, t7_loco4_hot_task03ho_025000 0.0473, t7_loco4_hot_task03ho_030000 0.0515

바닥 (같은 24 에피소드): 평균 프로파일 **0.0537** · 정지 0.0778

- single30k: 바닥 대비 +8.5%
- hot: 바닥 대비 -3.6%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
single30k − hot    +0.0065 [+0.0020, +0.0111]  문턱 미만 — 판정 안 함
```
