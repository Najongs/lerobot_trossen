# J7c_task06 — base_step_mae

- **single30k** 0.0351 (파일 3개) — t7c_task06_zero30k_task06ho_020000 0.0337, t7c_task06_zero30k_task06ho_025000 0.0362, t7c_task06_zero30k_task06ho_030000 0.0353
- **hot** 0.0314 (파일 6개) — t7_loco4_hot_s2_task06ho_020000 0.0302, t7_loco4_hot_s2_task06ho_025000 0.0339, t7_loco4_hot_s2_task06ho_030000 0.0303, t7_loco4_hot_task06ho_020000 0.0324, t7_loco4_hot_task06ho_025000 0.0314, t7_loco4_hot_task06ho_030000 0.0300

바닥 (같은 40 에피소드): 평균 프로파일 **0.0635** · 정지 0.0680

- single30k: 바닥 대비 -44.7%
- hot: 바닥 대비 -50.6%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
single30k − hot    +0.0037 [+0.0021, +0.0054]  문턱 미만 — 판정 안 함
```
