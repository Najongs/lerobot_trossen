# J7c_task10 — base_step_mae

- **single30k** 0.0867 (파일 3개) — t7c_task10_zero30k_task10ho_020000 0.0855, t7c_task10_zero30k_task10ho_025000 0.0906, t7c_task10_zero30k_task10ho_030000 0.0840
- **hot** 0.0645 (파일 6개) — t7_loco4_hot_s2_task10ho_020000 0.0610, t7_loco4_hot_s2_task10ho_025000 0.0672, t7_loco4_hot_s2_task10ho_030000 0.0637, t7_loco4_hot_task10ho_020000 0.0644, t7_loco4_hot_task10ho_025000 0.0702, t7_loco4_hot_task10ho_030000 0.0606

바닥 (같은 21 에피소드): 평균 프로파일 **0.1346** · 정지 0.1404

- single30k: 바닥 대비 -35.6%
- hot: 바닥 대비 -52.1%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
single30k − hot    +0.0222 [+0.0177, +0.0263]  hot 가 낫다
```
