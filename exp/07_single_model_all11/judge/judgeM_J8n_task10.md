# J8n_task10 — base_step_mae

- **all11nohot** 0.0638 (파일 3개) — t8_all11_nohot_task10ho_060000 0.0612, t8_all11_nohot_task10ho_070000 0.0656, t8_all11_nohot_task10ho_080000 0.0646
- **all11hot** 0.0671 (파일 3개) — t8_all11_hot_task10ho_060000 0.0740, t8_all11_hot_task10ho_070000 0.0623, t8_all11_hot_task10ho_080000 0.0648
- **loco4** 0.0645 (파일 6개) — t7_loco4_hot_s2_task10ho_020000 0.0610, t7_loco4_hot_s2_task10ho_025000 0.0672, t7_loco4_hot_s2_task10ho_030000 0.0637, t7_loco4_hot_task10ho_020000 0.0644, t7_loco4_hot_task10ho_025000 0.0702, t7_loco4_hot_task10ho_030000 0.0606

바닥 (같은 21 에피소드): 평균 프로파일 **0.1346** · 정지 0.1404

- all11nohot: 바닥 대비 -52.6%
- all11hot: 바닥 대비 -50.2%
- loco4: 바닥 대비 -52.1%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot -0.0033 [-0.0061, -0.0003]  문턱 미만 — 판정 안 함
all11nohot − loco4  -0.0007 [-0.0039, +0.0020]  문턱 미만 — 판정 안 함
all11hot − loco4  +0.0025 [-0.0004, +0.0055]  문턱 미만 — 판정 안 함
```
