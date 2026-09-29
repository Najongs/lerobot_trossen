# J7_task10 — base_step_mae

- **single** 0.0857 (파일 4개) — t6_task10ho_zero_007500 0.0925, t6_task10ho_zero_010000 0.0795, t6_task10ho_zero_s2_007500 0.0904, t6_task10ho_zero_s2_010000 0.0805
- **hot** 0.0645 (파일 6개) — t7_loco4_hot_s2_task10ho_020000 0.0610, t7_loco4_hot_s2_task10ho_025000 0.0672, t7_loco4_hot_s2_task10ho_030000 0.0637, t7_loco4_hot_task10ho_020000 0.0644, t7_loco4_hot_task10ho_025000 0.0702, t7_loco4_hot_task10ho_030000 0.0606
- **nohot** 0.0691 (파일 6개) — t7_loco4_nohot_s2_task10ho_020000 0.0593, t7_loco4_nohot_s2_task10ho_025000 0.0695, t7_loco4_nohot_s2_task10ho_030000 0.0610, t7_loco4_nohot_task10ho_020000 0.0742, t7_loco4_nohot_task10ho_025000 0.0720, t7_loco4_nohot_task10ho_030000 0.0785

바닥 (같은 21 에피소드): 평균 프로파일 **0.1346** · 정지 0.1404

- single: 바닥 대비 -36.3%
- hot: 바닥 대비 -52.1%
- nohot: 바닥 대비 -48.7%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
single − hot    +0.0212 [+0.0171, +0.0251]  hot 가 낫다
single − nohot  +0.0166 [+0.0126, +0.0208]  nohot 가 낫다
   hot − nohot  -0.0046 [-0.0072, -0.0019]  문턱 미만 — 판정 안 함
```
