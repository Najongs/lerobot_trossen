# J3 — base_step_mae

- **zero** 0.0606 (파일 4개) — t4_task03iidho_zero_007500 0.0612, t4_task03iidho_zero_010000 0.0576, t4_task03iidho_zero_s2_007500 0.0650, t4_task03iidho_zero_s2_010000 0.0586
- **odom** 0.0576 (파일 4개) — t4_task03iidho_odom_007500 0.0600, t4_task03iidho_odom_010000 0.0562, t4_task03iidho_odom_s2_007500 0.0590, t4_task03iidho_odom_s2_010000 0.0553

바닥 (같은 24 에피소드): 평균 프로파일 **0.0635** · 정지 0.0855

- zero: 바닥 대비 -4.6%
- odom: 바닥 대비 -9.3%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
  zero − odom   +0.0030 [+0.0010, +0.0053]  문턱 미만 — 판정 안 함
```
