# J2 — base_step_mae

- **vel** 0.0709 (파일 4개) — t3_task01ho_vel_007500 0.0788, t3_task01ho_vel_010000 0.0720, t3_task01ho_vel_s2_007500 0.0654, t3_task01ho_vel_s2_010000 0.0675
- **zero** 0.0611 (파일 8개) — t3_task01ho_zero_007500 0.0688, t3_task01ho_zero_010000 0.0696, t3_task01ho_zero_s2_007500 0.0588, t3_task01ho_zero_s2_010000 0.0588, t3b_task01ho_zero_s3_007500 0.0603, t3b_task01ho_zero_s3_010000 0.0590, t3b_task01ho_zero_s4_007500 0.0617, t3b_task01ho_zero_s4_010000 0.0521
- **odom** 0.0644 (파일 8개) — t3_task01ho_odom_007500 0.0685, t3_task01ho_odom_010000 0.0681, t3_task01ho_odom_s2_007500 0.0584, t3_task01ho_odom_s2_010000 0.0568, t3b_task01ho_odom_s3_007500 0.0677, t3b_task01ho_odom_s3_010000 0.0602, t3b_task01ho_odom_s4_007500 0.0738, t3b_task01ho_odom_s4_010000 0.0616

바닥 (같은 20 에피소드): 평균 프로파일 **0.0540** · 정지 0.1817

- vel: 바닥 대비 +31.3%
- zero: 바닥 대비 +13.1%
- odom: 바닥 대비 +19.2%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
   vel − zero   +0.0098 [+0.0064, +0.0133]  zero 가 낫다
   vel − odom   +0.0065 [+0.0035, +0.0100]  문턱 미만 — 판정 안 함
  zero − odom   -0.0033 [-0.0053, -0.0015]  문턱 미만 — 판정 안 함
```
