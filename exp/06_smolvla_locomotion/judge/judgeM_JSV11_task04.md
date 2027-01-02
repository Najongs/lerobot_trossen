# JSV11_task04 — base_step_mae

- **smolvla11** 0.0032 (파일 3개) — sv_all11_task04ho_020000 0.0033, sv_all11_task04ho_025000 0.0032, sv_all11_task04ho_030000 0.0032
- **act11hot** 0.0026 (파일 3개) — t8_all11_hot_task04ho_060000 0.0026, t8_all11_hot_task04ho_070000 0.0024, t8_all11_hot_task04ho_080000 0.0028
- **act11nohot** 0.0026 (파일 3개) — t8_all11_nohot_task04ho_060000 0.0027, t8_all11_nohot_task04ho_070000 0.0027, t8_all11_nohot_task04ho_080000 0.0026

바닥 (같은 26 에피소드): 평균 프로파일 **0.0023** · 정지 0.0022

- smolvla11: 바닥 대비 +41.4%
- act11hot: 바닥 대비 +14.1%
- act11nohot: 바닥 대비 +14.8%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0006 [+0.0006, +0.0007]  문턱 미만 — 판정 안 함
smolvla11 − act11nohot +0.0006 [+0.0006, +0.0007]  문턱 미만 — 판정 안 함
act11hot − act11nohot -0.0000 [-0.0001, +0.0000]  문턱 미만 — 판정 안 함
```
