# JSV11_task05 — base_step_mae

- **smolvla11** 0.0039 (파일 3개) — sv_all11_task05ho_020000 0.0039, sv_all11_task05ho_025000 0.0039, sv_all11_task05ho_030000 0.0038
- **act11hot** 0.0039 (파일 3개) — t8_all11_hot_task05ho_060000 0.0040, t8_all11_hot_task05ho_070000 0.0033, t8_all11_hot_task05ho_080000 0.0043
- **act11nohot** 0.0034 (파일 3개) — t8_all11_nohot_task05ho_060000 0.0035, t8_all11_nohot_task05ho_070000 0.0033, t8_all11_nohot_task05ho_080000 0.0034

바닥 (같은 15 에피소드): 평균 프로파일 **0.0035** · 정지 0.0030

- smolvla11: 바닥 대비 +11.4%
- act11hot: 바닥 대비 +11.3%
- act11nohot: 바닥 대비 -2.5%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0000 [-0.0006, +0.0005]  문턱 미만 — 판정 안 함
smolvla11 − act11nohot +0.0005 [+0.0003, +0.0006]  문턱 미만 — 판정 안 함
act11hot − act11nohot +0.0005 [-0.0000, +0.0011]  문턱 미만 — 판정 안 함
```
