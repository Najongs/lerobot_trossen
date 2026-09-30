# JSV11_task07 — base_step_mae

- **smolvla11** 0.0049 (파일 3개) — sv_all11_task07ho_020000 0.0050, sv_all11_task07ho_025000 0.0049, sv_all11_task07ho_030000 0.0048
- **act11hot** 0.0037 (파일 3개) — t8_all11_hot_task07ho_060000 0.0037, t8_all11_hot_task07ho_070000 0.0037, t8_all11_hot_task07ho_080000 0.0038
- **act11nohot** 0.0044 (파일 3개) — t8_all11_nohot_task07ho_060000 0.0043, t8_all11_nohot_task07ho_070000 0.0041, t8_all11_nohot_task07ho_080000 0.0050

바닥 (같은 40 에피소드): 평균 프로파일 **0.0035** · 정지 0.0033

- smolvla11: 바닥 대비 +40.8%
- act11hot: 바닥 대비 +6.2%
- act11nohot: 바닥 대비 +27.2%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0012 [+0.0011, +0.0013]  문턱 미만 — 판정 안 함
smolvla11 − act11nohot +0.0005 [+0.0002, +0.0007]  문턱 미만 — 판정 안 함
act11hot − act11nohot -0.0007 [-0.0010, -0.0005]  문턱 미만 — 판정 안 함
```
