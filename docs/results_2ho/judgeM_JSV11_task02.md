# JSV11_task02 — base_step_mae

- **smolvla11** 0.0046 (파일 3개) — sv_all11_task02ho_020000 0.0048, sv_all11_task02ho_025000 0.0045, sv_all11_task02ho_030000 0.0045
- **act11hot** 0.0042 (파일 3개) — t8_all11_hot_task02ho_060000 0.0046, t8_all11_hot_task02ho_070000 0.0038, t8_all11_hot_task02ho_080000 0.0041
- **act11nohot** 0.0039 (파일 3개) — t8_all11_nohot_task02ho_060000 0.0041, t8_all11_nohot_task02ho_070000 0.0038, t8_all11_nohot_task02ho_080000 0.0039

바닥 (같은 27 에피소드): 평균 프로파일 **0.0035** · 정지 0.0034

- smolvla11: 바닥 대비 +32.7%
- act11hot: 바닥 대비 +20.2%
- act11nohot: 바닥 대비 +12.6%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0004 [+0.0002, +0.0006]  문턱 미만 — 판정 안 함
smolvla11 − act11nohot +0.0007 [+0.0006, +0.0008]  문턱 미만 — 판정 안 함
act11hot − act11nohot +0.0003 [+0.0001, +0.0005]  문턱 미만 — 판정 안 함
```
