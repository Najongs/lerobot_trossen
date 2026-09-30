# JSV11_task06 — base_step_mae

- **smolvla11** 0.0459 (파일 3개) — sv_all11_task06ho_020000 0.0441, sv_all11_task06ho_025000 0.0460, sv_all11_task06ho_030000 0.0477
- **act11hot** 0.0343 (파일 3개) — t8_all11_hot_task06ho_060000 0.0378, t8_all11_hot_task06ho_070000 0.0321, t8_all11_hot_task06ho_080000 0.0330
- **act11nohot** 0.0328 (파일 3개) — t8_all11_nohot_task06ho_060000 0.0371, t8_all11_nohot_task06ho_070000 0.0312, t8_all11_nohot_task06ho_080000 0.0300

바닥 (같은 40 에피소드): 평균 프로파일 **0.0635** · 정지 0.0680

- smolvla11: 바닥 대비 -27.7%
- act11hot: 바닥 대비 -46.0%
- act11nohot: 바닥 대비 -48.4%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0116 [+0.0086, +0.0145]  act11hot 가 낫다
smolvla11 − act11nohot +0.0132 [+0.0108, +0.0155]  act11nohot 가 낫다
act11hot − act11nohot +0.0015 [+0.0000, +0.0032]  문턱 미만 — 판정 안 함
```
