# JSV11_task03 — base_step_mae

- **smolvla11** 0.0553 (파일 3개) — sv_all11_task03ho_020000 0.0544, sv_all11_task03ho_025000 0.0552, sv_all11_task03ho_030000 0.0564
- **act11hot** 0.0494 (파일 3개) — t8_all11_hot_task03ho_060000 0.0537, t8_all11_hot_task03ho_070000 0.0465, t8_all11_hot_task03ho_080000 0.0480
- **act11nohot** 0.0422 (파일 3개) — t8_all11_nohot_task03ho_060000 0.0426, t8_all11_nohot_task03ho_070000 0.0421, t8_all11_nohot_task03ho_080000 0.0419

바닥 (같은 24 에피소드): 평균 프로파일 **0.0537** · 정지 0.0778

- smolvla11: 바닥 대비 +3.0%
- act11hot: 바닥 대비 -8.0%
- act11nohot: 바닥 대비 -21.5%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0059 [+0.0032, +0.0086]  문턱 미만 — 판정 안 함
smolvla11 − act11nohot +0.0131 [+0.0094, +0.0174]  act11nohot 가 낫다
act11hot − act11nohot +0.0072 [+0.0033, +0.0110]  act11nohot 가 낫다
```
