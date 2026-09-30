# JSV11_task01 — base_step_mae

- **smolvla11** 0.0517 (파일 3개) — sv_all11_task01ho_020000 0.0518, sv_all11_task01ho_025000 0.0521, sv_all11_task01ho_030000 0.0512
- **act11hot** 0.0398 (파일 3개) — t8_all11_hot_task01ho_060000 0.0381, t8_all11_hot_task01ho_070000 0.0434, t8_all11_hot_task01ho_080000 0.0380
- **act11nohot** 0.0425 (파일 3개) — t8_all11_nohot_task01ho_060000 0.0429, t8_all11_nohot_task01ho_070000 0.0462, t8_all11_nohot_task01ho_080000 0.0386

바닥 (같은 20 에피소드): 평균 프로파일 **0.0540** · 정지 0.1817

- smolvla11: 바닥 대비 -4.3%
- act11hot: 바닥 대비 -26.2%
- act11nohot: 바닥 대비 -21.3%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0118 [+0.0083, +0.0156]  act11hot 가 낫다
smolvla11 − act11nohot +0.0092 [+0.0055, +0.0129]  act11nohot 가 낫다
act11hot − act11nohot -0.0027 [-0.0045, -0.0009]  문턱 미만 — 판정 안 함
```
