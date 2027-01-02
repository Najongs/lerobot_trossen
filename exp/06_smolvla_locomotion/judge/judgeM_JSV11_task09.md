# JSV11_task09 — base_step_mae

- **smolvla11** 0.0044 (파일 3개) — sv_all11_task09ho_020000 0.0044, sv_all11_task09ho_025000 0.0044, sv_all11_task09ho_030000 0.0044
- **act11hot** 0.0030 (파일 3개) — t8_all11_hot_task09ho_060000 0.0032, t8_all11_hot_task09ho_070000 0.0031, t8_all11_hot_task09ho_080000 0.0026
- **act11nohot** 0.0029 (파일 3개) — t8_all11_nohot_task09ho_060000 0.0030, t8_all11_nohot_task09ho_070000 0.0029, t8_all11_nohot_task09ho_080000 0.0027

바닥 (같은 40 에피소드): 평균 프로파일 **0.0105** · 정지 0.0023

- smolvla11: 바닥 대비 -58.3%
- act11hot: 바닥 대비 -71.8%
- act11nohot: 바닥 대비 -72.8%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0014 [+0.0011, +0.0019]  문턱 미만 — 판정 안 함
smolvla11 − act11nohot +0.0015 [+0.0012, +0.0020]  문턱 미만 — 판정 안 함
act11hot − act11nohot +0.0001 [+0.0000, +0.0002]  문턱 미만 — 판정 안 함
```
