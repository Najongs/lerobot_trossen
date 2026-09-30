# JSV11_task11 — base_step_mae

- **smolvla11** 0.0089 (파일 3개) — sv_all11_task11ho_020000 0.0090, sv_all11_task11ho_025000 0.0088, sv_all11_task11ho_030000 0.0089
- **act11hot** 0.0072 (파일 3개) — t8_all11_hot_task11ho_060000 0.0079, t8_all11_hot_task11ho_070000 0.0069, t8_all11_hot_task11ho_080000 0.0067
- **act11nohot** 0.0075 (파일 3개) — t8_all11_nohot_task11ho_060000 0.0079, t8_all11_nohot_task11ho_070000 0.0074, t8_all11_nohot_task11ho_080000 0.0070

바닥 (같은 20 에피소드): 평균 프로파일 **0.0081** · 정지 0.0075

- smolvla11: 바닥 대비 +9.4%
- act11hot: 바닥 대비 -11.5%
- act11nohot: 바닥 대비 -8.2%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0017 [+0.0010, +0.0025]  문턱 미만 — 판정 안 함
smolvla11 − act11nohot +0.0014 [+0.0008, +0.0022]  문턱 미만 — 판정 안 함
act11hot − act11nohot -0.0003 [-0.0005, -0.0001]  문턱 미만 — 판정 안 함
```
