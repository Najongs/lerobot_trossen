# J8n_task11 — base_step_mae

- **all11nohot** 0.0075 (파일 3개) — t8_all11_nohot_task11ho_060000 0.0079, t8_all11_nohot_task11ho_070000 0.0074, t8_all11_nohot_task11ho_080000 0.0070
- **all11hot** 0.0072 (파일 3개) — t8_all11_hot_task11ho_060000 0.0079, t8_all11_hot_task11ho_070000 0.0069, t8_all11_hot_task11ho_080000 0.0067

바닥 (같은 20 에피소드): 평균 프로파일 **0.0081** · 정지 0.0075

- all11nohot: 바닥 대비 -8.2%
- all11hot: 바닥 대비 -11.5%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot +0.0003 [+0.0001, +0.0005]  문턱 미만 — 판정 안 함
```
