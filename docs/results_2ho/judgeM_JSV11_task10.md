# JSV11_task10 — base_step_mae

- **smolvla11** 0.0808 (파일 3개) — sv_all11_task10ho_020000 0.0782, sv_all11_task10ho_025000 0.0823, sv_all11_task10ho_030000 0.0819
- **act11hot** 0.0671 (파일 3개) — t8_all11_hot_task10ho_060000 0.0740, t8_all11_hot_task10ho_070000 0.0623, t8_all11_hot_task10ho_080000 0.0648
- **act11nohot** 0.0638 (파일 3개) — t8_all11_nohot_task10ho_060000 0.0612, t8_all11_nohot_task10ho_070000 0.0656, t8_all11_nohot_task10ho_080000 0.0646

바닥 (같은 21 에피소드): 평균 프로파일 **0.1346** · 정지 0.1404

- smolvla11: 바닥 대비 -40.0%
- act11hot: 바닥 대비 -50.2%
- act11nohot: 바닥 대비 -52.6%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
smolvla11 − act11hot +0.0137 [+0.0087, +0.0192]  act11hot 가 낫다
smolvla11 − act11nohot +0.0170 [+0.0107, +0.0235]  act11nohot 가 낫다
act11hot − act11nohot +0.0033 [+0.0003, +0.0061]  문턱 미만 — 판정 안 함
```
