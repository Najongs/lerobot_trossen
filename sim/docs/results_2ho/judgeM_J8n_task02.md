# J8n_task02 — base_step_mae

- **all11nohot** 0.0039 (파일 3개) — t8_all11_nohot_task02ho_060000 0.0041, t8_all11_nohot_task02ho_070000 0.0038, t8_all11_nohot_task02ho_080000 0.0039
- **all11hot** 0.0042 (파일 3개) — t8_all11_hot_task02ho_060000 0.0046, t8_all11_hot_task02ho_070000 0.0038, t8_all11_hot_task02ho_080000 0.0041

바닥 (같은 27 에피소드): 평균 프로파일 **0.0035** · 정지 0.0034

- all11nohot: 바닥 대비 +12.6%
- all11hot: 바닥 대비 +20.2%

쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 0.007):
```
all11nohot − all11hot -0.0003 [-0.0005, -0.0001]  문턱 미만 — 판정 안 함
```
