# base_arrival — 모방학습 정책의 개방루프 베이스 이동에 대한 단계 종료 도달 보정

ACT 같은 모방학습 정책은 베이스에 속도만 내고(개방루프), 실제로 얼마나 갔는지는 보지 않는다.
그래서 이동 단계 끝에서 과회전·과전진(또는 부족)이 남는다. 이 레포는 **이동은 정책에 맡기고,
정책이 멈춘 뒤 목표 자세까지 남은 오차만 cam_high RGB-D 로 재서 닫는 알고리즘 층**을 만든다.

대상: Trossen Mobile AI (SLATE 캐스터 차동구동 + D405 cam_high), task01 「랙으로 이동」(≈90° 회전 + ≈1.6 m 전진),
정책 #76 `kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000` (ACT, chunk 100, 16D).

## 구성

| 파일 | 하는 일 |
|---|---|
| `scripts/run_policy.sh` | 정책 실행 — lerobot_trossen `eval_najy.sh` 복사본 + 도착 판정 + 루프 안 보정. `ARRIVE_GATE=time\|odom\|cam` · `ARRIVE_CORRECT=yaw\|rack` |
| `scripts/record_arrive.py` · `scripts/arrival_gate.py` | lerobot-record 를 감싸 정책 구간에서 도착을 판정 → 베이스 0 잠금·에피소드 종료, 또는 보정기로 넘김 |
| `scripts/rack_correct.py` | **루프 안 보정기** — 도착 판정 뒤 같은 프로세스에서 베이스만 넘겨받아 랙 잔차를 재고 회전(·직진)으로 닫는다. 논문 실험은 이것 |
| `scripts/arrive.py` | **보정 층** — `teach`(목표 자세 기준 프레임 저장) · `measure`(잔차만) · `correct`(회전 → 재측정 → 직진 → 재측정) |
| `scripts/rack_pose.py` | **랙 기준 잔차** — 책상 위 검은 덩어리 = 랙, 위치 = 윗면 중심(depth), 방향 = 영상 아래 모서리를 책상 평면에 투영. `arrive.py --by rack` |
| `scripts/depth_yaw.py` | RGB-D VO `motion()` — ORB + depth + RANSAC Kabsch, 바닥 평면 기준 yaw·앞·옆 |
| `scripts/base_turn.py` | `CameraTurner` — 바퀴 회전량으로 정지(odom-stop) + 정지 VO 보정, 작은 각은 물러났다 다가감 |
| `scripts/base_drive.py` | `CameraDriver` — 직진 + 약한 방향 유지 + 도착 뒤 방향 되돌림 |
| `scripts/marker_yaw.py` | ArUco 마커 PnP — **평가용 독립 측정** (보정에는 안 씀) |
| `scripts/measure_base.py` · `depth_approach.py` · `depth_probe.py` | 베이스 연결·생존 확인, 카메라 열기·캡처, 카메라 시리얼 |
| `scripts/demo_endpoints.py` | 시연 끝점 분포(명령 적분 → 실측 환산) — ② 의 언저리 |
| `scripts/check_rack.py` · `compare_frames.py` · `trials_table.py` | 랙 잔차 실기 검산(오른·왼 5°·앞뒤 0.1 m, 🚨 움직임) · 회차 사진 [기준\|정책 끝\|보정 끝] · 회차 표 |
| `tests/test_residual.py` · `tests/test_gate.py` · `tests/test_rack.py` | 잔차 부호·배관, 판정(합성 틱·래퍼 배선·카메라 판정), 랙 자세(레이캐스팅 합성 장면) 검산 — 오프라인 |

**출처**: `scripts/` 의 `arrive.py` 외 7개는 `~/NAJY/lerobot_trossen/scripts/` (브랜치 `feat/pc2-replay-test`, HEAD `338695c` + 미커밋 작업)
에서 2026-10-29 그대로 복사했다. 측정 기록은 그 레포의 `docs/HANDOFF_pc2_1028.md`.

## 환경 · 다른 PC 에서 받기

새 환경을 만들지 않는다 — lerobot_trossen 의 `.venv`(RealSense·trossen_slate·lerobot 카메라)를 `run.sh` 가 찾아 쓴다.

```bash
cd <lerobot_trossen 체크아웃>/base_arrival     # DGX_1 은 ~/NAJY/vla/lerobot_trossen/base_arrival
export TROSSEN_PC=pc1            # 또는 pc2 — 카메라 시리얼·depth 배율을 고른다 (PC2 는 공용 ~/.bashrc 에 있다, PC1 은 확인 필요)
./run.sh tests/test_residual.py  # 오프라인. 10/28 PC2 실기 프레임이 없으면 「건너뜀」
./run.sh scripts/arrive.py --help
```

- 필요한 것: 이 레포 뿌리에 `uv sync` 된 `.venv` (다른 체크아웃 것을 쓰려면 `LEROBOT_TROSSEN=<경로> ./run.sh …`). `run.sh` 가 import 를 먼저 확인한다.
- **PC 마다 다시 할 것**: `teach` 기준 프레임(다른 PC 의 기준은 거부한다) · depth 거리 배율(PC2 만 0.945 실측, 그 밖은 1.0 으로 쓰고 경고 —
  줄자로 재서 `scripts/base_drive.py` 의 `DEPTH_SCALE` 에 넣는다) · 0번 베이스 상태 확인.
- 카메라 내부 파라미터는 실행 중 RealSense 에서 읽는다. 예외: `base_turn.py` 의 진단용 마커 기록(`marker_az`)은 PC2 color 값 고정 — 보정에는 안 쓴다.

## 논문 실험 (10/29 PC1 에서 돌린 것 — `exp/19_base_arrival/RESULT.md`)

출발 테이프에 세우고 한 명령. 정책이 랙 쪽으로 가다 odom 판정이 나면 그 틱부터 베이스만 보정기로 넘어가고(팔은 정책 그대로),
랙 아래 모서리가 기준 사진처럼 수평이 될 때까지 회전만 닫은 뒤 에피소드가 끝난다. 앞뒤·옆은 재서 기록만.
```bash
export TROSSEN_PC=pc1; R=kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000
ARRIVE_GATE=odom ARRIVE_STATS=configs/t01_demo_endpoints.json ARRIVE_CORRECT=yaw ARRIVE_REF=outputs/refs/t01 scripts/run_policy.sh $R 1 100 1
./run.sh scripts/compare_frames.py <회차> …          # 끝난 뒤: outputs/compare/<회차>.png
./run.sh scripts/trials_table.py <회차> …            # outputs/trials/table.md · grid.png
```
- 기준은 `arrive.py teach --name t01` 로 그 PC 에서 찍는다(PC1 10/29 기준 사본: `data/refs_pc1_t01/`). 로그는 `~/eval_logs/<회차>_godom_cyaw.*` — 같은 분(分)에 두 번 실행하면 로그가 덮인다(1728).
- `ARRIVE_CORRECT=rack` 은 회전 뒤 직진까지 닫는다 — 실기 검증 안 됨(합성 테스트만). `ARRIVE_GATE=cam` 은 ORB 라 흰 책상에서 안 걸린다.
- 아래 「실험 순서」의 4·5(별도 프로세스 `arrive.py measure/correct`)는 개발·검산용으로 남긴다. 논문 회차는 위 한 명령으로 돈다.

## 논문 · 포스터 산출물 (2026-12-12)

- 고른 그림: 메소드 `exp/19_base_arrival/figs/final/method_v4_combined.png` · 실험 `exp/19_base_arrival/figs/final/exp_v2_frames.png`. 논문에 붙일 캡션 없는 판은 `exp/19_base_arrival/figs/final/nocap/` 의 같은 이름.
  다시 그리기: `uv run --with matplotlib --with numpy --with pillow --with opencv-python-headless python3 scripts/fig_final.py` (그 밖 후보 5장도 같이 나온다).
- 집계는 **20회** — 실기 21회 중 5회 상한에서 −1.13° 로 끝난 1721 을 뺀다(소유자 결정). 정책 끝 평균 5.88° → 보정 끝 0.52°, 1° 안 20/20, 회전 중앙 3회.
  `exp/19_base_arrival/RESULT.md` 와 회차 표는 21회 그대로다. `exp/19_base_arrival/figs/fig1`~`fig8` 은 21회로 그린 앞선 초안.
- 글: 초록 `docs/abstract_ko.md` · `docs/abstract_en.md`, 포스터 방법·실험 문단 `docs/poster_ko.md`.

## 실험 순서 (개발·검산용, 회차마다 짝 측정)

0. **하루 시작**: 베이스 상태 확인 — `./run.sh scripts/base_turn.py --deg ±10 --stop-by odom --creep 8 --min-move 6` 3~4 회를 마커와 대조(10/28 14:45 수준 ≤0.6° 재현되는지).
1. **기준 자세 1 회**: 로봇을 task01 목표 자세(랙 앞)에 세우고 `./run.sh scripts/arrive.py teach --name t01`. 평가용 마커를 그 자리 cam_high 시야 바닥에 눕혀 둔다.
2. **출발 자리**: 바닥 표시에 맞춘다.
3. **정책 실행 + 도착 판정** (같은 출발 자리에서 조건을 번갈아):
   ```bash
   R=kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000
   ARRIVE_GATE=time ARRIVE_TIME_S=12 scripts/run_policy.sh $R 1 100 1                               # 정책 단독 (고정 시간)
   ARRIVE_GATE=odom ARRIVE_STATS=configs/t01_demo_endpoints.json scripts/run_policy.sh $R 1 100 1  # ② 실측 적분이 시연 끝점 언저리에
   ARRIVE_GATE=cam ARRIVE_REF=outputs/refs/t01 scripts/run_policy.sh $R 1 100 1                     # ③ 카메라
   ```
   ②의 「언저리」 = 시연 100 ep 끝점의 평균 ± 1σ(`ARRIVE_BAND_SIGMA`), 실측 환산: 회전 **78.7 ± 2.3°** · 전진 **1.62 ± 0.10 m**
   (`configs/t01_demo_endpoints.json` ← `./run.sh scripts/demo_endpoints.py kiroaiseoul/task01_move_to_tube_rack --json …`).
   odom 은 **축마다 따로** 잠근다: 띠 아래 끝에 든 축은 그 축 명령만 0(`[arrive] theta 잠금` 줄), 에피소드는 모든 축이 잠금 또는
   「정지」(평균의 절반 넘게 간 뒤 1 s 동안 거의 안 움직임)일 때 끝 — 10/29 PC1 은 x 가 1.43 m 에서 멈춰 두 축 동시 조건이 13.5 s·θ 117° 에야 걸렸다.
   처음엔 `DRY_RUN=1` 로 명령만 본다. 로그 `~/eval_logs/<회차>.log` 에 `[arrive] 판정 설치`·`[arrive] 도착 판정 …` 줄, 틱 기록은 `<회차>.arrive.csv`.
   도착하면 베이스 명령이 0 으로 잠기고 에피소드가 끝난다(팔은 정책 그대로). `ARRIVE_TIME_S`(기본 30)는 모든 모드의 상한.
4. **보정 전 = 정책 단독**: `./run.sh scripts/arrive.py measure --name t01`
5. **보정**: `./run.sh scripts/arrive.py correct --name t01 --by rack` (처음은 `--dry-run` 으로 계획만). 측정마다 orb·rack 을 둘 다 찍고 기록한다(`alt`).
   흰 책상 장면에서는 ORB 인라이어가 정지 자리에서 모자라다(10/29 PC1 회차 영상 9~16 < 30) — 랙 방식은 같은 자리 정지 반복에서 orb 대비 yaw +0.4~0.5°·옆 −5 mm.
6. 기록: `outputs/arrive/<시각>_*/report.json` — `log[0]` 이 보정 전, 마지막이 보정 후. `marker_deg` 가 독립 측정.

3 → 4 → 5 는 같은 cam_high·베이스 시리얼을 쓰므로 **앞 프로세스가 끝난 뒤** 다음을 연다.

## 알려진 한계

- 카메라 판정(③)은 0.5 s 마다 별도 스레드에서 ORB+PnP 를 돈다 — 정책 루프 Hz 가 떨어지는지 로그로 본다. 판정은 최대 한 주기 늦다(10°/s 면 ≈5°).
- 옆(left) 오차는 기록만 하고 닫지 않는다 (차동구동은 돌고-가고-돌기가 필요).
- 잔차 측정은 기준 프레임과 장면이 겹쳐야 한다 — 목표 근처(±45°·수십 cm)에서만 쓴다. 넘으면 멈춘다(`--max-deg`·`--max-m`).
- 한 번 직진 상한 0.2 m (10/28 사용자 지정). 넘는 잔차는 정책 실패로 보고 멈춘다.
- 루프 안 보정의 작은 회전(< 2°)은 바퀴만 돌고 몸체가 안 도는 일이 잦다(유격·캐스터) — 회전 수가 2~5 회로 갈리고, 1721 은 5 회 상한에서 −1.13° 로 끝났다.
  직진 직후 첫 회전도 매번 명령보다 적게 돈다. 리드(`LEAD_DEG` 1.2°)를 줄이는 것은 합성 최악 모델에서 왕복해 보류.
- rack 방식은 제자리 반복에서 orb 대비 yaw +0.4~0.5° 치우침, 회전 실기 대조에서 약 12 % 크게 잰다 (`check_rack.py`, 10/29).
- 10/28 후반 베이스 상태 변화(작은 보정 8/8 → 7/13, 원인 미확인)가 남아 있다 — 0번 확인을 건너뛰지 말 것.
