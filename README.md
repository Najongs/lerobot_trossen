# base_arrival — 모방학습 정책의 개방루프 베이스 이동에 대한 단계 종료 도달 보정

ACT 같은 모방학습 정책은 베이스에 속도만 내고(개방루프), 실제로 얼마나 갔는지는 보지 않는다.
그래서 이동 단계 끝에서 과회전·과전진(또는 부족)이 남는다. 이 레포는 **이동은 정책에 맡기고,
정책이 멈춘 뒤 목표 자세까지 남은 오차만 cam_high RGB-D 로 재서 닫는 알고리즘 층**을 만든다.

대상: Trossen Mobile AI (SLATE 캐스터 차동구동 + D405 cam_high), task01 「랙으로 이동」(≈90° 회전 + ≈1.6 m 전진),
정책 #76 `kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000` (ACT, chunk 100, 16D).

## 구성

| 파일 | 하는 일 |
|---|---|
| `scripts/arrive.py` | **보정 층** — `teach`(목표 자세 기준 프레임 저장) · `measure`(잔차만) · `correct`(회전 → 재측정 → 직진 → 재측정) |
| `scripts/depth_yaw.py` | RGB-D VO `motion()` — ORB + depth + RANSAC Kabsch, 바닥 평면 기준 yaw·앞·옆 |
| `scripts/base_turn.py` | `CameraTurner` — 바퀴 회전량으로 정지(odom-stop) + 정지 VO 보정, 작은 각은 물러났다 다가감 |
| `scripts/base_drive.py` | `CameraDriver` — 직진 + 약한 방향 유지 + 도착 뒤 방향 되돌림 |
| `scripts/marker_yaw.py` | ArUco 마커 PnP — **평가용 독립 측정** (보정에는 안 씀) |
| `scripts/measure_base.py` · `depth_approach.py` · `depth_probe.py` | 베이스 연결·생존 확인, 카메라 열기·캡처, 카메라 시리얼 |
| `tests/test_residual.py` | 잔차 부호·배관 검산 (10/28 실기 프레임, 오프라인) |

**출처**: `scripts/` 의 `arrive.py` 외 7개는 `~/NAJY/lerobot_trossen/scripts/` (브랜치 `feat/pc2-replay-test`, HEAD `338695c` + 미커밋 작업)
에서 2026-10-29 그대로 복사했다. 측정 기록은 그 레포의 `docs/HANDOFF_pc2_1028.md`.

## 환경 · 다른 PC 에서 받기

새 환경을 만들지 않는다 — lerobot_trossen 의 `.venv`(RealSense·trossen_slate·lerobot 카메라)를 `run.sh` 가 찾아 쓴다.

```bash
git clone https://github.com/Najongs/base_arrival.git ~/NAJY/base_arrival && cd ~/NAJY/base_arrival
export TROSSEN_PC=pc1            # 또는 pc2 — 카메라 시리얼·depth 배율을 고른다 (PC2 는 공용 ~/.bashrc 에 있다, PC1 은 확인 필요)
./run.sh tests/test_residual.py  # 오프라인. 10/28 PC2 실기 프레임이 없으면 「건너뜀」
./run.sh scripts/arrive.py --help
```

- 필요한 것: `~/NAJY/lerobot_trossen` 체크아웃 + `uv sync` 된 `.venv` (다른 경로면 `LEROBOT_TROSSEN=<경로> ./run.sh …`). `run.sh` 가 import 를 먼저 확인한다.
- **PC 마다 다시 할 것**: `teach` 기준 프레임(다른 PC 의 기준은 거부한다) · depth 거리 배율(PC2 만 0.945 실측, 그 밖은 1.0 으로 쓰고 경고 —
  줄자로 재서 `scripts/base_drive.py` 의 `DEPTH_SCALE` 에 넣는다) · 0번 베이스 상태 확인.
- 카메라 내부 파라미터는 실행 중 RealSense 에서 읽는다. 예외: `base_turn.py` 의 진단용 마커 기록(`marker_az`)은 PC2 color 값 고정 — 보정에는 안 쓴다.

## 실험 순서 (회차마다 짝 측정)

0. **하루 시작**: 베이스 상태 확인 — `./run.sh scripts/base_turn.py --deg ±10 --stop-by odom --creep 8 --min-move 6` 3~4 회를 마커와 대조(10/28 14:45 수준 ≤0.6° 재현되는지).
1. **기준 자세 1 회**: 로봇을 task01 목표 자세(랙 앞)에 세우고 `./run.sh scripts/arrive.py teach --name t01`. 평가용 마커를 그 자리 cam_high 시야 바닥에 눕혀 둔다.
2. **출발 자리**: 바닥 표시에 맞춘다.
3. **정책 실행** (lerobot_trossen 에서, 정지 트리거는 회차마다 같게 — 고정 시간 ESC):
   `cd ~/NAJY/lerobot_trossen && scripts/eval_najy.sh kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000 1 100 1`
4. **보정 전 = 정책 단독**: `./run.sh scripts/arrive.py measure --name t01`
5. **보정**: `./run.sh scripts/arrive.py correct --name t01` (처음은 `--dry-run` 으로 계획만)
6. 기록: `outputs/arrive/<시각>_*/report.json` — `log[0]` 이 보정 전, 마지막이 보정 후. `marker_deg` 가 독립 측정.

3 → 4 → 5 는 같은 cam_high·베이스 시리얼을 쓰므로 **앞 프로세스가 끝난 뒤** 다음을 연다.

## 알려진 한계

- 옆(left) 오차는 기록만 하고 닫지 않는다 (차동구동은 돌고-가고-돌기가 필요).
- 잔차 측정은 기준 프레임과 장면이 겹쳐야 한다 — 목표 근처(±45°·수십 cm)에서만 쓴다. 넘으면 멈춘다(`--max-deg`·`--max-m`).
- 한 번 직진 상한 0.2 m (10/28 사용자 지정). 넘는 잔차는 정책 실패로 보고 멈춘다.
- 10/28 후반 베이스 상태 변화(작은 보정 8/8 → 7/13, 원인 미확인)가 남아 있다 — 0번 확인을 건너뛰지 말 것.
