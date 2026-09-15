# 파운데이션 학습 데이터셋 구성

`configs/datasets/foundation.json` 의 내용. `scripts/make_manifest.py` 가 생성하고,
`scripts/train_multi.py` 가 디스크 병합 없이 메모리에서 이어붙여 학습한다.

**52개 데이터셋 · 23,201 episodes · 10,313,809 frames**

| 그룹 | 데이터셋 | 에피소드 | 프레임 | 샘플링 비중 |
| --- | ---: | ---: | ---: | ---: |
| GIST 배포본 | 17 | 20,255 | 6,523,666 | 50% |
| kiroaiseoul 자체 수집 | 10 | 1,238 | 443,086 | 20% |
| 허브 서드파티 | 25 | 1,708 | 3,347,057 | 30% |

공통 규격: 카메라 3개(`cam_high`, `cam_left_wrist`, `cam_right_wrist`) 480x640, 30fps,
`action` / `observation.state` 16D = `[left 7, right 7, x.vel, theta.vel]`.

---

## GIST 배포본 — 17개

`data/gist/` 의 로컬 사본 (`kiro_dataset_260831.zip`). 동봉된 `labels.csv` 로
`success == 1` 이고 `data_issue` 가 없는 에피소드만 남겼다 —
`data_issue` 는 전부 `mobile_base_not_captured`(베이스가 고정값으로 기록된 결함)다.
원본과 `_0804` 재수집본을 둘 다 쓴다.

| 데이터셋 | 에피소드 | 프레임 | 비중 | 적용한 보정 |
| --- | ---: | ---: | ---: | --- |
| `gist/task6-shake-beaker-and-move-to-fridge_0804` | 1,564 | 956,562 | 7.33% | — |
| `gist/task8-swap-beakers-in-fridge_0804` | 1,826 | 885,016 | 6.78% | — |
| `gist/task2-pick-two-tubes-from-rack` | 1,843 | 801,508 | 6.14% | — |
| `gist/task5-dispose-empty-tubes-in-tray` | 1,995 | 578,391 | 4.43% | — |
| `gist/task1-move-to-tube-rack` | 2,040 | 523,050 | 4.01% | — |
| `gist/task4-pour-tubes-into-leftmost-beaker` | 1,389 | 512,974 | 3.93% | — |
| `gist/task6-shake-beaker-and-move-to-fridge` | 477 | 308,781 | 2.37% | — |
| `gist/task3-scan-and-move-to-beaker` | 2,087 | 298,525 | 2.29% | — |
| `gist/task9-close-fridge-door_0804` | 998 | 296,692 | 2.27% | — |
| `gist/task11-place-beaker-on-storage-shelf` | 1,160 | 272,525 | 2.09% | — |
| `gist/task10-move-to-beaker-storage-shelf_0804` | 1,205 | 264,390 | 2.03% | — |
| `gist/task11-place-beaker-on-storage-shelf_0804` | 897 | 248,754 | 1.91% | — |
| `gist/task10-move-to-beaker-storage-shelf` | 811 | 192,301 | 1.47% | — |
| `gist/task7-open-fridge-door` | 896 | 176,042 | 1.35% | — |
| `gist/task7-open-fridge-door_0804` | 999 | 156,539 | 1.20% | — |
| `gist/task8-swap-beakers-in-fridge` | 67 | 51,336 | 0.39% | — |
| `gist/task9-close-fridge-door` | 1 | 280 | 0.00% | — |

## kiroaiseoul 자체 수집 — 10개

허브에서 받은 우리 실측 데이터. 11스테이지 중 10개(task11 대응본 없음).
eval 환경과 같은 실험실에서 촬영됐다.

| 데이터셋 | 에피소드 | 프레임 | 비중 | 적용한 보정 |
| --- | ---: | ---: | ---: | --- |
| `kiroaiseoul/task07_open_refrigerator` | 224 | 82,034 | 3.70% | — |
| `kiroaiseoul/task08_takeout_and_put_beaker` | 200 | 75,845 | 3.42% | — |
| `kiroaiseoul/task09_close_refrigerator` | 203 | 59,744 | 2.70% | — |
| `kiroaiseoul/task06_pickup_beaker_and_move_to_refrigerator` | 100 | 59,031 | 2.66% | — |
| `kiroaiseoul/task02_pickup_tubes` | 100 | 41,784 | 1.89% | — |
| `kiroaiseoul/task04_pour_liquid_from_tubes_to_beaker` | 130 | 41,199 | 1.86% | — |
| `kiroaiseoul/task10_move_to_beaker_shelf` | 102 | 39,653 | 1.79% | — |
| `kiroaiseoul/task05_tube_disposal` | 74 | 23,864 | 1.08% | — |
| `kiroaiseoul/task01_move_to_tube_rack` | 100 | 18,742 | 0.85% | — |
| `kiroaiseoul/task03_turn_to_face_beaker` | 5 | 1,190 | 0.05% | — |

## 허브 서드파티 — 25개

다른 사용자들이 공개한 Trossen 16D 데이터. 전수 조사 과정은
`docs/trossen_16d_public_datasets.md` 참고.

| 데이터셋 | 에피소드 | 프레임 | 비중 | 적용한 보정 |
| --- | ---: | ---: | ---: | --- |
| `JulienRineau/trossen_folds_v30_256` | 601 | 2,393,034 | 5.00% | state 16D 선택, tolerance 완화 |
| `mrrl-emcnei/trossen_ai_mobile_bimanualPnH` | 100 | 141,136 | 3.69% | 열 회전, state 16D 선택, 그리퍼 재스케일 |
| `bkgrf/mobile_ai_transfer_centrifuge_tube_v1` | 81 | 126,878 | 3.50% | 이상 ep 제외 |
| `mrrl-emcnei/trossen_ai_mobile_handoff` | 100 | 119,354 | 3.12% | 열 회전, state 16D 선택, 그리퍼 재스케일 |
| `Po-lien/mobileai-pick-and-place-0728-1426` | 98 | 61,939 | 1.69% | 이상 ep 제외 |
| `TrossenRoboticsCommunity/trossen_ai_mobile_block_transfer` | 98 | 55,821 | 1.46% | — |
| `mrrl-emcnei/trossen_ai_mobile_cupstack` | 52 | 50,907 | 1.33% | 열 회전, state 16D 선택, 그리퍼 재스케일 |
| `mrrl-emcnei/trossen_openwipes` | 15 | 36,139 | 0.94% | 열 회전, state 16D 선택, 그리퍼 재스케일 |
| `mrrl-emcnei/trossen_mojo_pnp_objlib` | 50 | 35,898 | 0.94% | 열 회전, state 16D 선택, 그리퍼 재스케일 |
| `mrrl-emcnei/trossen_PnPcube` | 50 | 32,403 | 0.85% | 열 회전, state 16D 선택, 그리퍼 재스케일 |
| `Po-lien/mobileai-pick-and-place-0514-1950` | 50 | 30,192 | 0.79% | — |
| `TrossenRoboticsCommunity/trossen_ai_mobile_lego` | 52 | 29,641 | 0.77% | 열 회전, state 16D 선택, 그리퍼 재스케일 |
| `TrossenRoboticsCommunity/lerobot_cli_mobile_block_transfer_v3` | 48 | 28,479 | 0.74% | — |
| `TrossenRoboticsCommunity/trossen_ui_mobile_block_transfer_v3` | 50 | 27,342 | 0.71% | — |
| `jaimechao/mobileai-pick-and-place-0518` | 30 | 22,321 | 0.58% | — |
| `TrossenRoboticsCommunity/mobile-block-transfer-v3` | 37 | 21,990 | 0.33% | 이상 ep 제외 |
| `hamza-trossen/Mobile-throw-away-water-bottle` | 15 | 21,554 | 0.56% | — |
| `Po-lien/mobileai-pick-and-place-0507-2017` | 19 | 20,640 | 0.57% | 이상 ep 제외 |
| `jaimechao/mobileai-pick-and-place_0515` | 29 | 18,890 | 0.51% | 이상 ep 제외 |
| `jaimechao/mobileai-pick-and-place` | 29 | 14,916 | 0.40% | 이상 ep 제외 |
| `Po-lien/mobileai-pick-and-place-0512-2110` | 30 | 14,126 | 0.37% | — |
| `mrrl-emcnei/trossen_PnPcube01` | 25 | 12,994 | 0.34% | 열 회전, state 16D 선택, 그리퍼 재스케일 |
| `Po-lien/mobileai-pick-and-place-0506-2113` | 10 | 10,716 | 0.28% | — |
| `gerald163642/mobileaiteast` | 19 | 10,501 | 0.29% | 이상 ep 제외 |
| `gerald163642/tape_pick_mobileai` | 20 | 9,246 | 0.24% | — |

---

## 적용한 보정

데이터셋마다 기록 규약이 달라, 그대로 합치면 차원 수만 맞고 내용이 어긋난다.
`train_multi.py` 가 매니페스트 지시에 따라 로딩 시점에 맞춘다 — 원본 파일은 건드리지 않는다.

| 보정 | 대상 | 내용 |
| --- | ---: | --- |
| 열 회전 (`action_perm`) | 8개 | 베이스 축이 앞(`linear_vel, angular_vel, left 7, right 7`)인 데이터를 우리 배치(베이스가 뒤)로 재배열 |
| state 선택 (`state_select`) | 9개 | `observation.state` 가 19D(odom 3축 추가) 또는 55D(odom + EE 포즈 + 상대 프레임)인 상위집합에서 팔 14축 + 베이스 2축만 추출 |
| 그리퍼 재스케일 (`scale`) | 8개 | 좌측 그리퍼를 관절각 라디안(0~2.97)으로 기록한 것을 캐리지 이동 미터(0~0.052)로 환산. 계수 0.017453 |
| tolerance 완화 | 1개 | 타임스탬프가 1프레임 드리프트해 기본 허용오차(1e-4)를 넘김 |
| 이상 에피소드 제외 | 7개 | 베이스 속도가 1e20~1e32 로 튀는 등 물리적으로 불가능한 값 |

`JulienRineau/trossen_folds_v30_256` 은 `info.json` 에 480x640 이라 적혀 있지만 실제로는
256x256 이라, 로딩 시 자동으로 기준 해상도에 맞춰 리사이즈한다.

보정이 필요했던 배경은 `docs/corpus_distribution_audit.md` 와
`docs/trossen_16d_public_datasets.md` 에 정리돼 있다.

## 제외한 것

| 대상 | 이유 |
| --- | --- |
| `mrrl-emcnei/trossen_PnPblock02` | 팔 관절이 307 rad(48회전)까지 기록됨. 10개 에피소드 전부 해당 |
| `TrossenRoboticsCommunity/lerobot_cli_mobile_block_transfer_v2` | `_v3` 와 에피소드·프레임 수가 같은 중복본 |
| `TrossenRoboticsCommunity/trossen_ui_mobile_block_transfer_v2` | 위와 같음 |
| GIST 결함 에피소드 | `labels.csv` 기준 `success == 0` 또는 `data_issue` 있음 |

## 샘플링 비중

합쳐진 데이터를 균등 샘플링하면 비중이 프레임 수 비율로 고정된다.
`train_multi.py` 가 `WeightedRandomSampler` 로 목표 비중을 맞춘다 (실측 오차 0.1%p 이내).

그룹 비중은 gist 50% / kiro 20% / hub 30%, 그룹 안에서는 프레임 수에 비례한다.
예외로 `JulienRineau/trossen_folds_v30_256` 은 5% 에 고정했다 — 프레임 수가 2.39M 로
가장 커서 그냥 두면 21.4% 를 먹는데, 티셔츠 접기 단일 태스크에 256x256 업스케일이라
그만한 비중을 줄 근거가 없다.

## 재현

```bash
uv run python scripts/make_manifest.py \
  --out configs/datasets/foundation.json \
  --outliers /raid/kiro-ai/outliers.json \
  --skip mrrl-emcnei/trossen_PnPblock02 \
  --cap JulienRineau/trossen_folds_v30_256=0.05
```

데이터 위치는 `data/gist/` (GIST) 와 `/raid/kiro-ai/lerobot/` (kiro·hub).
