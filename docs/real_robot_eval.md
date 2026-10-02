# 실기 Eval 안내 — 11단계 단일 ACT (2026-10-02)

이 문서는 DGX_1 에서 학습한 다단계 ACT 를 실제 Trossen Mobile AI 에 올려 평가하는 절차다.
실기 코드는 `kiro-ai-division/lerobot_trossen` 이 정본이고, 여기서는 **무엇을 어떤 순서로
돌리는지**만 정한다. 로봇을 움직이는 명령은 전부 사람이 로봇 PC 에서 실행한다.

**로봇 PC 에서 실제로 따라 할 순서표·스크립트는 `Najongs/lerobot_trossen` 의 `docs/eval_najy.md` · `scripts/eval_najy.sh` 다** (이 문서는 근거·배경).

근거 문서: `docs/mobile_base_investigation.md` §75~83 · `lerobot_trossen` README §3 Eval ·
오프라인 폐루프 근사 `scripts/closedloop_act.py` (아래 §6).

---

## 1. 올릴 모델

DGX_1 `/raid/kiro-ai/deploy/` 에 정비해 두었다 (원본 체크포인트와 바이트 동일, `SHA256SUMS` 동봉,
학습 매니페스트 사본 `multi_manifest.json` 동봉).

| 기호 | 디렉터리 (HF 는 앞에 `kiroaiseoul/NAJY_`) | state | 무엇 | 용도 |
|---|---|---|---|---|
| **M1** | `act_all11_hot_27D_120k_s1000` | 27 = 16+11 | 11단계 단일 ACT 120K, 시드 1000 | **배포 후보 — 주 평가 대상** |
| **M2** | `act_all11_hot_27D_120k_s2000` | 27 | 같은 설정, 시드 2000 | **조작 단계 공동 후보** — 오프라인 팔 MAE 가 조작 3단계 모두 M1 보다 낫다(task08 0.0186 vs 0.0349, §85). 이동 단계는 M1 이 4/4 나았다 |
| M3 | `act_move4_hot_20D_60k_s1000` | 20 = 16+4 | 이동 4단계 전용 ACT 60K | 이동 단계 대조 (M1 과 오프라인 동률) |
| B* | 허브 `kiroaiseoul/act_task0N_*` | 14 | 기존 단계별 전문가 | 기준선 (원핫 없이 그대로) |

세 체크포인트 모두 `chunk_size=30, n_action_steps=30, temporal_ensemble_coeff=null`.
`n_action_steps` 는 체크포인트를 고치지 않고 **CLI 로 준다** (§4).

**HF 에 퍼블릭으로 올렸다 (2026-10-02, 원본과 sha256 일치)** — 저장소 루트에 `config.json` 이 있는 루트형이다:
`kiroaiseoul/NAJY_act_all11_hot_27D_120k_s1000` · `kiroaiseoul/NAJY_act_all11_hot_27D_120k_s2000` ·
`kiroaiseoul/NAJY_act_move4_hot_20D_60k_s1000`. 로봇 PC 에서는 조직 README §3-2 블록으로 받는다:

```shell
POLICY=$(uv run python -c "
from huggingface_hub import snapshot_download
from pathlib import Path
d = Path(snapshot_download('kiroaiseoul/NAJY_act_all11_hot_27D_120k_s1000'))
print(d if (d/'config.json').exists() else d/'pretrained_model')
" | tail -1)
```

올렸으면 `모델 체크포인트` 시트에 한 줄. 허브 대신 DGX 에서 직접 옮길 수도 있다:

```shell
# (a) DGX 에서 직접 복사 — 로봇 PC 에서. 대상 폴더를 먼저 만들고, 이미 있으면 새 이름을 쓴다
#     (있는 곳에 다시 scp -r 하면 pretrained_model/pretrained_model 로 한 단계 더 들어간다)
DST=/home/trossen-ai/<담당자>/models/act_all11_hot_27D_120k_s1000
mkdir -p $DST && scp -r kiro-ai@<DGX>:/raid/kiro-ai/deploy/act_all11_hot_27D_120k_s1000/pretrained_model $DST/
(cd $DST && scp kiro-ai@<DGX>:/raid/kiro-ai/deploy/act_all11_hot_27D_120k_s1000/SHA256SUMS . && sha256sum -c SHA256SUMS)

```

## 2. 실기 코드 — 원핫 패치가 필요하다

M1·M2·M3 는 state 가 16+K 라 **지금의 `lerobot_trossen` main 으로는 첫 프레임에 정규화에서 죽는다.**
`lerobot_trossen` 의 `najongs/main`(조직 origin/main 22faba6 을 병합한 위에 `1e6fb38`) 이
`LEROBOT_TASK_ONEHOT=<단계>/<K>` 환경변수 패치를 넣는다. 로봇 PC 에서는 `git pull najongs main` 뒤
`uv sync` 로 반영한다:

- 정책 전처리기의 정규화 직전에 `[팔 0..13, 0, 0, one_hot(단계, K)]` 를 만든다.
  로봇이 14D(`include_base_in_state=false`, 기본)든 16D 든 베이스 칸은 **항상 정확히 0** — 학습과 같다.
- 오프라인 검증: 실제 27D 체크포인트로 학습측 변환과 action chunk 가 비트 단위 동일
  (단계 1·2·6·11 × 로봇 폭 14/16, max|diff| = 0).
- 단계 번호·K 가 틀리거나 체크포인트 폭이 16+K 가 아니면 `robot.connect()` **전에** 예외.
- 실행 로그에서 확인: `grep LEROBOT_TASK_ONEHOT <로그>` → `installed` 와 `stage i/K active`.
- ⚠️ 실기에서는 아직 한 번도 안 돌았다. codex 교차 검토 결과는 §7.
- **로그에 `LEROBOT_TASK_ONEHOT=... installed` 줄이 없으면 즉시 중단한다** — 설치 실패는 경고만 남긴다.
- 로봇 state 폭 오류(`include_velocity` 등을 켠 경우)는 첫 프레임에서 난다 — 팔 연결 동작 뒤, 정책 명령 전.
- `stage_runner` 와 `python -m lerobot.scripts.lerobot_record` 에는 적용되지 않는다. `lerobot-record` 로만 돌린다.

단계 번호표 (`configs/datasets/all11_tr_hot.json` 이 정본):

| 단계 | 데이터셋 | M1·M2 (`/11`) | M3 (`/4`) |
|---|---|---|---|
| task01 | move_to_tube_rack | `1/11` | `1/4` |
| task02 | pickup_tubes | `2/11` | — |
| task03 | turn_to_face_beaker | `3/11` | `2/4` |
| task04 | pour_liquid_from_tubes_to_beaker | `4/11` | — |
| task05 | tube_disposal | `5/11` | — |
| task06 | pickup_beaker_and_move_to_refrigerator | `6/11` | `3/4` |
| task07 | open_refrigerator | `7/11` | — |
| task08 | takeout_and_put_beaker | `8/11` | — |
| task09 | close_refrigerator | `9/11` | — |
| task10 | move_to_beaker_shelf | `10/11` | `4/4` |
| task11 | place_beaker_on_the_shelf | `11/11` | — |

## 3. 정책 없이 먼저 재는 것 (사람이 실행)

| # | 무엇 | 명령 | 왜 |
|---|---|---|---|
| 0-1 | 녹화 런의 실제 루프 주기 | 해당 단계 녹화 로그에서 `grep "Control loop rate" ... phase=teleop` 마지막 줄 | 데이터 timestamp 는 30fps 합성값이라 진짜 녹화 주기는 로그에만 있다. 베이스 속도 명령은 다음 명령까지 유지되므로 **배포 주기 ÷ 녹화 주기가 곧 과회전 배수**다 |
| 0-2 | 베이스 I/O 왕복 | `uv run python scripts/measure_base.py rate` | 루프 주기의 하한 |
| 0-3 | 베이스 응답 지연 t63/t90 | `uv run python scripts/measure_base.py latency` (**베이스가 움직인다**) | exec=5 의 재질의 간격(≈0.25 s)과 자릿수가 같으면 직전 명령을 덜 반영한 상태로 과보정할 수 있다 |

## 4. Eval 명령 (단일 단계)

`lerobot_trossen` README §3-3 의 표준 명령에 세 가지를 더한다: 환경변수 셋, `--policy.n_action_steps`.

```shell
# POLICY 는 §1 의 snapshot_download 블록으로 잡는다
STAGE=4; EXEC=30; RUN=$(date +%m%d_%H%M)

LEROBOT_TASK_ONEHOT=$STAGE/11 \
LEROBOT_BASE_VEL_LOG=~/eval_logs/${RUN}_t${STAGE}_e${EXEC}_basevel.csv \
LEROBOT_CHUNK_EXECUTION_LOG=~/eval_logs/${RUN}_t${STAGE}_e${EXEC}_chunks.csv \
uv run lerobot-record \
  --robot.type=mobileai_robot \
  ... (README §3-3 의 로봇·카메라·텔레옵 인자 그대로) ... \
  --robot.enable_base_motor_torque=true \
  --policy.path="$POLICY" \
  --policy.n_action_steps=$EXEC \
  --dataset.repo_id=kiroaiseoul/eval_act_all11_t${STAGE}_e${EXEC}_${RUN} \
  --dataset.single_task="<단계 지시문>" \
  --dataset.episode_time_s=120 --dataset.reset_time_s=90 --dataset.num_episodes=5 \
  --dataset.fps=21 2>&1 | tee ~/eval_logs/${RUN}_t${STAGE}_e${EXEC}.log
```

지켜야 할 것 (README 근거):
- `--policy.type` 은 **주지 않는다** — `--policy.path` 와 같이 주면 죽고, 혼자 주면 랜덤 가중치가 로봇을 움직인다.
- `--robot.enable_base_motor_torque=true` 필수 — 없으면 베이스 명령이 에러 없이 무시된다.
- `--dataset.fps=21` 필수 — 빼면 베이스 시리얼 재등록이 꺼진 채 돈다.
- `--policy.temporal_ensemble_coeff` 는 **주지 않는다** — `n_action_steps>1` 과 같이 주면 로드 때 죽는다.
  개인 포크 `implementation_code.sh` 의 「앙상블 필수」 지시는 채점 버그 시절 근거라 따르지 않는다
  (조직 README 는 이미 앙상블을 뺐다: 켜면 19.96→15.81 Hz, 과회전 1.02→1.29×).
- `repo_id` 는 `eval_` 로 시작하고 **회차마다 새 이름**.
- 파이프로 `| tail` 을 붙이지 않는다(실패가 exit 0 이 된다). 위처럼 `tee` 로 전체를 남긴다.
- 기존 단계별 전문가(B*)는 `LEROBOT_TASK_ONEHOT` 을 **설정하지 않는다** (14D 체크포인트).

에피소드마다 남길 것: 성공/실패(사람 판정), 실패면 어디서·어떻게.
런마다 로그에서 읽을 것: `Control loop rate ... phase=policy` 의 `mean`·**`min`**
(exec=5 는 5프레임마다 추론이 몰려 `min` 만 떨어지고 경고는 안 뜬다), `pacing[...] FIRED` 횟수
(청크 이음매가 팔 속도 한계를 때리는 신호), `LEROBOT_TASK_ONEHOT ... active`.

## 5. 순서 — 어떤 모델을 어떤 단계에서

각 행은 앞 행이 통과해야 다음으로 간다. 에피소드 수는 첫 판단용 최소치다.

| 순서 | 모델 | 단계 | exec | ep | 무엇을 보나 / 통과 조건 |
|---|---|---|---|---|---|
| 0 | — | — | — | — | §3 측정 셋 (녹화 주기·베이스 rate·latency) |
| 1 | M1 | task04 | 30 | 3 | **연결 점검.** 로그에 `stage 4/11 active`, 팔이 시연처럼 움직임, 루프 ≈ 녹화 주기. task04 는 베이스가 거의 정지이고 오프라인 폐루프 근사에서 유일하게 완주율이 높다(0.92) |
| 2 | M1 | task04 · task05 | 30 vs 5 | 각 5 | **exec A/B.** 성공 수 · `min` Hz · FIRED 횟수. 오프라인 두 방식이 반대 결론이라 여기서 정한다 (§6) |
| 3 | M1 | task03 | 2 의 승자 | 5 | 이동 단계 첫 시험 — 제자리 회전(−57°)만 있어 가장 단순. 회전량·멈춘 뒤 유지 |
| 4 | M1 vs M3 | task01 · task06 · task10 | 2 의 승자 | 각 5 | 이동 단계. M1(11단계) 과 M3(이동 전용) 비교 — 오프라인 동률(−0.0019) |
| 5 | M1 vs M2 (vs B*) | task02 · 07 · 08 · 09 · 11 | 2 의 승자 | 각 5 | 나머지 조작 단계. 오프라인에서 M2 가 조작에 낫고(§85) 11단계 모델이 단계별 조작 ACT 를 3~10배 이겼다(S2-26·§85) — 기존 전문가가 있으면 같은 회차에 B* 도 |
| 6 | 단계별 승자 | 전 단계 | | | 이동은 M1, 조작은 M2 처럼 갈리면 단계마다 다른 체크포인트를 쓴다(원핫 패치는 둘 다 `/11`) |
| 7 | M1 | 11단계 연속 | | | `stage_runner`(PR #48, 미머지)가 리베이스·fps 21 타이머 재산정·원핫 전달 필드를 갖춘 뒤 |

## 6. 오프라인 폐루프 근사 — exec 를 오프라인으로 못 정하는 이유

`scripts/closedloop_act.py` (M1, 조작 7단계 홀드아웃 12ep, 팔 state 가 실행 명령을 2스텝 늦게 따라감 —
데이터 실측 지연 2, 영상은 현재 팔 state 에 가장 가까운 시연 프레임). 결과 `/raid/kiro-ai/eval/CL2_A11s1000_120k_*.json`.
검증: 정책 대신 시연 액션을 넣으면 완주 1.00, 경로 이탈 0.10~0.14 rad.

| 단계 | exec 30 진행도 / 이탈 | exec 5 진행도 / 이탈 |
|---|---|---|
| task02 | 0.27 / 0.74 | 0.25 / 1.13 |
| task04 | 0.97 / 1.05 | 0.97 / 1.25 |
| task05 | **0.79** / 0.60 | 0.45 / 0.63 |
| task07 | **0.32** / 0.91 | 0.22 / 0.87 |
| task08 | **0.63** / 0.65 | 0.39 / 1.67 |
| task09 | 0.21 / 0.35 | **0.49** / 1.28 |
| task11 | **0.38** / 0.46 | 0.29 / 0.63 |

- 녹화 재생(teacher-forced) 채점에서는 exec=5 가 조작 7단계 전부에서 팔 오차 −31~−65% 로 이겼다(S2-25).
  폐루프 근사에서는 exec=30 이 4단계에서 이기고 2단계 동률, exec=5 는 1단계뿐이며 이탈은 항상 더 크다.
- 두 방식의 편향은 반대 방향이다. 녹화 재생은 state·영상을 시연에서 가져와 자주 재질의하는 쪽을 과대평가하고
  (볼트 CLM-20260921-teacher-forced-favors-short-commit-uloa 의 SmolVLA 사례와 같은 패턴),
  폐루프 근사는 경로를 벗어나면 영상이 로봇 state 와 어긋나 자주 재질의하는 쪽을 과소평가한다.
- 그래서 **exec 는 실기 A/B(§5 순서 2)로 정한다.** 그 전까지 기본은 exec=30.
- 폐루프 근사의 절대값(완주율 0~0.6)은 실기 성공률의 예측이 아니다 — 단계 간 비교·설정 간 비교에만 쓴다.

## 7. 남은 위험·확인할 것

codex 교차 검토(gpt-5.6-sol, 2026-10-02) 처리:
- [치명→기각] 「state 열 순서(팔 먼저/베이스 먼저)를 폭으로만 검사한다」 — 학습 데이터 `info.json` 이
  `robot_type: mobileai_robot` 이고 state 가 팔 14 → `x.vel`, `theta.vel` 순서라 실기 로봇의 관측 순서와 같다.
  베이스가 앞에 오는 배치는 MuJoCo 텔레옵 데이터뿐이다. README 에 「그런 체크포인트에는 쓰지 말 것」 명시.
- [중요→수용] 로봇 폭 오류 시점 서술 정정 · stage_runner 미적용 명시 + `insert_task_onehot` 노출 ·
  설치 실패 시 운용 중단 규칙.
- [경미→수용] `ProcessorStep` 상속.

- 원핫 패치는 오프라인 동치 검증뿐이다 — 실기 첫 런(순서 1)이 실제 검증이다.
- 베이스: 청크 이음매 완충이 없다(`LEROBOT_CHUNK_SEAM_BLEND_TICKS` 는 팔만 다룬다).
- 실기 추론 GPU(RTX 5090 Laptop)에서 이 모델의 forward 시간은 미측정이다 — 순서 1 로그의 `other=` 로 읽는다.
- 녹화 주기와 배포 주기의 차이가 과회전 배수다 — §3 의 0-1 을 빼면 이동 단계 결과를 해석할 수 없다.
