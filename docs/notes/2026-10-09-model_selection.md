# 정책 선정 — ACT 냐 VLA 기반이냐 · 같은 조건 맞대기 (2026-10-09, DGX_1 세션 · 사용자 합의 초안)

> **질문 하나**: 11단계 실기에서 정책을 **ACT 로 갈지, VLA 기반(SmolVLA)으로 갈지** — 정확히는 「지금 권장 배포 스택(모델 + 러너 설정) 둘 중 어느 쪽에 투자할지」 를 t05·t04·t03 실기로 가르는 **선별**이다. 고른 뒤 나머지 단계·체인 확인은 기존 관문(docs/notes/2026-10-08-najy_plan.md G0→G1)대로. 판정은 오프라인 지표가 아니라 **실기 사람 판정**(사용자 10/09: 「측정 도구는 어쩔 수 없어 — 실전 Eval 로」).
> 이 문서는 설계·굽는 순서·실기 회차만 적는다(판정은 사용자가 실기 결과로). 결과는 `exp/<번호>_eval_najy_<연월일>/RESULT.md`, 누적은 [`eval_scoreboard.md`](../eval_scoreboard.md), 학습 큐 정본은 sim `docs/multi_server_setup.md` 「GPU 송수신 루프」.
> 서버 이름: 이 레포·sim 문서의 **1호기 = DGX1**(`kiro-dgx1`) · 2호기 = sandia. (VLA_research 레포에서는 같은 DGX1 을 「3호기」 라 부른다 — 수치를 옮길 때 바꿔 읽는다.)

## 0. 왜 지금, 왜 이 설계 — 근거 요약
| 사실 | 근거 | 이 설계에 주는 것 |
|---|---|---|
| ACT 는 원핫을 거의 안 쓴다 — 실기 프레임에서 원핫 4↔5 교환 청크 차이 0.064 rad vs 카메라 교환 0.199. 1054: t05 자리에 원핫 5 를 줬는데 t04 붓기. 홀드아웃 10경계 중 9곳에서 원핫이 단계를 안 고른다 | 1006:94-113 · 1006:42 · sim §89 | 「다른 태스크를 초기 비전으로만 인식」 은 측정된 사실 |
| 원인은 **데이터 구조** — 데이터 안에서는 영상·state 가 단계를 다 정해 원핫이 잉여 | sim §89.2 | 모달리티를 바꿔도 같은 지름길이 생길 수 있다 → **「VLA 면 조건을 쓴다」 는 가설이 아니라 측정 대상** |
| 언어 조건 VLA 도 같은 증상을 냈다 — VLA-Adapter(LIBERO, VLM 에서 처음부터)는 lr 2e-4 에서 8런 중 7런이 지시문을 무시하고 시작 자세로 대상을 골랐다. 고친 것은 언어가 아니라 **낮은 lr**(5e-5, 접지 1/8 → 8/8) | VLA_research `01_설계.md` §8.10 · `metrics_h8b.txt` · 노하우대장 V-N-010 | VLA 쪽도 레시피가 결과를 가른다. 원핫 vs 언어 직접 비교는 어디에도 없다 |
| 지금까지의 ACT vs SmolVLA 비교는 **판정 불가** — 「ACT ≥ SmolVLA」(§74)는 오프라인 MAE, 「언어 변형 기각」(§94.11)은 §94.17 이 「선택을 못 잰다」 고 스스로 인정한 gt-Δ 지표, SmolVLA 는 시드 1·GIST 없음·청크 50·bf16, ACT 후보는 GIST·청크 100·fp32 | sim §74 · §94.11 · §94.17 | **데이터·분할·배치·증강을 맞춘 한 쌍**을 새로 굽는다 |
| GIST(같은 11단계를 다른 현장에서 찍은 16셋)를 **가중치 고정 30%** 로 섞으면 우리 홀드아웃은 유지, 다른 현장 출발 3/10 → 7~8/10 (ACT 15K, 두 시드). 「섞으면 나빠진다」(§65·66)는 **SmolVLA 사전학습·프레임 비례 혼합**의 희석 결과였다 | sim §94.38.1 · §66.1 | 두 팔 모두 같은 `gist30` 혼합 — 「다양한 데이터에 VLA 가 더 강한가」 도 같이 본다 |
| 실기 실패의 큰 몫은 **출발**(시연 시작 2~2.7 s 기다림 · 시작 장면이 「한 점」 · 그리퍼 state 복사) | docs/notes/2026-10-09-handoff_najy.md §2 · 1008 | 판정에 출발 실패를 따로 센다(모델 탓/실행 층 탓 구분) |

## 1. 맞대기 한 쌍 — 무엇을 같게, 무엇이 다른가
| 항목 | ACT 팔 | VLA 팔 (SmolVLA) | 같음? |
|---|---|---|---|
| 런 | **J14** `exp_all11_c100_gist30_long_s1000` (진행 중) | **J18** `sv_all11_gist30_s1000` (신규) | — |
| 출발 가중치 | 처음부터(비전 백본만 ResNet18 ImageNet — lerobot 0.4.1 기본) | `lerobot/smolvla_base` (비전 동결·expert 만 학습 = 기본값) | 다름 — 이것이 비교 대상 |
| 데이터 | `all11_tr_hot_gist30.json` (우리 11항목 1.0 + GIST 태스크별 합 0.43 → 전체 ≈30%) | 같은 파일에서 `task_onehot` 만 뺀 `all11_tr_nohot_gist30.json` | **같음** (분할·에피소드·가중치·`base_state=zero`·`balance`) |
| 단계 조건 | 원핫 11 (state 27D) | 지시문 — 매니페스트 `task` 문장(GIST 항목도 우리 문장으로 고정돼 있다) | 다름 — 비교 대상 |
| 유효 배치 · step | 4장 × 8 = 32 · 60K (= 1.92M 샘플) | 8장 × 4 = 32 · 60K | **같음** |
| LR | 상수 3e-5 | SmolVLA 기본(peak 1e-4, warmup 1K, 코사인) — **decay 를 60K 로 늘림**(기본 30K 면 뒤 절반이 바닥 lr) | 각 모델 권장값 |
| 증강 | 끔(`image_transforms.enable=false`) | 끔 | **같음** (sv_all11 은 켰었다) |
| 정밀도 | fp32 | **혼합 — 학습되는 expert 96.6M 은 bf16 가중치, 나머지 3.3M 만 fp32** (`--policy.type=smolvla --policy.pretrained_path` 경로의 lerobot 기본, `from_config` 가 `torch_dtype=bfloat16` 을 따른다; `--mixed_precision=no` 는 autocast 만 끈다 — codex 10/10 CPU 측정) | **다름이지만 상관없는 변수** — 사용자 결정(10/10): 「V100 에서 bf16 학습이 어려워 fp32 로 간 것뿐, 가능하면 bf16 으로 맞추고 어차피 성능 차이는 거의 없다」 → (a) lerobot 기본 레시피 그대로(expert bf16), 통제 변수에서 뺀다. 「fp32 같음」 은 10/09 서술 오류 |
| 청크 · 실행 | 100 · exec 60 + `LEROBOT_CHUNK_SMOOTH_TICKS=3` | 50 · `rec`(commit 30 + fade 5, 샘플 4 평균) | 각 모델의 현재 권장 실행 — 다름(§6) |
| 시드 | 1000 | 1000 | 시드 1개씩(사용자 10/09). **ACT 는 s1000 을 미리 정한다** — s2000 이 나중에 더 좋아 보여도 바꾸지 않는다(사후 선택 편향) |
| 공개 이름 | `kiroaiseoul/NAJY_act_all11_c100_gist30_27D_60k_s1000` | `kiroaiseoul/NAJY_smolvla_all11_gist30_60k_s1000` | — |
| 추론 정밀도(실기) | fp32 | **bf16**(`eval_smolvla.sh:144` `--ensemble.amp=bf16`) · 비동기 프로세스 워커 · 노이즈 4샘플 평균 | 다름 — 각자의 배포 스택 |
| 시각 정규화 | VISUAL MEAN_STD | IDENTITY + 512 패딩 | 다름 — 모델 기본값 |
| 추론 지연(로봇 PC 5090 Laptop) | 약 12 ms | 동기 147 ms · 비동기 프로세스 워커 273 ms (실측, exp/01_smolvla_real/RESULT.md) | 21 Hz 안에 둘 다 들어간다(SmolVLA 는 비동기) |

## 2. 굽는 순서 (DGX1 GPU 8장)
| 순서 | 런 | 언제 | 산출 |
|---|---|---|---|
| 1 | J14 (ACT gist30 60K, 두 시드) | **진행 중** — 10/09 17:05 UTC 에 8K, step 0.64 s → 끝 ≈ 10/10 02:20 UTC [계산] | 자동 public + 홀드아웃 출발 표 |
| 2 | **J18 SmolVLA gist30 60K s1000** | **끝 — 10/10 02:20 → 11:29 UTC**(0.51 s/step), **public `kiroaiseoul/NAJY_smolvla_all11_gist30_60k_s1000`**(스냅샷에 `multi_manifest.json` 27항목·task_onehot 0 확인), loss 0.85 → 0.029 | 15K·30K·45K 도 로컬에 있음(`/raid/kiro-ai/outputs/smolvla/sv_all11_gist30_s1000`) |
- J15(ACT GIST 50%)는 이 선정 뒤로 민다 — 선정이 먼저다.
- J18 은 **새 레시피 + 60K** 라 host.md 조건 ④ 에 따라 `/preflight` · codex 검토 뒤 띄운다. 띄우기 전 20 스텝 스모크로 메모리·step 시간을 잰다(V100 fp32 SmolVLA 8장은 안 재 봤다).
- J18 역검증: 로그의 `Weighted sampling active`(우리 1.0 · GIST 0.43 분할) · `num_frames=6,461,644`(J14 와 같아야 한다) · policy type smolvla · chunk 50 · steps 60000 · `scheduler_decay_steps=60000` · 런 디렉터리 `multi_manifest.json` 에 `task_onehot` 0건 · 저장 `config.json` 의 state shape 16. (`train_config.json` 에는 매니페스트 키가 안 남는다 — `train_multi.py:1745`)
- **J18 은 자동 public 이 아니다**(런처가 `push_to_hub=false`, J14 처럼 감시자가 올리지 않는다). 60K 뒤 직접: `uv run python scripts/hub_upload_ckpt.py sv_all11_gist30_s1000 60000 --root /raid/kiro-ai/outputs/smolvla --name NAJY_smolvla_all11_gist30_60k_s1000 --public` → 스냅샷에 `multi_manifest.json` 이 있는지 확인(`eval_smolvla.sh` 가 지시문·`base_state` 를 거기서 읽는다). 업로더의 README 문구(ACT)·launch 줄 검색 경로(`/raid/kiro-ai/logs/act`)는 ACT 고정이라 SmolVLA 에선 틀리게 나온다 — 알려진 오표기.
- 본런 초반은 Monitor 로 step 시간·NaN·OOM 을 본다 — 20스텝 스모크는 recycle(8프로세스×bs4 라 약 250 step 마다 워커 재생성, foundation SmolVLA 런과 같은 설정)·15K 저장·V100 fp32 60K 완주를 대표하지 않는다.

## 3. 실기 회차 — Trossen PC 가 돌릴 목록 — **가능(10/10 11:31 UTC): 두 체크포인트 모두 public** (`NAJY_act_all11_c100_gist30_27D_60k_s1000` · `NAJY_smolvla_all11_gist30_60k_s1000`)
공통: [`docs/notes/2026-10-08-eval_queue.md`](2026-10-08-eval_queue.md) 머리말 그대로(1 에피소드씩 · `DRY_RUN=1` 먼저 · 장면 대조 · e-stop). **같은 장면·같은 시작에서 두 모델을 번갈아**(ACT → SmolVLA → SmolVLA → ACT …) 돌려 시간에 따른 장면·배터리 변화를 상쇄한다.
- ACT: `HOT=<단계>/11 LEROBOT_CHUNK_SMOOTH_TICKS=3 scripts/eval_najy.sh kiroaiseoul/NAJY_act_all11_c100_gist30_27D_60k_s1000 <단계> 60 1` — **`HOT` 필수**(27D 를 repo id 로 부르면 없을 때 `eval_najy.sh:121` 에서 멈춘다). 로그에 `<단계>/11 installed` 확인
- SmolVLA: `POLICY=kiroaiseoul/NAJY_smolvla_all11_gist30_60k_s1000 scripts/eval_smolvla.sh <단계> rec 1` (지시문·`INCLUDE_BASE` 는 체크포인트 매니페스트에서 자동 — `DRY_RUN=1` 출력에서 지시문이 그 단계 문장인지, `0/0 installed` 가 있는지 확인)
- 흔든 시작 B 는 사람이 정한 자리(±15 cm·±15° 안)를 **두 모델에 최대한 같게** 맞춘다(사용자 10/09). 자리를 한 줄로 적어 두면(예: 「15 cm 뒤」) 나중에 같은 자리를 다시 찾기 쉽다.

### 1차 (약 3 h, 모델당 14 ep)
| # | 장면 | 무엇 | 회수 (모델당) | 볼 것 |
|---|---|---|---|---|
| M1 | t05 버리기 | A(시연 자리) | 3 | 성공 · 출발 s · **t04 동작을 했나**(1054 재현 = 조건 실패) |
| M2 | t05 버리기 | B(흔든 자리) | 3 | 같음 |
| M3 | t04 붓기 | A | 3 | 성공 · 출발 s · 흘림 |
| M4 | t04 붓기 | B(흔든 자리) | 3 | 같음 |
| M5 | t03 회전 | A | 2 | 이동 단계 — ∫θ(°) 명령/실측 · 출발 s (SmolVLA 는 이동 단계에서 ACT 이하였다, sim §74) |
- t05 를 먼저 한다: t05 시작 장면 = t04 끝 장면(공유 장면)이라 **「다른 태스크를 초기 비전으로 인식」 이 바로 보이는 자리**다.
- 회차 기록 한 줄(큐 §9 양식) + **실패 분류 한 칸**: `출발 못함` · `다른 단계 동작` · `그리퍼` · `중간 정지` · `기타`.
- **같은 시작끼리 짝으로** 적는다(시작 자리 이름 · ACT 결과 · SmolVLA 결과) — 「둘 다 성공 / 한쪽만 / 둘 다 실패」 가 총합보다 판단에 낫다.
- 판정 제외(장면·자세 불일치·장비)는 **이유와 수치**(자세 오차 rad · 루프 Hz 등)를 같이 적는다 — 제외 여부를 결과를 본 뒤 정하지 않으려고.
- SmolVLA 출발 실패가 몰려 `long` 을 덧돌리면 보조 기록으로만 둔다(같은 조건 비교가 아니다).

### 더 돌릴지
1차 결과를 보고 사용자가 정한다 — 회수를 늘릴지(B 조건 위주), 다른 단계를 더할지.

## 4. 판정 — 사용자가 실기 결과를 보고 정한다 (사용자 10/09: 「판정 규칙은 내가 실제 Eval 돌려서 정한다」)
- 미리 정한 문턱은 두지 않는다. DGX 는 회차 기록을 모아 **모델별 성공 수(A·B 따로) · 실패 분류(`출발 못함` · `다른 단계 동작` · `그리퍼` · `중간 정지`) · 출발 s · 루프 Hz** 를 한 표로 정리해 판단을 돕는다.
- **모델은 섞지 않는다**(사용자 10/09) — 고른 하나로 11단계 전부를 간다. 그래서 이동 단계 t03(M5)도 같은 표에 넣는다.
- 읽는 한계(참고): 모델당 십여 회는 큰 차이만 가른다 — 예를 들어 두 모델의 실제 성공률이 같아도 12회씩이면 성공 수가 4 이상 벌어질 확률이 한쪽에 약 6~8% [이항분포 계산]. 「70% 달성」 판정(B 열 n≥10)과는 별개다.

## 5. 고른 뒤
- **ACT**: 지금 계획(docs/notes/2026-10-08-najy_plan.md G0→G1) 그대로. 조건 무시는 레시피·데이터 쪽 레버로(드롭아웃·경계 데이터·재수집 복구 시연).
- **SmolVLA**: 나머지 단계로 확장. 이동 단계도 같은 모델로 간다.
- 어느 쪽이든 결과는 scoreboard 에 새 열 둘(`act gist30 60K s1000` · `smolvla gist30 60K s1000`)로 남긴다.

## 6. 알려진 차이 · 하지 않는 것
- **청크·실행이 다르다** — ACT 는 청크 100(시연 시작 기다림 2~2.7 s 를 한 청크에 담는 것이 출발의 열쇠였다, §94.31), SmolVLA 는 사전학습 청크 50 + 30 스텝마다 재계획. SmolVLA 를 청크 100 으로 바꾸는 것은 사전학습과 어긋나는 새 레시피라 이번엔 안 한다. 출발 실패가 SmolVLA 쪽에 몰리면 그때 `long`(commit 40) 1회를 덧붙인다.
- **ACT 는 시드 복권이 크다**(J10 10/10 vs A 8/10, GIST 홀드아웃 7 vs 3). 시드 1개 비교라 한 번 진 모델이 「항상 진다」 는 아니다.
- 하지 않는 것: 원핫을 더 세게 넣는 변형 · 120K 장기 학습 · 드롭아웃 0.5 · exec 5 (docs/notes/2026-10-08-najy_plan.md §6). 서드파티(trossen 동작) 데이터 혼합은 변수가 늘어 이번 선정 밖.
- VLA_research 의 LR 노하우(warmup 500 · lr 5e-5)는 **VLM 에서 처음부터 학습** 조건 전용이라 `smolvla_base` 미세조정의 근거가 아니다 — SmolVLA 는 기본 레시피로 간다.

## 7. VLA 후보는 SmolVLA 하나 (사용자 10/09)
- **pi0 / pi0.5 제외** — lerobot 0.4.1 의 pi0 는 LoRA·부분 동결 옵션이 없어 전체 미세조정(약 3.5B)만 되고, openpi 기준 전체 미세조정은 GPU 1장에 > 70 GB(LoRA 는 > 22.5 GB)다. 학습 스크립트에 FSDP 도 없어 V100 32 GB·3090 24 GB 어디에도 그대로는 안 올라간다.
- **VLA-Adapter 제외** — 이식 비용이 크다(16D 인코딩·RLDS 변환·행동 헤드 재학습·로봇 PC 추론 서버 새로). VLA_research 의 결과는 참고로만.

## 8. 결정 기록 (사용자, 10/09)
1. 판정 규칙: 미리 정하지 않는다 — 실기 결과를 보고 사용자가 정한다.
2. 흔든 자리: 두 모델에 최대한 같게 맞추는 것까지.
3. 모델 혼합: 하지 않는다.
4. VLA 후보: SmolVLA 만 (pi0·VLA-Adapter 제외). 시드 1개.
5. (10/10) 정밀도는 통제 변수가 아니다 — SmolVLA 는 lerobot 기본(expert bf16)으로, ACT 는 fp32 로. 가능하면 bf16 으로 맞추되 성능 차이는 거의 없다고 본다. J18 은 그대로 간다.

## 9. codex 설계 검토 처리 (10/09, gpt-5.6-sol · plan 모드)
| 지적 | 처리 | 근거·반영 |
|---|---|---|
| [치명] ACT 실기 명령에 `HOT` 누락 — 27D repo id 는 `eval_najy.sh:67` 에서 `HOT` 이 있어야 원핫을 세우고, 없으면 `:121` 에서 종료 | **수용** | §3 명령 수정. 같은 누락을 `docs/notes/2026-10-08-eval_queue.md` O3·A5, `docs/notes/2026-10-09-handoff_najy.md` §4 에서도 고쳤다 |
| [중요] 판정 문턱(차 ≥4)이 보정 안 됨 · 2차 적응 재검정 · 최종 동률 ACT 귀속 · M5 거부권 비대칭 | **해소** | 사용자 결정으로 사전 판정 규칙을 없앴다(§4). 문턱이 갖는 오판 확률만 참고로 남김 |
| [중요] 짝 설계인데 총합만 씀 | **수용** | §3 에 같은 시작끼리 짝 기록 |
| [중요] 제외 규칙 사전 정의 없음 · 눈가림 | **부분 수용** | 제외 이유를 수치와 함께 적는다(§3). 수치 문턱·판정자 눈가림은 사용자 운용 — 보류 |
| [중요] `long` 덧돌리기의 지위 불명 | **수용** | 보조 기록으로만(§3) |
| [중요] 「fp32 같음」 은 학습만 — 실기 SmolVLA 는 bf16·비동기·샘플 평균, 시각 정규화도 다름 | **수용** | §1 표에 두 행 추가, 질문을 「배포 스택 선별」 로 명시(머리말) |
| [중요] J18 자동 public 아님 · 업로더 ACT 고정 | **수용** | §2 업로드 명령·확인 항목 |
| [참고] 「config 에 task_onehot 없음」 은 무효 검사 | **수용** | §2 역검증을 `multi_manifest.json`·state shape 로 |
| [참고] recycle 주기가 SmolVLA 쪽 2배 잦음 | **보류** | foundation SmolVLA 런이 같은 설정(8프로세스·2000)으로 돌았다. 본런 초반 step 시간으로 판단 |
| [참고] 스모크가 recycle·저장·60K 를 대표 못 함 · 스모크 출력 검사에 pipefail 없음 | **수용** | §2 Monitor 항목. 런처 스모크가 필수 줄 4개를 확인하도록 고침 |
| [참고] 범위 — t04·t05·t03 으로 11단계 선정을 말할 수 없다 | **수용** | 머리말에 「선별」·이후 관문 명시 |
| [참고] 시드 1개 한계 | 이미 §6 | 결론은 「이 두 체크포인트·이 러너」 로 한정 |

## 10. 다음 세션이 할 일 (이 문서를 쓴 DGX_1 세션은 10/09 에 닫는다)
1. **J14 끝(≈10/10 02:20 UTC)** — 감시자가 `…c100_gist30_27D_60k_s{1000,2000}` 을 올리고 홀드아웃 출발 표를 쓴다. sim §94.38.1 아래에 60K 표를 적는다.
2. **J18 투입** — `/preflight` → `SMOKE=1 MIN_FREE_MIB=15000 scripts/launch_sv_gist30.sh`(sim) → 스모크 산출물(`/raid/kiro-ai/{outputs,logs}/smolvla/sv_all11_gist30_s1000_smoke*`) 지우기 → 본런 `MIN_FREE_MIB=15000 scripts/launch_sv_gist30.sh` → 로그 역검증(§2) → sim `multi_server_setup.md` J18 상태 칸 갱신. 본런 초반 Monitor.
3. **J18 60K 끝** → §2 업로드 명령 → 이 문서 §3 과 `docs/notes/2026-10-08-eval_queue.md` §8 상태를 「가능」 으로 → 로봇 PC 에 알린다.
4. 실기 결과가 오면 §4 의 표(모델별 A·B 성공 · 짝 · 실패 분류 · 출발 s · Hz)를 `exp/<번호>_eval_najy_<연월일>/RESULT.md` 에 만들고 scoreboard 에 열 둘을 더한다. 판정은 사용자.
5. 미뤄 둔 것: J15(ACT GIST 50%)는 선정 뒤.

