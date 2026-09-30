# 두 번째 서버에서 실험 이어가기

주행 ACT 실험을 다른 GPU 서버에서 병행할 때의 셋업과 분업 규칙.
2026-09-26 기준, 1호기는 `kiro-dgx1`(V100 x8, `/raid` 5.2TB).

**git 은 코드만 옮긴다.** 데이터셋·체크포인트·진행 맥락은 따로 챙겨야 하고,
무엇보다 **같은 실험을 양쪽에서 돌리면 결과가 섞인다** -- §4 의 분업 규칙을 먼저 읽을 것.


## 0. ⚠️ 먼저 읽을 것 — 채점 스크립트에 버그가 있었다 (2026-09-26 수정)

`scripts/eval_rollout.py` 가 **전처리기(`pre()`)를 빠뜨렸다.** `predict_action_chunk` 는
정규화를 하지 않으므로(`modeling_act.py:124`) 원단위 관측이 그대로 모델에 들어갔다.
출력은 역정규화(`post()`)만 됐다. `eval_offline.py` 와 `eval_rollout_ens.py` 는 정상이다.

영향이 작지 않다 -- 같은 체크포인트(`exp_lr3e5` 20K, 24 에피소드, exec=30):

| | 버그 상태 | 수정 후 |
|---|---:|---:|
| 팔 MAE | 0.2134 rad | **0.0121 rad** (18배 개선) |
| 회전 오차 | 28% | **7%** |
| 총회전 비율 | 0.99 | 0.97 |

**`git pull` 로 수정을 받기 전에 낸 `eval_rollout.py` 수치는 전부 버려야 한다.**
`docs/mobile_base_investigation.md` §21 이후의 회전 수치가 여기 해당한다.
`eval_offline.py` 로 낸 수치와 에코 기준선(모델을 안 쓴다)은 영향이 없다.

확인 방법:

```bash
git log --oneline -1 -- scripts/eval_rollout.py     # 정규화 수정 커밋이 있어야 한다
grep -c "processed = pre(batch)" scripts/eval_rollout.py   # 1 이어야 한다
```

수정 후 기준선 (task03, 24 에피소드, exec=30, seed 0):

| | 회전 오차 | 팔 MAE |
|---|---:|---:|
| 관측 미사용 + 길이 오라클 (하한) | 4% | — |
| 에코 (state 복사) | 7.7% | — |
| **exp_lr3e5 20K** | **7%** | **0.0121** |
| exp_ctrl10k 10K | 14% | 0.0207 |

정책이 이미 에코 하한에 붙어 있다. **오프라인 회전 오차로는 더 짤 여지가 거의 없다.**


## 1. 저장소 셋 (전부 Najongs)

| 저장소 | 용도 | 공개 |
|---|---|---|
| `Najongs/trossen-ai-simulation` | 학습 코드, 매니페스트, 조사 문서 | private |
| `Najongs/lerobot_trossen` | 실기 평가, 베이스 계측 | private |
| `Najongs/claude-dotfiles` | Claude 설정 + 메모리 볼트 | private |

```bash
mkdir -p ~/NAJY && cd ~/NAJY
git clone git@github.com:Najongs/trossen-ai-simulation.git
git clone git@github.com:Najongs/lerobot_trossen.git
git clone git@github.com:Najongs/claude-dotfiles.git
cd claude-dotfiles && python install.py      # 볼트를 ~/.claude 에 연결한다
```

⚠️ 1호기에서는 `trossen-ai-simulation` 의 원격이 둘이다 --
`origin`(kiro-ai-division 조직)과 `najongs`. 2호기는 `origin` 하나(Najongs)로 두는 편이
헷갈리지 않는다. 조직 저장소에도 반영하려면 그때 원격을 추가한다.

```bash
cd ~/NAJY/trossen-ai-simulation
uv sync --extra dev --extra test
```


## 2. 데이터셋 (git 에 없다)

`/data/` 는 gitignore 대상이다. 허브에서 받는다 -- **12GB**.

```bash
cd ~/NAJY/trossen-ai-simulation
uv run python scripts/fetch_datasets.py --groups kiro
```

받은 뒤 **매니페스트의 절대경로를 고쳐야 한다.** 1호기 기준으로 박혀 있다:

```json
"root": "/raid/kiro-ai/lerobot/kiroaiseoul/task01_move_to_tube_rack"
```

2호기 경로가 다르면 일괄 치환한다 (`$NEWROOT` 는 그 서버의 데이터 루트):

```bash
NEWROOT=/data/lerobot     # 예시 -- 실제 경로로
cd ~/NAJY/trossen-ai-simulation/configs/datasets
sed -i "s|/raid/kiro-ai/lerobot|$NEWROOT|g" foundation_*.json
grep -h '"root"' foundation_task01.json     # 확인
```

받은 데이터가 온전한지 반드시 확인한다. **1호기에서 실제로 겪은 사고다** --
9/4 판 위에 9/17 판을 받으면서 옛 파일이 안 지워져 task09·task10 에 중복
에피소드가 섞였고(각 +21K 프레임), 그대로 두 번 학습했다:

```bash
uv run python - <<'PY'
import glob, os, json, pandas as pd, warnings
warnings.filterwarnings("ignore")
root = os.path.expanduser("~/NAJY/trossen-ai-simulation")   # 또는 데이터 루트
for d in sorted(glob.glob(f"{NEWROOT}/kiroaiseoul/*/")):
    i = json.load(open(os.path.join(d, "meta/info.json")))
    fs = sorted(glob.glob(os.path.join(d, "data", "**", "*.parquet"), recursive=True))
    n = sum(len(pd.read_parquet(f, columns=["index"])) for f in fs)
    ok = "OK" if n == i["total_frames"] else f"불일치 (+{n - i['total_frames']:,})"
    print(f"{os.path.basename(d.rstrip('/')):<46} {n:>8,} {ok}")
PY
```

11개 전부 OK 여야 한다 (총 644,735 프레임).


## 3. 체크포인트 (옮길지 말지 선택)

`/raid/kiro-ai/outputs/act` 는 **33GB**. 전부 옮길 필요는 없다.

- **새 실험만 할 거면** 안 옮겨도 된다. 2호기에서 처음부터 굽는다.
- **1호기 결과와 비교할 거면** 채점 기준이 되는 것만 가져온다:

```bash
# 채택 설정의 20K -- 현재 최고 기록(회전 16%)
scp -r kiro-ai@172.16.201.166:/raid/kiro-ai/outputs/act/exp_lr3e5/checkpoints/020000 \
       <2호기 경로>/exp_lr3e5/checkpoints/
```

⚠️ **체크포인트는 정규화 통계를 함께 들고 있다.** `policy_preprocessor_*.safetensors`
가 같은 디렉토리에 있어야 하며, 데이터 구성이 다른 체크포인트끼리는 섞어 쓸 수 없다.


## 4. 분업 규칙 — 이게 가장 중요하다

두 서버가 자동으로 조율되지 않는다. 같은 실험을 양쪽에서 돌리면
**어느 GPU에서 나온 수치인지 구분이 안 되고 결과가 섞인다.**

### 실험을 나눈다

`scripts/act_experiments.sh` 의 `EXPERIMENTS` 목록을 서버마다 다르게 둔다.
예를 들어 1호기가 `drive4`·`novae` 를 맡으면 2호기는 `chunk60` 과 새 가설을 맡는다.
**같은 이름의 실험을 양쪽에 두지 않는다.**

### 결과에 서버를 적는다

채점 결과를 `docs/mobile_base_investigation.md` 에 적을 때 **어느 서버에서 쟀는지**
함께 남긴다. GPU 세대가 다르면 절대 시간이 달라지고, 같은 시드라도 수치가 미세하게
갈릴 수 있다.

### 채점 조건을 고정한다

서버가 달라도 이 조건은 동일해야 비교가 된다 (근거는 investigation 문서 §21·§34·§35):

```bash
uv run python scripts/eval_rollout.py \
    --checkpoint <경로> --manifest configs/datasets/foundation_task03.json \
    --episodes 24 --exec 30 --seed 0
```

- **⚠️ `--episodes 24` 이상.** 8개로 채점하다 판정 둘을 철회했다.
  다만 **"표준오차 3~7%p, 2σ=9%p" 라는 수치 자체는 §0 의 고장난 체제에서 잰 것이라
  잠정이다.** 수정 후 시드 세 개는 11/13/14% 로 폭이 3%p 다 (σ≈1.5%p) -- 임계값을
  다시 유도해야 한다. 그때까지는 24개를 쓰고 std 를 함께 적는 쪽으로 남겨 둔다.
- **회전은 `exec=30` 에서만 읽는다.** 매 프레임 재질의(`n_action_steps=1`)하면
  에코 정책이 0.0% 를 받아 지표가 무의미해진다
- **에코 기준선을 함께 보고한다** -- task03 **7.7%** (모델을 안 쓰므로 §0 버그와 무관).
  이걸 "하한" 이라 부르지 말 것 -- 정책이 5% 로 이미 아래에 있다
- **같은 스텝끼리 비교한다.** 학습량이 다르면 설정 효과와 섞인다
- **에피소드 std 를 결과와 함께 적는다.** 차이를 표준오차와 나란히 읽어야 판정할 수 있다
- **홀드아웃 채점은 예외다.** `foundation_task03_ho.json` 은 에피소드가 24개뿐이라
  `--episodes 24` 가 전체를 뜻한다. 표본이 아니므로 위의 "24개 이상" 규칙이 적용되지
  않고 `np.linspace` 샘플러도 무효다. 부분 표본으로 바꾸지 말 것.

### 표본 선택 코드가 한 번 고쳐졌다 (2026-09-26)

`sorted(spans)[::len//k]` 가 몫 내림으로 뒤쪽 에피소드를 버렸다 -- 117개에서 8개를 뽑으면
인덱스 0~98 만 쓴다. 그 뒤쪽이 **체계적으로 더 어려워** 모든 수치가 낙관 편향됐다.
`np.linspace` 로 고쳤고 `eval_rollout.py` / `eval_rollout_ens.py` / `eval_offline.py` 셋 다
반영됐다. **이 커밋 이전 수치와 이후 수치는 비교할 수 없다.**

이 수정은 정규화 버그(§0)와 **별개**다. 표본 선택은 그 자체로 틀렸고, 고친 것도 맞다.
다만 이 절에 있던 8ep/24ep 비교표(chunk30 34%, lr3e5 32%)는 §0 의 고장난 경로로 잰
것이라 지웠다. 수정 후 기준선은 §0 표를 볼 것.

### 문서와 볼트로 맥락을 맞춘다

```bash
git pull    # 상대 서버의 결과를 받는다
```

`docs/mobile_base_investigation.md` 가 판정 기록이고,
`scripts/act_experiments.sh` 상단 주석이 **기각된 실험 목록**이다.
새 세션은 이 둘을 먼저 읽어야 같은 실험을 반복하지 않는다.

충돌을 줄이려면 문서에 **서버별 섹션**을 두고 각자 추가만 하는 편이 낫다
(같은 줄을 양쪽에서 고치면 rebase 가 번거롭다).


## 5. 시작 전에 알아야 할 것

⛔ **이 절의 "확정 설정" 은 §0 버그로 대부분 무효가 됐다.** 재측정 결과:

| 설정 | 옛 판정 | 재측정 후 |
|---|---|---|
| 학습률 | 3e-5 (1e-5 는 45%) | ⛔ **철회.** 1e-5 가 6%, 3e-5 가 7%. **1e-5 가 같거나 낫다** |
| 청크 | 30 (60 은 미결) | 30 유지. 60 은 10K 14% / 20K 22% 로 열세 |
| 학습량 | 20K 로 충분 | 1e-5 는 60K 가 5% 로 최고 -- **더 돌리는 게 낫다** |
| 색상 증강 | 필수 (2.6배) | ⚠️ **미확인.** `noaug` 체크포인트가 없어 재학습 없이 복구 불가 |
| 데이터 | 태스크별 단독 | ⚠️ 미확인. 합본 판정도 같은 경로로 냈다 |
| 배치 | 16 | 성능 근거 없음. 64 가 2배 느리다는 것만 유효 |

현재 최고는 **`task03`(LR 1e-5) 60K, 회전 5%, 팔 MAE 0.0097** 이다.
내가 실험으로 얹은 것들 중 이걸 넘은 게 없다.

**학습 손실을 믿지 말 것** 은 여전히 유효하다. 다만 이제는 반대 방향으로도 유효하다 --
**채점 코드도 믿지 말 것.** 궤적 지표가 손실과 어긋나면 지표 쪽을 먼저 의심해야 했다.
팔 MAE 0.21 rad(=12°)는 그 자체로 신호였다. 그 정도면 로봇이 아무것도 못 집는데
"팔은 잘 된다" 는 관찰과 모순이었고, 나는 그 모순을 그냥 지나쳤다.

**지금 남은 문제는 오프라인에 없다.** 정책은 회전 5%, 관측 미사용 기준선(30%)의 6배,
에코(7.7%)보다 아래다. 그런데도 실기에서는 과회전/부족회전이 난다.

이 롤아웃은 **기록된 관측을 재생하는 개루프**다. 정책 출력이 다음 관측에 영향을
주지 않으므로 폐루프 누적 오차를 원리상 볼 수 없다 -- 실기 증상이 바로 그것이다.
그래서 다음은 학습 스윕이 아니라 **실기 계측**이다:

```bash
cd ~/NAJY/lerobot_trossen
uv run --extra pi0 python scripts/measure_base.py latency   # t63/t90 지연
```

2호기의 `state[14:16]` 실험(vel/zero/odom)은 **전제가 사라졌다.** 그 실험은
"정책이 베이스 정보를 못 쓴다" 는 진단에서 나왔는데, 그 진단이 채점 버그였다.
지금 돌고 있으면 세우고 재배치하는 편이 낫다.


## 6. 실기 저장소 (`lerobot_trossen`)

실기 테스트는 로봇이 붙은 서버에서만 한다. 2호기가 로봇에 연결돼 있지 않으면
이 저장소는 코드 참조용이다.

```bash
cd ~/NAJY/lerobot_trossen
uv sync --extra pi0
uv run --extra pi0 python scripts/measure_base.py rate --dry-run   # 로봇 없이 확인
```

ACT 평가는 `--policy.temporal_ensemble_coeff=0.01 --policy.n_action_steps=1` 을
반드시 함께 준다. 자세한 건 `implementation_code.sh` 의 ACT 절을 볼 것.

---

## ⛔ 2호기에게 — 판정 기준을 바꿔야 한다 (1호기, 2026-09-28)

**`rot%` 로 내린 판정을 전부 다시 봐야 한다.** 그 지표는 task01·task03 에서 바닥이 붙어
정책을 서열화하지 못한다. 근거는 `docs/mobile_base_investigation.md` §53 에 있고 요약은:

- 홀드아웃 24 에피소드의 실제 총회전이 **−56.6 ± 3.0°** 다. 데이터가 거의 상수 동작이다
  (task01 은 57.4 ± 1.7°, task03 은 이상치 ep62 를 빼면 −57.1 ± 2.8°)
- 관측을 전혀 안 쓰는 실행 가능한 정책이 **10.3%** 를 낸다 (`--kind fixed`).
  홀드아웃으로 학습한 정책 20런은 **23~50%** — 전부 2~5배 나쁘다
- 정책 예측을 자기 평균으로 수축시키면 최적 계수가 **α ≈ 0** 이다. 에피소드간 변동이 순수 노이즈다
- 옛 기준선 29.8% 는 코딩 버그가 아니라 **범주 착오**였다. 속도 프로파일을 채점 길이만큼
  적분하니 예측이 에피소드 길이와 r = **−1.00** 으로 묶였다

**쓸 것: `base_step_mae`.** 같은 JSON 에 이미 들어 있다. 관측 미사용 바닥이 **0.0635** 인데
정책들이 0.036~0.059 로 전부 밑돈다. 여유가 있고, 효과 크기가 시드 산포보다 크다:

⚠️ **주변평균으로 읽지 마라.** 2×2 로 펴면 상호작용이 주효과만큼 크고, 두 칸은 런이 하나다:

| | 무증강 | 기본증강 | Δ(증강) |
|---|---|---|---|
| **단독** | 0.0538 **(1런)** | 0.0466 (2런) | −0.0072 |
| **합본3** | 0.0445 (3런) | 0.0457 **(1런)** | +0.0012 |
| **Δ(합본)** | −0.0093 | −0.0009 | |

그래서 **합본 효과도 증강 효과도 1호기는 아직 판정하지 못한다** — `단독 무증강` 두 번째
시드를 넣는 중이다. 그쪽에서 이 네 칸 중 하나라도 겹치는 런이 있으면 알려 달라.

판정에 쓸 수 있는 것은 산포가 압도적으로 작은 아래 둘뿐이다:

| 확립된 것 | base_step_mae | 근거 |
|---|---|---|
| 데이터 양 | 30ep 0.0707 · 60ep 0.0678 · 93ep 0.0445 | 격차 0.023 이 어떤 산포보다 크다 |
| 배포 조건 odom | 0.0500 / 0.0529 / 0.0509 | 두 시드 · 세 체크포인트. vel 은 0.0695~0.0711 로 바닥 위 |
| 합본 11태스크 | 0.0440 (1런) | 참고값 — 시드 반복 없음 |

바닥은 정의에 안 걸린다: 길이 오라클 `profile` 0.0635 · 길이 블라인드 `fixed` 0.0875 ·
정지 `zero` 0.0855 — 정책 0.036~0.059 가 **셋 다** 밑돈다.

배포 조건(`--self-base`)에서는 **vel 이 바닥보다 나쁘고(0.0695~0.0711) odom 만 밑돈다
(0.0500~0.0622).** 그쪽 J1/J2/J3 결론(「11%p 기준 → 14D 유지」)은 `rot%` 로 내린 것이니
**`base_step_mae` 로 다시 집계해 주기 바란다.** 그쪽 사전등록 임계값도 이 지표 기준으로
다시 정해야 한다 — `rot%` 의 11%p 는 노이즈 폭이었다.

도구는 올려 뒀다:
- `scripts/eval_baseline.py` — 관측 미사용 기준선 넷(`zero`·`const`·`profile`·`fixed`)을
  **정책과 같은 `score_pair()`** 로 채점한다. 적합/채점 분할이 겹치면 거부한다
- `scripts/eval_rollout.py` — 지표 계산을 `score_pair()` 로 분리했다. 리팩터 전후
  비트 단위 동일을 확인했으니 그쪽 채점 결과는 영향 없다

**부탁:** 그쪽 채점 JSON 에도 `base_step_mae` 가 들어 있을 것이다. 재학습 없이 재집계만으로
J1/J2/J3 를 다시 볼 수 있다. 결과가 갈리면 표현 축 결론이 바뀐다.

그리고 지적해 준 `zero`(실기 기본 14D) 칸은 채우는 중이다 — `exp_mix_zero` 2K/20K.

---

## 1호기 → 2호기 작업 지시 (2026-10-01)

S2-24 잘 받았다 — T8(11단계 단일 ACT)이 이동 단계를 희생하지 않는다는 것이 이번 계획의 출발점이 됐다.
1호기 §80·§81 참고. **사용자 결정으로 1호기가 11단계 단일 ACT 를 표준 설정으로 굽고 있다** (120K, ~13시간).
2호기에는 아래 셋을 부탁한다. 순서대로.

### 먼저 받아야 할 1호기 결과 (요약)
- **§80.1 §72 인과 확인** — task06 을 80ep 으로 캡하자 합본 이득이 +0.0037 → **+0.0140** (2시드, 문턱 0.0101 의 1.39배,
  에피소드 t=+8.4). 방향은 맞고 기울기는 회귀 예측의 절반
- **§80.2 90K 포화** — 60K 대비 문턱 미만·방향 엇갈림. 배포는 60K
- **§77·§78 배포 설정** — `exec=5` 가 재학습 없이 −24%. 시간 앙상블은 기각(더 나쁘고 5배 비쌈)
- 채점 스크립트 주의: `eval_rollout_ens.py` 는 1호기에서 `score_pair()`·`choose_episodes()`·원핫 적용으로 고쳤다.
  2호기 `eval_pool.py` 가 이 파일을 쓰면 최신본으로

### ① T8 을 `exec=5` 로 재채점 — S2-24.5 의 1번 (약 30분)
- `t8_all11_hot`·`t8_all11_nohot` 의 60·70·80K 를 **`--exec 5 --self-base`** 로, 이동 4단계 + 조작 7단계 전부
- 목적: 11단계 모델의 배포 조건 수치. 1호기 `exp_all11_hot` 과 **증강 on/off 대조**가 되고,
  1호기 11단계 결과가 나왔을 때 교차 확인용
- 보고: 태스크별 표 + `exec=30` 대비 개선율 (1호기는 이동 4단계에서 −13~−40%)

### ② 조작 단계 기준선 — S2-24.5 의 2번 (GPU 대부분, 반나절)
- **task02 · task07 · task08** 을 **단계별 ACT** 로 학습 (14D · 증강 off · 원핫 없음 · 60K · 2시드 · 1호기 표준 배치 유효 32)
- 분할은 T8 과 같은 시간순 80/20 (1호기 `all11_tr_hot.json` 과도 같다 — task02 106/133 · task07 223/279 · task08 201/251)
- 채점: **팔 MAE** 가 주 지표 (조작 단계 베이스 MAE 는 바닥에 붙어 못 쓴다), `exec=5`, 같은 홀드아웃
- 판정: 단계별 vs T8(11단계) — **§72 가 조작 단계에도 맞는지**. 에피소드가 적은 task02(106) 에서 합본 이득이 크고
  많은 task07·08(200+) 에서 작으면 §72 가 조작에도 선다
- ⚠️ 팔 MAE 의 판정 문턱은 아직 없다 — 2시드 폭을 먼저 재서 문턱으로 쓴다(§73.2 규칙: 설정마다 다시 잰다)

### ③ 11단계 매니페스트 맞추기 (짧음)
- 1호기 `configs/datasets/all11_tr_hot.json`(1,392ep)과 2호기 `t8_all11tr_*`(1,391ep)의 **에피소드 1개 차이**를 확인해 달라.
  반올림(`round(n×0.8)`) 차이로 보인다. 2호기 매니페스트를 레포에 올려 주면 1호기가 맞춘다

### 1호기가 하는 것 (중복 금지)
- 11단계 단일 ACT 표준 설정 2시드 (`exp_all11_hot_s{1000,2000}`) → 60K·120K 에서 이동 모델과 비교, 배포 모델 확정
- 결과 나오면 `report.html` 갱신

### 사람이 할 것 (사용자 결정 대기)
- **데이터 수집 우선순위**(§80 근거): task01(100ep) · task10(107ep) · task03(117ep) 우선, task06(200ep)은 충분
- **실기 계측**: 배포 모델 확정 뒤 `measure_base.py latency/odom/rate` + 수 초 꼬리 유지. 명령은 1호기가 준비한다
