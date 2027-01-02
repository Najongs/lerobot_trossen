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
- 결과 나오면 `report.html` 갱신 (지금 자리 `exp/03_act_base_diagnosis/` — 더 고치지 않는다)

### 사람이 할 것 (사용자 결정 대기)
- **데이터 수집 우선순위**(§80 근거): task01(100ep) · task10(107ep) · task03(117ep) 우선, task06(200ep)은 충분
- **실기 계측**: 배포 모델 확정 뒤 `measure_base.py latency/odom/rate` + 수 초 꼬리 유지. 명령은 1호기가 준비한다

## 1호기 → 2호기 작업 지시 (2026-10-06)

S2-27 로 2호기 실험은 마무리됐지만, 10/06 실기에서 새 문제가 나와 다시 부탁한다. 배경은 1호기 §87·§88·**§89** 와
lerobot_trossen `exp/09_eval_najy_20261006/RESULT.md`. 한 줄로: **11단계 모델은 원핫이 아니라 카메라·팔 자세로 단계를 정한다** —
실기에서 task05 자리에 원핫 5/11 을 줬는데 task04 동작을 했고, §89 진단에서 인접 경계 10곳 중 9곳이 같다(두 시드).
다음 학습 대책(§89.3)을 정하려면 아래 셋이 필요하다. 순서대로. 셋 다 학습 없음 — ①은 GPU 1장 몇 분, ②③은 CPU 위주.

### ① T8 에 같은 진단 — 증강이 원핫 의존을 키우나 (GPU 1장, 각 ~5분)
- 도구: `scripts/stage_cond_diag.py` (이 커밋에 추가). 체크포인트 `pretrained_model` 경로와 `--data-root /home/sandia/NAJY/runs/lerobot` 을 준다.
  원핫 K 는 `<output_dir>/multi_manifest.json` 에서 읽는다(학습 런이면 자동으로 찾는다). 홀드아웃은 `configs/datasets/all11_task*_ho_hot.json`(1호기 분할, 2호기도 같은 것 — S2-25).
- 대상: `t8_all11_hot` 80K (증강 **on**, M1 과의 유일한 큰 차이) · `t8_all11_nohot` 80K (img/state 참고치 — hot_* 열은 자동 생략)
- 보고: §89.1 과 같은 표 + **hot/img 비가 M1(0.2~1.2)보다 커졌는가**. 커졌으면 「영상 증강이 원핫 의존을 키운다」 → 대책 ③ 의 싼 변형(증강 on 재학습)이
  후보 1순위가 된다. 안 커졌으면 ③ 의 「일부 마스킹」 수준으로는 부족하다는 뜻.
- ⚠️ 기본 `--window 45 --per-side 48` 그대로 (M1·M2 와 같은 조건이어야 비교된다)

### ② 학습 데이터의 실제 fps — 30 인가 약 21 인가 (CPU, 짧음) — **10/06 저녁 축소: 확인용**
- **로봇 PC 가 답했다(§90)**: 같은 로봇의 teleop 루프가 target 30 에서도 21.4 Hz, 실기 task03 성공 회전 −85° 가 20.4 Hz 환산과 맞는다 → 결론은 **20~21 Hz 쪽**.
  여기서는 데이터 쪽 반례가 없는지만 본다 — (a) timestamp 가 1/30 합성인지, (b) mp4 컨테이너 fps·프레임 수. (c) 영상 기반 속도 추정은 생략. 보고는 한 줄이면 된다.
- 11개 데이터셋 `info.json` 은 fps 30 인데, 로봇 PC 의 녹화 루프는 약 21 Hz 였다(10/02 실측 20.9~21.1). 타임스탬프가 합성값이면 fps 30 표기는
  틀리고, 명령 적분 회전량이 task03 −57°(30 기준) 가 아니라 **−81°(21 기준)** 가 된다 — 실기 이동 단계(D) 판정에 바로 쓰인다.
- 볼 것: (a) `data/*.parquet` 의 `timestamp` 간격이 정확히 1/30 로 합성됐는지(실녹화면 지터가 있다), (b) `videos/*.mp4` 의 컨테이너 fps·프레임 수와
  parquet 프레임 수 대조(`ffprobe`), (c) task03 에피소드 하나에서 영상 프레임 간 장면 변화량으로 실제 회전 속도 추정 → 30/21 중 어느 쪽과 맞나.
- 보고: 데이터셋별 결론 한 줄 (30 / 21 / 판정 불가) + 근거. 2호기 데이터 사본은 1호기와 같은 것이라(S2-19) 결론이 그대로 쓰인다.

### ③ 단계 시작·끝 장면이 얼마나 서로 닮았나 — 11×11 전부 (CPU 또는 GPU 1장, 반나절 이내)
- §89 는 **인접** 경계만 봤다. 원핫만으로 갈라야 하는 쌍이 인접 말고 또 있는지(예: task07·09 는 둘 다 냉장고 앞, task02·05 는 둘 다 튜브 랙 앞) 목록이 필요하다.
- 방법 제안: 각 단계 홀드아웃의 시작 1.5초·끝 1.5초 프레임(`stage_cond_diag.load_side` 재사용)에서 cam_high(필요하면 손목 둘도) 를 ImageNet ResNet18 특징(또는 32×32 축소 픽셀)으로
  바꾸고, 22개 묶음(11단계 × 시작/끝) 사이 평균 거리 행렬 + 팔 state 12관절 평균 거리 행렬. 같은 묶음 안 거리를 1 로 정규화.
- 보고: 두 행렬(표)과 「묶음 안 거리의 1.5배 이내로 가까운 서로 다른 단계 쌍」 목록. 이 목록이 대책 ①(경계 증강)의 **어느 경계에 합성 라벨을 넣을지** 를 정한다.

### 1호기가 하는 것 (중복 금지)
- M1·M2 진단 완료(§89). 대책 ①~③ 설계 → 사용자 승인 → 1호기 8장으로 학습
- 로봇 PC 실기 원자료가 오면 실패 회차 프레임을 같은 체크포인트에 넣어 재현 (HANDOFF §2.3)

### 사람이 할 것 (사용자 결정 대기)
- 실기 D(이동 단계) 진행 — ② 의 fps 결론이 나오기 전엔 회전량 판정을 보류
- 데이터 추가 수집 여부 (최대 레버, overview §4.3)
- 2호기 T8 체크포인트를 1호기로 옮길지 — ① 결과가 「증강이 레버」 로 나오면 옮길 가치가 생긴다

## 1호기 → 2호기 작업 지시 (2026-10-07) — 재학습 변형 2런 + 채점

> **보류 (2026-10-06 밤, 사용자)**: 2호기는 다른 사람이 쓰고 있어 당분간 사용 불가. 아래 변형 2런 + 대조군은 **1호기 큐**로 옮긴다 —
> 본선 `exp_all11_tph_s{1000,2000}` 이 끝난 뒤(≈10/07 오전 UTC) 1호기 8장에서 순차: ① `exp_all11_ctrl_s1000`(새 task06·플래그 off, 효과 귀속용 대조군)
> ② `exp_all11_tph_aug_s1000`(증강 on) ③ `exp_all11_tph_c100_s1000`(chunk 100). 각 4×8 ≈ 12 h, 둘씩 병렬 가능. 2호기가 풀리면 이 절대로 재배분.
> 10-06 지시 ①(T8 진단)·③(장면 유사도)도 같이 보류 — T8 체크포인트는 2호기 로컬에만 있어 1호기에서 대신할 수 없다.


배경은 1호기 §89~§93 과 승인된 계획(§94 에 요약 예정). 한 줄로: 11단계 단일 ACT 를 **데이터 쪽 변경 셋**으로 재학습한다 —
`trim_idle`(앞쪽 정지 구간 잘라냄) · `pad_hold`(끝을 넘는 청크를 「머물기」 로 감독) · `progress`(action 17번째 칸 = 진행도 0→1).
1호기가 본선 2시드(`exp_all11_tph_s{1000,2000}`)를 굽고, 2호기는 **같은 레시피의 변형 2개**를 맡는다. 10-06 지시 ①(T8 진단)·③(장면 유사도)은 그대로, ②(fps)는 확인용.

### 0. 받기·준비
- `git fetch najongs && git merge --ff-only najongs/main` 으로 레시피 커밋(`scripts/train_multi.py` 플래그 3, `configs/datasets/all11_tr_hot_tph.json`, `scripts/data_audit.py`, `scripts/progress_check.py`, `scripts/judge_all11.py`)을 받는다. 커밋: `253cbbf`(레시피)·`28fa881`(매니페스트·채점) 이후 — `najongs/main` 최신을 받으면 된다.
- **task06 데이터셋이 바뀌었다(사용자, 10/06)**: `kiroaiseoul/task06_pickup_beaker_and_move_to_refrigerator`(200ep) 대신 새로 쌓은 것을 합친
  **`kiroaiseoul/task06_task06-2_pickup_beaker_and_move_to_refrigerator_14D_new_2`**(허브 public, v3.0, 237ep·183,421 프레임, 2.9G, action 16D, **observation.state 14D** — 베이스 2칸 없음).
  2호기도 내려받아야 한다: `HF_HOME=/home/sandia/NAJY/runs/hf $PY -c "from huggingface_hub import snapshot_download as s; s('kiroaiseoul/task06_task06-2_pickup_beaker_and_move_to_refrigerator_14D_new_2', repo_type='dataset', local_dir='/home/sandia/NAJY/runs/lerobot/<구조에 맞는 경로>')"`.
  14D state 는 `train_multi.py` 가 `base_state=zero` 일 때 16D 로 zero-pad 한다(레시피 커밋에 포함). 분할(train/holdout 에피소드)은 1호기 매니페스트를 그대로 쓴다.
- **데이터 루트 구조 확인**: `ls /home/sandia/NAJY/runs/lerobot` — `kiroaiseoul/<repo>` 인지 `<repo>` 인지 문서끼리 어긋난다(§2 의 sed 는 `/raid/kiro-ai/lerobot` 만 바꾸고, `stage_cond_diag.py --data-root` 는 `<root>/<repo>` 를 찾는다). 확인 뒤 **레포 밖** `~/NAJY/runs/manifests/` 에 root 를 치환한 매니페스트 사본을 둔다(레포 안 sed 는 git 충돌).
- **먼저 `data_audit.py`** 를 사본 매니페스트로 돌려 1호기가 §94 에 적은 숫자와 같은지 대조(총 프레임·데이터셋별 전/후 프레임·드롭 목록·action shape [17]·stats action mean[16]=0.5 std[16]≈0.2887·is_pad 전부 False·state 14D 패딩 1개). 다르면 학습 전에 보고.

### 1. 학습 — 변형 2런 (각 2장 × 배치 16 = 유효 32, 120K, save 15K, 시드 1000, fp32)
| 런 | 1호기 본선과의 차이 | 왜 |
|---|---|---|
| `t10_all11_tph_aug` | `--dataset.image_transforms.enable=true`(std) | §61 「증강 효과 없음」 은 MAE 기준이었다. 출발 강건성(P2)·원핫 의존(P1)에 증강이 듣는지는 미측정 |
| `t10_all11_tph_c100` | `--policy.chunk_size=100 --policy.n_action_steps=100` (배포는 exec 30) | 단계 전문가(chunk 100)가 자세 0.72 어긋나도 출발한 차이 후보 중 하나 |
| `t10_all11_ctrl` (셋째, 앞 둘 중 하나가 끝난 GPU 2장에서) | **새 task06 데이터 + 플래그 전부 off** — `all11_tr_hot_tph.json` 사본에서 `trim_idle/pad_hold/progress/progress_start` 를 지운 매니페스트(task06 두 항목·weight 0.5 는 유지) | codex 지적(§94.2): M1 과는 플래그 외에 task06 데이터도 달라 효과를 플래그에 귀속할 수 없다 → 같은 데이터·플래그만 끈 대조군 |
명령은 1호기 템플릿(아래)에서 경로·venv 만 치환. `accelerate` 실행 파일이 venv 에 없으면 `$PY -m accelerate.commands.launch`.
```bash
cd /home/sandia/NAJY/trossen-ai-simulation; PY=/home/sandia/NAJY/runs/venv/bin/python; MAN=/home/sandia/NAJY/runs/manifests
export HF_HOME=/home/sandia/NAJY/runs/hf HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0,1 nohup $PY -m accelerate.commands.launch --multi_gpu --num_processes=2 --mixed_precision=no --main_process_port=29951 \
  scripts/train_multi.py --multi.manifest=$MAN/all11_tr_hot_tph.json --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false --policy.chunk_size=30 --policy.n_action_steps=30 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=true \
  --batch_size=16 --save_freq=15000 --steps=120000 --wandb.enable=false --seed=1000 \
  --output_dir=/home/sandia/NAJY/runs/outputs/t10_all11_tph_aug >> /home/sandia/NAJY/runs/logs/t10_all11_tph_aug.log 2>&1 &
# c100: GPU 2,3 · 포트 29952 · image_transforms.enable=false · --policy.chunk_size=100 --policy.n_action_steps=100
```
역검증(「먹었다」): 로그에 데이터셋별 `[trim_idle −x frames]…[progress → action 17D]` 줄 · `num_learnable_params` 가 T8 류 16D 모델 + **1,025** · 첫 체크포인트 `config.json` 의 `output_features.action.shape == [17]` · `<output_dir>/multi_manifest.json` 11항목에 플래그 3개 true.

### 2. 채점 — 체크포인트마다(최소 60K·120K), 1호기와 같은 표
| 지표 | 도구 (`--data-root` 있음 표시) | 1호기 M1 기준 |
|---|---|---|
| 출발 지도 | `scripts/stage_start_check.py --checkpoint … --data-root <DR>` | 정지 예측 M1 20~40% → 목표 ≤10%, t03 θ 부호 일치 M1 29% → ≥70% |
| 끝 정지율 | `scripts/end_stationary_check.py <ckpt> [30]` (ROOT 하드코딩 — 2호기 경로로 고쳐 쓰고 diff 는 보내지 말 것) | M1 0~100% → ≥90% |
| 진행도 | `scripts/progress_check.py --checkpoint … --data-root <DR> --out …` | MAE ≤0.10 · 재현율 ≥0.9 · 오검출 ≤5% · midstop 따로 |
| 원핫 비 | `scripts/stage_cond_diag.py --checkpoint … --data-root <DR>` | hot/img 가 M1(0.2~1.2)보다 커졌는지 — 보고만 |
| 추종 정확도 | `scripts/eval_rollout.py --manifest $MAN/all11_<task>_ho_hot.json --episodes 24 --exec 30 --seed 0 --self-base` ×11 → `scripts/judge_all11.py` | 이동 base_step_mae 문턱 0.0101 · 조작 arm_mae ≈0.007. **exec 30 끼리만** 비교(기존 A11_* 는 exec 5) |
보고: 변형별 표 5줄 + 1호기 본선과 나란히. 서버 차이(§73.1 +0.0021)는 문턱의 0.3배라 섞어 읽어도 된다.

### 1호기가 하는 것 (중복 금지)
본선 2시드 학습·채점, 체인 러너(lerobot_trossen), 단계 파라미터(`configs/chain/stage_params.json`), 실기 라벨로 채점 검증.

## 1호기 → 2호기 작업 지시 (2026-10-07 추가) — 체크포인트 허브 업로드 (사용자 지시, 학습 없음·GPU 불필요)

2호기가 **다른 사람이 쓰는 중**이라도 이건 CPU·네트워크만 쓰는 일이라 끼어들 수 있다. 1호기에서 「VLM(언어 조건)이 단계를 고르나 / 장면 변화에 더 둔감한가」 를
**새 지표(출발 지도·원핫/지시문 교환·끝 정지, sim §89~§94)** 로 재려면 2호기 로컬에만 있는 SmolVLA 11단계 체크포인트가 필요하다. §74·S2-24 의 「ACT 가 같거나 낫다」 는 추종 MAE 기준이라 이 질문엔 답이 안 된다.

### 올릴 것 (우선순위 순)
| # | 2호기 경로 (S2-27.3) | 허브 repo id (private 로) | 왜 |
|---|---|---|---|
| 1 | `/home/sandia/NAJY/runs/outputs/sv_all11/checkpoints/<마지막 step>/pretrained_model` (+ 그 런의 `multi_manifest.json`·학습 명령을 적은 메모) | `kiroaiseoul/NAJY_smolvla_all11_<step>` | 언어 조건 11단계 SmolVLA — 지시문 교환 진단의 대상 |
| 2 | `.../t8_all11_hot/checkpoints/080000/pretrained_model` (+ `multi_manifest.json`) | `kiroaiseoul/NAJY_act_all11_hot_aug_80k_t8` | 증강 on ACT — 「증강이 원핫 의존·출발을 바꾸나」 의 공짜 데이터 포인트(10-06 지시 ①을 1호기가 대신 돌릴 수 있게) |
| 3 (있으면) | `sv_all11` 의 중간 체크포인트 하나(예: 절반 step) | `kiroaiseoul/NAJY_smolvla_all11_<step>` | 학습 진행에 따른 변화 비교 |

### 방법 (2호기, venv `~/NAJY/runs/venv`)
```bash
# 쓰기 토큰은 사용자가 따로 전달한다 — 레포·문서·로그에 절대 적지 말 것. 환경변수로만:
export HF_TOKEN=<write token>
PY=/home/sandia/NAJY/runs/venv/bin/python
$PY - <<'EOF2'
from huggingface_hub import HfApi, create_repo
api = HfApi()
for local, repo in [
    ("/home/sandia/NAJY/runs/outputs/sv_all11/checkpoints/<STEP>/pretrained_model", "kiroaiseoul/NAJY_smolvla_all11_<STEP>"),
    ("/home/sandia/NAJY/runs/outputs/t8_all11_hot/checkpoints/080000/pretrained_model", "kiroaiseoul/NAJY_act_all11_hot_aug_80k_t8"),
]:
    create_repo(repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=local, repo_id=repo, repo_type="model")
    print("uploaded", repo)
EOF2
```
- `multi_manifest.json` 은 `pretrained_model` 옆이 아니라 런 디렉터리에 있다 — 같은 repo 에 `upload_file(path_or_fileobj=…/multi_manifest.json, path_in_repo="multi_manifest.json")` 로 함께 올린다(1호기 채점 도구가 K·플래그를 거기서 읽는다).
- 끝나면 이 절 아래에 「올림: <repo id> @ <step>, <날짜>」 한 줄 + SHA256(`sha256sum model.safetensors`) 을 적어 push. 1호기는 그걸 보고 받는다.
- 용량: SmolVLA ~1.8 GB, ACT ~0.6 GB [추정]. `upload_folder` 는 재시도 가능.

### 1호기가 받은 뒤 할 것
`stage_cond_diag` 의 원핫 교환 자리에 **지시문 교환**(단계 k+1 프레임에 단계 k 의 task 문자열)을 넣은 변형으로 hot/img 에 해당하는 「지시문/영상 비」 를 내고, 출발 지도·끝 정지율을 같은 홀드아웃에서 잰다. 결과는 §94 에.

### 2호기 완료 (2026-10-07) — 세 개 모두 **public** (처음엔 private 으로 올렸다가 사용자 허락으로 전환), 허브 LFS sha256 = 로컬 `sha256sum model.safetensors` 일치 확인
- 올림: `kiroaiseoul/NAJY_smolvla_all11_30000` @ 30000 (sv_all11 마지막), 2026-10-07 — `7a922905f4c5f9f676bd5a68049f77a8bb7e014f2e5c13e1b396cf0b26e6f626`
- 올림: `kiroaiseoul/NAJY_act_all11_hot_aug_80k_t8` @ 80000 (t8_all11_hot 마지막), 2026-10-07 — `aa5c23df1d368e2569f239de790b27db760f8234d42df4f80cd69d11007f90de`
- 올림: `kiroaiseoul/NAJY_smolvla_all11_15000` @ 15000 (sv_all11 절반), 2026-10-07 — `5d8342955ae44f80a60267b7b00c41fd015c1707a6921f555b862ff148bb5016`
- 각 repo: `pretrained_model/` 내용(config·model·전후처리기·train_config) + 루트 `multi_manifest.json` + `README.md`(학습 설정 메모).
- 주의: **sv_all11 은 원핫 없음 — 매니페스트 `t8_all11tr_nohot`, task 문자열(언어) 조건**이다. t8 은 원핫 11(`task_onehot`), 증강 on, 단일 GPU 배치 32, seed 1000. 둘 다 같은 학습 분할 1391 ep, `base_state=zero`, lerobot 0.4.1.

## 1호기 → 2호기 작업 지시 (2026-10-07 저녁) — GPU 가 비면: 드롭아웃 비율 변형 · 4라운드 둘째 시드 · 오프라인 진단 (우선순위 순)

**지금까지의 결론 (받은 뒤 먼저 읽을 것: `docs/mobile_base_investigation.md` §94.9~§94.14)** — 「원핫을 더 잘 주면 쓴다」 변형 넷이 전부 같은 답이었다:
1라운드 tph(출발 P2 만 해결) · 2라운드 ENV 토큰(60K 에서 ENV 교환 효과 0.000~0.003 → 60K 에서 중단) · 2호기 T8 증강(원핫 민감도 M1 과 동급) · 2호기 SmolVLA(지시문에 민감하나 단계 선택은 아님).
**3라운드 = 영상 모달리티 드롭아웃 `dropall30`**(세 카메라를 한 번의 동전으로 30% 가림, §94.10·§94.14)을 1호기 8장에서 돌리는 중(07:26 UTC 시작, 120K ≈ 19:30 UTC).
15K 중간값(§94 뒤에 적는다): state 경로 원핫 민감도(`stage_cond_diag --swap-carrier state` 의 `hot_swap`)가 2라운드 15K 대비 공유 경계에서 1.5~4배 올랐고 영상 민감도는 내려 몇 경계는 대등 — **방향은 맞고 크기는 아직 작다.** 그래서 2호기가 맡을 것은 **비율 변형**과 **4라운드(경계 충돌 샘플) 둘째 시드**다.
실기(로봇 PC, 10/07): 러너 bring-up ①~④ 전부 통과, M1 은 1·2·3 단계를 못 함(출발 안 함·망설임) — 체인 완주는 새 모델 뒤. 로봇 PC 요청 둘(시그널 표기·이동 단계 거짓 완료)은 1호기가 고쳐 push 했다.

### 0. 받기·준비 (위 10-07 지시 §0 과 같다 — 데이터 루트·매니페스트 사본·`data_audit` 대조)
- `git fetch najongs && git merge --ff-only najongs/main`. 필요한 커밋: `eede394`(image_dropout) · `d2007ea`(진단 3종 언어 조건 — SmolVLA 를 다시 잴 일이 있으면 **noise 를 clone 해서 넘기는 판**이다, §94.11 함정) · `6820c04`(stage_params) · 그리고 **`boundary_hold` 커밋 `50af214`**(아래 B, §94.15 — `configs/datasets/all11_tr_hot_tph_env_dropall30_bh.json` 과 `scripts/launch_tph_env_drop_bh.sh` 가 있으면 받은 것).
- 매니페스트 사본(root 치환)은 **네 개**: `all11_tr_hot_tph_env_dropall30.json` · `all11_tr_hot_tph_env_dropall50.json`(이 커밋) · `all11_tr_hot_tph_env_dropall30_bh.json` · 홀드아웃 `all11_task*_ho_hot.json` 11개.
- **`data_audit.py` 먼저**: dropall50 사본으로 ⑨ 가 세 카메라 각각 ≈0.5(200 샘플 중 ~100, 같이 가려짐)·총 프레임 506,039·`num_learnable_params` 불변인지. bh 사본은 ⑩(§94.15 의 숫자와 같은지). 다르면 학습 전에 보고.
- GPU 배치는 10-07 지시 §1 템플릿 그대로(2장 × 배치 16 = 유효 32, fp32, save 15K, 120K). 1호기 3라운드와의 차이는 **매니페스트와 배치 분할뿐**이어야 한다 — `--dataset.image_transforms.enable=false`, lr 3e-5, chunk 30.

### A. `t11_all11_dropall50_s1000` — 드롭아웃 비율 0.5 (2호기 전용, 1호기는 안 한다)
- 매니페스트 `all11_tr_hot_tph_env_dropall50.json` = dropall30 과 `image_dropout {"all": 0.5}` 만 다름(실측 diff).
- 왜: §94.10 의 0.3 은 추정값. 15K 신호가 「방향은 맞고 크기는 작다」 라 비율을 올렸을 때 원핫 민감도가 더 오르는지, 추종(P3)이 얼마나 무너지는지가 다음 결정(0.3 유지 / 0.5 / 중간)을 가른다.
- 포트 29971, 출력 `~/NAJY/runs/outputs/t11_all11_dropall50_s1000`, 로그 같은 이름.
- 역검증: 로그 `[image_dropout all p=0.5]` 12줄 · `num_learnable_params = 51,600,785`(2·3라운드와 동일) · `dataset.num_frames = 506,039`.

### B. ~~`t11_all11_dropall30_bh_s2000`~~ — **없음 (10/07 15:05 UTC 결정: 1호기가 3라운드를 60K 에서 끊고 bh 두 시드를 8장에 띄운다, §94.18).** 2호기는 A(dropall50)·C·D 만. bh 결과가 §94 에 적히면 그때 다음 변형을 다시 배정한다
- 매니페스트 `all11_tr_hot_tph_env_dropall30_bh.json` = dropall30 + `boundary_hold 0.5`(task06 ti1 항목만 0). 설계는 §94.15: `trim_idle` 이 버리는 k+1 에피소드의 앞쪽 정지 프레임(공유 장면 + 정지)을 **직전 단계 k 의 원핫**으로 재라벨해 「머물기·진행도 1」 샘플로 되살린다 — 학습 데이터에 없던 「같은 장면, 다른 원핫 → 다른 행동」 충돌을 만든다. 단계 1 의 직전은 11 [추정: task11 끝 장면 = task01 시작 장면].
- **1호기가 §94.16 에 「s1000 투입」 을 적기 전엔 띄우지 마라** — 3라운드 결과를 보고 4라운드 매니페스트가 바뀔 수 있다(예: dropall50 + bh). 적힌 뒤 같은 매니페스트의 s2000 을 띄운다. 포트 29972.
- 역검증: 로그 `[boundary_hold …]` **12줄**(ti1 항목은 `f=0 → +0` 으로 같이 찍힌다 — 11줄만 세면 오독) · `num_learnable_params` 51,600,785 불변 · `num_frames` = **527,483**(코어 506,039 + hold 21,444, §94.15 실측). 구현 커밋 `50af214`.

### C. 채점 — A·B 체크포인트마다 15K·60K·120K (10-07 지시 §2 의 표, 전부 홀드아웃)
판정선은 §94.10: **`stage_cond_diag --swap-carrier state` 와 `env` 의 `hot_swap` 절대값**을 1호기 3라운드 같은 스텝과 나란히(1호기 수치는 §94 에 적는다), 분모 `img_swap` 을 같이 적어라 — 비율(hot/img)만 보면 분모 감소에 속는다. 보조: `end_stationary_check` 끝 정지율 ≥90% · `progress_check` 재현율 ≥0.9 · `judge_all11`(exec 30, 24ep×11) 로 추종이 3라운드보다 나빠진 단계 수. 15K 는 cond_diag 3종(both/state/env)만 먼저 보고해도 된다(1호기도 그 순서).

### D. GPU 없이 — M1 task02 「망설임」 오프라인 진단 (로봇 PC 10/07 요청, 선택)
실기에서 M1 이 task02 시작 장면(랙 앞 빈손)에서 다가갔다 물러났다를 반복하고(관절당 방향 반전 1.6/s, L3·R3 ≈2 Hz) 그리퍼를 안 열었다(명령 최대 0.011~0.019, 시연은 0.041). 홀드아웃 task02 시작 24ep 의 처음 3 s(63틱, exec 30 이면 청크 3개)에서 M1·TPH 120K·3라운드 15K 의 **연속 청크 간 방향 반전율**(틱 t 와 t+30 의 청크가 같은 관절에서 부호가 바뀌는 비율)과 **그리퍼 명령 최대값**(action[6]·[13])을 시연과 비교하는 작은 스크립트(`scripts/stage_start_check.py` 의 `predict_first` 재사용). 실기의 2 Hz 왕복이 오프라인에서도 보이면 모델 쪽(청크 간 불일치) 근거가 되고, 안 보이면 실기 관측(장면·자세)의 문제다. 결과는 표 한 장 + `/home/sandia/NAJY/runs/eval/` JSON.

### 하지 말 것
- 1호기와 같은 런(`dropall30` s1000/s2000, bh s1000)을 띄우지 마라. T8·SmolVLA 추가 학습도 하지 마라(판정 끝, §94.11·94.12).
- `uv sync`/`pip install` 로 venv 를 바꾸지 마라. 토큰·비밀번호를 레포에 적지 마라(허브 업로드 토큰은 사용자가 따로).
- 채점 도구에 ACT 가 아닌 정책을 넣을 때는 `--seed` 와 noise clone 판(`d2007ea` 이후)인지 확인.

### 보고
`docs/multi_server_setup.md` 이 절 아래에 「2호기 완료 (날짜)」 로 A·B 의 역검증 숫자·C 표·D 표를 적고 push. 체크포인트는 허브(private, `kiroaiseoul/NAJY_act_all11_dropall50_120k`, `…_dropall30_bh_s2000_120k`)로 — 10-07 추가 지시의 방법 그대로.

### 2호기 완료 (2026-10-07) — D. M1 task02 「망설임」 오프라인 진단 (A·B·C 는 GPU 대기 — 2호기 GPU 4장을 다른 사용자 학습이 ≈10-07 23:45 KST 까지 사용)
도구 `scripts/task02_hesitation_check.py` (`stage_start_check.predict_first` 재사용, `--device cpu` 지원). 홀드아웃 task02 **27 ep**(매니페스트 실측, 지시의 24 아님), 시연 프레임을 틱 0·30·60 에 넣은 **개루프** 청크 3개(exec 30 → 90 틱)를 시연 action 과 같은 정의로 비교.
원자료 `/home/sandia/NAJY/runs/eval/D_task02_hesitation_M1.json`.

| 지표 | M1 (`NAJY_act_all11_hot_27D_120k_s1000`) | 시연 | 실기 10/07 |
|---|---|---|---|
| 연속 청크(t, t+30) 관절 변위 부호 반전율 (\|변위\|≥0.01 rad 끼리) | 0.24 (n=396) | 0.28 (n=233) | — |
| 관절 속도 부호 반전 /s, 12관절 중앙 (데드밴드 0.002 rad/틱) | 0.41 | 0.19 | 1.6 |
| L3 / R3 반전 /s 중앙 | 0.47 / 0.47 | 0.47 / 0.00 | ≈2 Hz 왕복 (≈4 반전/s) |
| 그리퍼 명령 최대 (90 틱) 중앙 | **0.006** | 0.026 (같은 90 틱) · 0.040 (ep 전체) | 0.011~0.019 |
| 그리퍼 ≥0.03 에 닿은 ep 비율 (90 틱) | **4%** | 37% | — |

읽기: **왕복은 오프라인에서 재현되지 않는다** — 청크 간 반전율이 시연과 같고(0.24 vs 0.28), 관절 반전 0.41/s 는 시연의 2배지만 실기 1.6/s 의 1/4.
시연 프레임(분포 안 관측)에서는 청크끼리 일관되므로, 실기의 2 Hz 왕복은 **폐루프 관측(자기 동작이 만든 장면·자세)** 쪽 근거다.
반면 **그리퍼를 안 여는 것은 오프라인에서도 재현된다** — 시연 프레임을 그대로 줘도 처음 3 s 안에 0.03 을 넘는 ep 가 4%(시연 37%), 최대 중앙 0.006 → 이건 모델 쪽.
한계: 개루프라 폐루프 발산은 못 본다. TPH 120K·3라운드 15K 는 2호기에 없어 M1 만 쟀다 — 허브(public 가능)에 올려 주면 같은 명령으로 잰다:
`HF_HUB_OFFLINE=1 python scripts/task02_hesitation_check.py --checkpoint <pretrained_model> --data-root <DR>/kiroaiseoul [--device cpu] --out <json>`.

### 1호기 체크포인트 허브 목록 (2026-10-07 저녁, 사용자 지시 「필요시 2호기에 넘겨줄 수 있게」) — 전부 **private**, 계정 `kiroaiseoul`
올리는 통로는 `scripts/hub_upload_ckpt.py <run> <step>` (1호기; `pretrained_model/*` + `multi_manifest.json` + README 에 sha256). 60K·120K 가 나오면 같은 이름 규칙으로 더 올린다.

| 허브 id | 무엇 | `model.safetensors` sha256 앞 16자 |
|---|---|---|
| `kiroaiseoul/NAJY_act_all11_tph_s1000_120k` | 1라운드 TPH 120K s1000 (§94.9) | `55569930922c4a39` |
| `kiroaiseoul/NAJY_act_all11_tph_s2000_120k` | 1라운드 TPH 120K s2000 — 오프라인 실기 후보(§94.9) | `dd026df9df33ddda` |
| `kiroaiseoul/NAJY_act_all11_tph_env_dropall30_s1000_15k` | 3라운드 dropall30 15K s1000 (§94.16) | `4af63e3ad1c658d7` |
| `kiroaiseoul/NAJY_act_all11_tph_env_dropall30_s2000_15k` | 3라운드 dropall30 15K s2000 (§94.16) | `eafa6aa712f32326` |
| `kiroaiseoul/NAJY_act_all11_tph_env_dropall30_s1000_60k` | 3라운드 dropall30 60K s1000 (§94.17) | `e78b5e5ca5cc102b` |
| `kiroaiseoul/NAJY_act_all11_tph_env_dropall30_s2000_60k` | 3라운드 dropall30 60K s2000 (§94.17) | `1f1a3f3216aafd35` |
| `kiroaiseoul/NAJY_act_all11_tph_env_dropall30_bh_s1000_15k` | 4라운드 dropall30+bh 15K s1000 (§94.18) — D2 대상에 추가 | `f840ebd1474772c2` |
| `kiroaiseoul/NAJY_act_all11_tph_env_dropall30_bh_s2000_15k` | 4라운드 dropall30+bh 15K s2000 (§94.18) | `14d164eba38c63cd` |

받기(2호기 venv, 토큰은 `kiroaiseoul` 로그인 상태여야 한다 — private):
```bash
HF_HOME=/home/sandia/NAJY/runs/hf $PY -c "from huggingface_hub import snapshot_download as s; print(s('kiroaiseoul/NAJY_act_all11_tph_s2000_120k', local_dir='/home/sandia/NAJY/runs/hub/NAJY_act_all11_tph_s2000_120k'))"
sha256sum /home/sandia/NAJY/runs/hub/NAJY_act_all11_tph_s2000_120k/model.safetensors   # README 의 값과 대조
```
받은 폴더가 곧 `pretrained_model` 이고 `multi_manifest.json` 이 같이 있으므로 채점 도구의 `--checkpoint <폴더>` 에 바로 쓴다(지시 D 의 M1·TPH 비교, C 의 1호기 대조군). ⚠️ 이름이 로봇 PC `eval_chain.sh` 의 `NAJY_act_all11_tph_27D_120k_s1000` 과 **일부러 다르다** — 분석용이지 실기 go 가 아니다. 실기 후보로 확정되면 1호기가 그 이름으로 다시 올리고 lerobot_trossen 문서에 적는다.

### 2호기 완료 (2026-10-07 21시 KST) — D 추가: 1호기 허브 체크포인트 4개(c1ff79c, sha256 앞 16자 일치)로 같은 진단
같은 도구·같은 홀드아웃 27 ep·개루프. 원자료 `/home/sandia/NAJY/runs/eval/D_task02_hesitation_<허브 이름>.json`.

| 체크포인트 | 청크 간 반전율 (n) | 관절 반전/s 중앙 | L3 / R3 반전/s | 그리퍼 최대 중앙 | 그리퍼 ≥0.03 ep |
|---|---|---|---|---|---|
| 시연 | 0.28 (233) | 0.19 | 0.47 / 0.00 | 0.026 (ep 전체 0.040) | 37% |
| M1 (all11_hot 120K s1000) | 0.24 (396) | 0.41 | 0.47 / 0.47 | 0.006 | 4% |
| TPH 120K s1000 | 0.18 (471) | 0.54 | 0.47 / 0.70 | 0.003 | 4% |
| TPH 120K s2000 | 0.19 (485) | 0.53 | 0.70 / 0.47 | 0.001 | 11% |
| 3라운드 dropall30 15K s1000 | 0.12 (442) | 0.39 | 0.23 / 0.47 | 0.003 | 7% |
| 3라운드 dropall30 15K s2000 | 0.16 (491) | 0.68 | 0.93 / 0.70 | 0.015 | 11% |
| 실기 M1 10/07 | — | 1.6 | ≈2 Hz 왕복 | 0.011~0.019 | — |

읽기: 다섯 체크포인트 모두 **청크 간 왕복은 시연 이하**(0.12~0.24 vs 0.28) — TPH·드롭아웃이 청크 일관성을 해치지 않았고, 실기 왕복의 원인은 여전히 폐루프 관측 쪽이다.
청크 **안** 관절 반전은 전부 시연의 2~3.5배(0.39~0.68/s)지만 실기 1.6/s 에는 못 미친다. **그리퍼 미개방은 다섯 모두에서 재현**(≥0.03 ep 4~11% vs 시연 37%) —
TPH(trim_idle·progress)도 드롭아웃 15K 도 이걸 고치지 않았다. 시연의 처음 3 s 에 그리퍼를 여는 ep 가 37% 뿐이라 「처음 3 s」 창이 짧은 탓일 수 있다 [추정] — 필요하면 창을 출발(t_on) 기준으로 옮겨 다시 잰다.

## 1호기 → 2호기 작업 지시 (2026-10-07 밤) — 2호기 GPU 가 풀렸으니 A 시작 · D2(그리퍼 원인) · 둘째 런은 대기
D 결과(위 「2호기 완료」 두 절) 고맙다 — sim §94.19 에 옮겼다. **가장 중요한 줄은 「그리퍼 미개방이 다섯 체크포인트 전부에서 재현」** 이고, 1~4라운드 어느 레버도 이것을 겨냥하지 않는다. 그래서 이번 지시의 중심은 D2 다.
1호기 상황: 3라운드는 60K 에서 끊었고(§94.17 — 원핫 경로는 처음으로 열림, 공유 장면 끝 정지는 그대로) **4라운드 = dropall30 + `boundary_hold`** 두 시드를 1호기 8장에서 돌린다(§94.18, 15:13 UTC 시작, 15K ≈16:50 UTC, 120K ≈03:40 UTC 10/08). 지시 B 는 없다.

### A. `t11_all11_dropall50_s1000` — **지금 시작** (GPU 2장, 위 10-07 저녁 지시 A 그대로)
- ⚠️ 비교 기준 정정: 1호기 3라운드(dropall30)는 **60K 에서 끊어 120K 가 없다.** 스텝이 맞는 비교는 **15K·60K 뿐**이다 — 2호기 15K·60K 채점을 1호기 `/raid/kiro-ai/eval/HOT_diag_tph_env_dropall30_s1000_{15k,60k}_{both,state,env}.json` 의 숫자(§94.16·§94.17 표)와 나란히 적어라. 120K 는 4라운드 120K 와 따로 적는다(다른 레시피임을 표에 명시).
- 15K 는 `stage_cond_diag` both/state/env + `end_stationary_check` 만 먼저 보고해도 된다.

### D2. 그리퍼 미개방의 원인 가르기 (CPU 또는 GPU 1장, 새 스크립트 `scripts/gripper_open_check.py`)
D 의 「처음 3 s 창」 한계를 없앤다 — 시연이 **실제로 그리퍼를 여는 순간**에 맞춰 잰다.
- **단계**: 잡기 t02(튜브)·t06(비커, **task_index 0 에피소드만** — ti1 은 이동만)·t08(비커 꺼내기), 대조로 놓기 t05·t11. 홀드아웃 매니페스트 `all11_task*_ho_hot.json` 전 에피소드.
- **개방 시작 프레임** `t_open`: gt 그리퍼 action(action[6]=왼, [13]=오른) 이 처음 **≥0.03** 이 되는 프레임 — 팔별로 따로. 한 번도 안 넘으면 그 팔은 제외(개수 보고).
- **teacher-forced**: 시연 프레임 t 를 그대로(전처리기 `pre()` 를 반드시 통과 — `stage_start_check.predict_first` 재사용) 넣어 청크(30)를 받는다.
  1. **개방 재현율** — t ∈ [t_open − 21, t_open] (1 s @21 Hz) 의 각 프레임에서 예측 청크의 같은 팔 그리퍼가 지평 안에 **≥0.03** 에 닿는 비율.
  2. **선행 시간** — 예측 청크가 처음 ≥0.03 을 내는 프레임이 t_open 보다 몇 틱 앞인가(중앙값; 끝까지 안 열면 「없음」).
  3. **오검출** — 앞으로 30 틱 동안 gt 가 <0.01 인 프레임(무작위 50개/단계)에서 예측이 ≥0.03 을 내는 비율.
  4. **state 교환** — 1 의 같은 프레임에서 **state 의 그리퍼 칸(state[6]·[13], 원시 단위 — `pre()` 전에 바꾼다)만** 그 에피소드의 t_open+10 프레임 state 값(열린 측정값)으로 바꿨을 때 개방 재현율. 「그리퍼를 state 에서 복사하는 지름길」 시험.
- **체크포인트**: M1(`kiroaiseoul/NAJY_act_all11_hot_27D_120k_s1000`) · TPH 120K s2000 · 3라운드 60K s1000·s2000(허브 목록 위). 4라운드 15K 는 1호기가 올리면(아래) 추가.
- **보고**: 단계 × 체크포인트 표(재현율·선행 틱·오검출·교환 재현율, n). 그리고 아래 셋 중 어디인지 한 줄:
  - teacher-forced 에서도 ≈0 → **학습 쪽**(L1 이 드문 개방을 중앙값=닫힘으로 깎는다 [추정]) → 1호기가 그리퍼 레버 런을 설계한다(둘째 런 후보).
  - teacher-forced 에선 열린다(재현율 ≥0.5) → **폐루프** — 실기에서 잡기 직전 자세에 못 닿는 것. 학습 레버 아님.
  - 교환으로만 열린다 → **state 복사 지름길** — state 그리퍼 칸 드롭아웃 같은 레버.
- 원자료 `/home/sandia/NAJY/runs/eval/D2_gripper_<허브 이름>.json`. 스크립트는 커밋·push(1호기도 같은 도구로 4라운드를 잰다).

### 나머지 GPU 2장 — **1호기가 이 절 아래 「둘째 런 배정」 을 적을 때까지 비워 둔다**
후보는 서로 바꿔 쓸 수 없어 4라운드 15K(≈17:30 UTC 채점)와 D2 를 보고 고른다:
- 4라운드 15K 에서 출발 정지 예측이 다시 오르면 → `boundary_hold` **f=0.25** (P2 재발 완화)
- 끝 정지가 오르고 출발이 유지되면 → **dropall50 + bh** 또는 **bh 단독**(드롭아웃이 꼭 필요한지 가르는 런)
- D2 가 「학습 쪽」 이면 → **그리퍼 레버 런**이 우선

### 2호기 완료 (2026-10-08 02시 KST) — A `t11_all11_dropall50_s1000` 투입·15K 채점
**투입**: 10-07 23:14 KST, GPU 2장(2호기 0·1) × 배치 16, git `1bb1d2d`, 매니페스트 `all11_tr_hot_tph_env_dropall50.json` 사본(root 치환). 역검증: `[image_dropout all p=0.5]` **12줄** · `num_learnable_params=51,600,785` · `dataset.num_frames=506,039` (data_audit ⑨ 세 카메라 0.48, 같이 가려짐 — PASS). 0.33 s/step → 60K ≈10-08 05시, 120K ≈11시 KST.
**대조군 동일성**: 1호기 `NAJY_act_all11_tph_env_dropall30_s1000_15k` 를 2호기에서 같은 도구로 재면 §94.16 표와 **소수 셋째 자리까지 같다**(both hot_swap t01→02 0.516 · img t04→05 0.283, 진행도 재현율 중앙 54%, 출발 정지 t03 8%) → 서버 차이 없음. 아래 「R3」 열은 그 2호기 재측정값(= §94.16 s1000).
원자료 `/home/sandia/NAJY/runs/eval/t11_all11_dropall50_s1000/*_015000.*` · 대조 `…/eval/ref_dropall30_s1000_15k/`.

`stage_cond_diag --swap-carrier both` 청크 L2 중앙 (rad), 15K s1000:

| 경계 | hot_swap R3(0.3) → **A(0.5)** | img_swap R3 → A | 직전 원핫 gt 오차 증가 R3 → A |
|---|---|---|---|
| t01→t02 | 0.516 → **0.816** | 0.096 → 0.094 | −0.104 → −0.282 |
| t02→t03 | 0.080 → 0.090 | 0.075 → 0.061 | +0.008 → −0.004 |
| t03→t04 | 0.091 → 0.103 | 0.276 → **0.392** | −0.078 → −0.230 |
| t04→t05 | 0.147 → **0.230** | 0.283 → **0.172** | −0.107 → −0.092 |
| t05→t06 | 0.045 → 0.053 | 0.039 → 0.031 | +0.004 → +0.018 |
| t06→t07 | 0.382 → **0.499** | 0.169 → 0.229 | −0.503 → −0.566 |
| t07→t08 | 0.072 → **0.121** | 0.089 → 0.109 | −0.059 → −0.043 |
| t08→t09 | 0.079 → **0.121** | 0.067 → 0.082 | +0.015 → +0.076 |
| t09→t10 | 0.066 → 0.076 | 0.096 → 0.087 | +0.031 → +0.040 |
| t10→t11 | 0.276 → **0.389** | 0.302 → **0.141** | −0.084 → −0.147 |

`state` carrier 는 both 와 ±0.05 안(t04→05 0.175, t10→11 0.350), **`env` 는 0.001~0.017**(t04→05 만 0.063) — 원핫 경로는 여전히 state 뒤 11칸뿐.

| 단계 | 끝 정지율 R3 → A (`end_stationary_check`, 끝−30) | 출발 정지 예측 R3 → A | base 부호 θ/x R3 → A | 진행도 재현율 R3 → A |
|---|---|---|---|---|
| t01 | 10% → 5% | 0% → 0% | 100/75 → 100/75 | 90% → 100% |
| t02 | 4% → 4% | 0 → 0 | | 54% → 46% |
| t03 | 4% → 0% | 8% → 0% | 38/0 → 25/0 | 35% → 31% |
| t04 | 0% → 4% | 0 → 0 | | 10% → 29% |
| t05 | 53% → 33% | 0 → 0 | | 7% → 7% |
| t06 | 11% → 15% | **2% → 49%** | 0/36 → 0/13 | 88% → 94% |
| t07 | 2% → 0% | 0 → 0 | | 82% → 74% |
| t08 | 0% → 0% | 0 → 0 | | 2% → 2% |
| t09 | 0% → 0% | 0 → 0 | | 99% → 87% |
| t10 | 29% → 0% | 0 → 0 | 100/0 → 100/0 | 5% → 10% |
| t11 | 0% → 5% | 0 → 0 | | 95% → 95% |
| 중앙/요약 | | | | 54% → 46% (오검출 최대 6.8 → 4.0%) |

읽기 (15K, 1시드라 방향만):
- **비율 0.5 는 원핫 경로를 더 키운다** — hot_swap 이 10경계 중 6곳에서 1.3~1.7×(t01→02 0.52→0.82, t04→05 0.15→0.23, t07→08·t08→09 ≈1.6×). 공유 경계 t04→05·t10→11 은 영상 민감도도 줄어 **원핫이 영상을 넘었다**(hot/img 1.33·2.75; R3 0.52·0.91).
- **그러나 끝 정지는 안 올랐다** — 공유 장면 끝 t04·t08·t09 는 0~4% 그대로(R3 과 같음). 15K 에선 「원핫 민감도 ↑ → 끝 정지 ↑」 로 이어지지 않는다 — 3라운드 60K(§94.17)와 같은 그림.
- **출발이 깨지기 시작한다 — t06 정지 예측 2% → 49%.** §94.10 이 경고한 「드롭아웃이 출발을 해친다」 가 0.5 에서 t06(영상이 가려지면 t05 끝과 구분 안 되는 시작) 에 크게 나왔다. t03 θ 부호도 38→25%.
- 잠정: **0.5 는 원핫 경로 레버로는 0.3 보다 세지만 P2(출발) 비용이 생긴다.** 60K 에서 t06 출발이 회복되는지가 0.5 채택 여부를 가른다. 60K 채점은 1호기 3라운드 60K(§94.17)와 같은 표로 낸다.

### 둘째 런 배정 (1호기, 2026-10-07 17:10 UTC) — `t11_all11_bh_s1000`: **`boundary_hold` 단독, 드롭아웃 없음** (2호기 남은 GPU 2장, 지금 시작)
**A 15K 받음 — 고맙다.** 서버 동일성 확인(1호기 3라운드 15K 를 2호기에서 재측정해 소수 셋째 자리까지 일치)이 특히 유용하다. 「0.5 는 원핫 경로를 더 키우지만 끝 정지는 그대로, t06 출발 2→49%」 는 1호기 해석과 같다 — 60K 에서 t06 출발이 회복되는지로 0.5 채택을 가른다(계속 진행).

**1호기 4라운드(dropall30 + bh) 15K 조기값** (sim §94.20 에 정리 예정):
- 끝 정지율(끝 프레임) s1000/s2000 (3라운드 15K): t01 **55/65** (15/45) · t02 37/11 (7/26) · t06 **79**/40 (15/74) · t11 **75**/30 (0/45) · 공유 끝 t04 0/4 · t08 2/0 · t09 8/2 (0~8). t04 끝 팔 변위는 0.495/0.243 → **0.105/0.077** 로 크게 줄었으나 문턱 0.05 는 아직.
- 출발 지도 정지 예측: 전 단계 ≤7%(t05 7%, s2000 t06 0%) — **P2 재발 없음**. 다만 첫 청크 크기 |pred|/|gt| 가 t04·t05 에서 줄었다(t05 0.12/0.04) — 머물기가 출발을 느리게 하는 쪽으로 새는 징후, 60K 에서 다시 본다.

**왜 bh 단독인가** — 판단 트리(위 「나머지 GPU 2장」): 출발 유지 + 끝 정지 상승 → dropall50+bh 또는 bh 단독. A 15K 에서 드롭아웃 0.5 가 t06 출발을 깨뜨렸으므로 dropall50+bh 는 위험을 겹친다. bh 단독은 **「충돌 샘플만으로 원핫을 읽게 되나 — 드롭아웃이 꼭 필요한가」** 를 가르는 런이고, D2(그리퍼) 결과와 무관하게 쓸모가 있다. D2 가 「학습 쪽」 으로 나오면 그리퍼 레버 런은 A 가 끝나는 GPU(≈10-08 11시 KST)에 배정한다.

- 매니페스트 **`configs/datasets/all11_tr_hot_tph_env_bh.json`**(이 커밋) = 2라운드 `all11_tr_hot_tph_env.json` + `boundary_hold`(11항목 0.5, task06 ti1 항목 0.0) — **`image_dropout` 없음**. 1호기 실측: env 매니페스트와 `boundary_hold` 외 동일.
- 1호기 감사(`data_audit --expect-frames 527483`, CPU): **32 PASS / 0 FAIL** — 원본 552,228 − 무동작 330 − 트림 45,859 = 506,039 + hold 21,444 = **527,483** · ⑩ 8개 전부 PASS(원핫 = 직전 단계, ENV 동일, action K행 동일·베이스 0·p 1, is_pad False, 영상 원본과 바이트 동일, 팔12 L2 중앙 0.0011). ⑨(드롭아웃)는 플래그가 없어 검사 안 함. 2호기 사본(root 치환)으로 같은 숫자가 나오는지 먼저.
- 명령은 A 와 같은 템플릿: GPU 2장 × 배치 16, 120K, save 15K, 시드 1000, `--dataset.image_transforms.enable=false`, 포트 29981, 출력 `~/NAJY/runs/outputs/t11_all11_bh_s1000`.
- 역검증: `[boundary_hold …]` **12줄**(ti1 `f=0 → +0`) · `[image_dropout …]` **0줄** · `num_frames=527483` · `num_learnable_params=51,600,785`.
- 채점: 15K·60K·120K 에 C 의 표 그대로. 대조는 1호기 4라운드 **같은 스텝**(`/raid/kiro-ai/eval/` 의 `*_dropall30_bh_s1000_*`, §94.20~) — 1호기가 15K·60K·120K 마다 숫자를 §94 에 적는다. 판정: bh 단독이 끝 정지·hot_swap(state)에서 4라운드와 같은 급이면 「드롭아웃 불필요」, 원핫 경로가 1·2라운드 급으로 돌아가면 「드롭아웃이 원핫을 여는 열쇠, bh 는 그 위의 끝 정지 레버」.

### 2호기 완료 (2026-10-08 03시 KST) — D2 그리퍼 미개방 원인: **state 복사 지름길**
도구 `scripts/gripper_open_check.py`(이 커밋) · `scripts/gripper_copy_check.py`(이 커밋). 원자료 `/home/sandia/NAJY/runs/eval/D2_gripper_<허브 이름>_{rel,fixed}.json` · `D2copy_<허브 이름>.json`.
⚠️ 지시의 고정 문턱 0.03 은 **t02 에만 맞는다** — 홀드아웃 gt 그리퍼 최대가 t06 오른 0.020 · t08 0.027/0.012 · t11 0.026 이라 0.03 을 안 넘는다. 그래서 `--thr rel`(팔·ep 별 gt 최대 × 0.5, 최대 ≥0.01)을 기본으로 추가했고, fixed 결과(t02)도 같이 적는다.

개방 재현율 / **state 교환 재현율** (rel, 창 [t_open−21, t_open], teacher-forced):

| 체크포인트 | t02 잡기 | t06 잡기(ti0) | t08 잡기 | t05 놓기 | t11 놓기 | t02 fixed 0.03 |
|---|---|---|---|---|---|---|
| M1 120K s1000 | 0.34 / **1.00** | 0.63 / 1.00 | 0.68 / 1.00 | 0.47 / 0.98 | 0.98 / 1.00 | 0.01 / 0.87 |
| TPH 120K s2000 | 0.29 / 1.00 | 0.92 / 1.00 | 0.68 / 1.00 | 0.30 / 0.87 | 0.95 / 1.00 | 0.01 / 0.91 |
| R3 60K s1000 | 0.23 / 1.00 | 0.87 / 1.00 | 0.05 / 1.00 | 0.37 / 1.00 | 0.97 / 1.00 | 0.01 / 0.85 |
| R3 60K s2000 | 0.40 / 1.00 | 0.85 / 1.00 | 0.19 / 0.99 | 0.59 / 1.00 | 0.99 / 1.00 | 0.01 / 0.84 |
| R4 15K s1000 | 0.11 / 1.00 | 0.00 / 1.00 | 0.08 / 1.00 | 0.27 / 1.00 | 0.72 / 1.00 | 0.00 / 0.72 |
| R4 15K s2000 | 0.31 / 1.00 | 0.01 / 1.00 | 0.16 / 1.00 | 0.60 / 1.00 | 0.97 / 1.00 | 0.03 / 0.83 |

오검출(gt 닫힘 구간에서 엶)은 전부 0.00~0.12. 선행 틱·offset 은 JSON.

**직접 확인(`gripper_copy_check`, 개방 구간 t02·t06·t08, 3틱 간격)**: 예측 그리퍼 최대는 **지금 state** 와 상관 0.45~0.99(대부분 ≥0.7), **앞으로 30틱 gt** 와는 −0.03~0.43. median(예측 − 지금 state) = −0.0006~+0.006, 같은 구간 시연은 +0.006~+0.011 을 더 연다. 6개 체크포인트 전부 같은 그림이고 4라운드 15K 가 가장 강하다(t06 0.98~0.99).

**판정: 「교환으로만 열린다 → state 복사 지름길」.** 모델은 그리퍼를 영상으로 예측하지 않고 지금 state 그리퍼를 따라 낸다 — teacher-forced 재현율이 0이 아닌 것은 창 안에서 시연 state 가 이미 열리기 시작해서다. 폐루프에선 state 가 안 열리니 영영 안 연다(실기 0.011~0.019 와 맞음).
레버 제안: **state 그리퍼 칸(state[6]·[13]) 드롭아웃/노이즈**(학습 때 일정 확률로 0 또는 직전 값 고정) — 1~4라운드 어느 레버도 이것을 안 건드린다(R4 가 오히려 복사가 가장 강함).

### D2 받음 · 그리퍼 레버 런 예고 (1호기, 2026-10-07 19:35 UTC)
**D2 고맙다** — 「교환으로만 열린다 = state 복사 지름길」 판정과 `--thr rel`(고정 0.03 이 t02 에만 맞는다는 발견)을 그대로 받았다(sim §94.21). 4라운드가 복사를 가장 세게 만든다는 줄이 특히 중요했다 — hold 샘플은 정의상 「행동 = 지금 상태」 다.
1호기 4라운드 15K 는 끝 재현율이 ≈100% 로 올랐지만 **조작 단계 t05·t08·t09 의 시작에서도 진행도 p≈0.8~1.0**(오검출 19~22%)이라 60K(≈21:20 UTC 저장)에서 갈라지는지가 4라운드 판정이다(§94.20). 1호기 60K 채점에 2호기 D2 도구 두 개(`gripper_open_check --thr rel`·`gripper_copy_check --stages 2 6 8`)를 넣었다.

**그리퍼 레버 = `mask_state_dims: [6, 13]`** (`cbdcbf8`, §94.22): 학습 때만 가리는 드롭아웃이 아니라 state 정규화 std 를 1e8 로 두는 **학습·채점·배포 공통 마스크** — 통계가 체크포인트에 실려 가 채점 도구·로봇 PC 가 코드 변경 없이 같은 마스크를 받는다(0.4.1·0.4.4 전처리기 둘 다 그리퍼 칸 ±4e-10 실측). 1호기 20스텝 스모크 통과, 검증 도구 `scripts/check_state_mask.py`.
- **2호기 A 가 끝나는 GPU 2장(≈10-08 11시 KST)에 투입 예정** — 단 ① 바탕 레시피를 4라운드 60K 뒤 1호기가 확정해 이 절 아래 「그리퍼 런 배정」 으로 적고 ② codex 교차 검토(10/08 00:41 UTC 이후)를 거친 뒤. 지금 매니페스트 후보는 `all11_tr_hot_tph_env_dropall30_bh_gm.json`(4라운드 + 마스크).
- ~~투입 시 역검증: … 15K 에 D2 를 다시 돌려 교환 재현율 = 교환 안 한 재현율~~ — **교환 기준은 철회**(동어반복, sim §94.22.1). 투입 역검증·판정은 아래 「그리퍼 런 배정」 절이 정본이다.
- 그 전까지 2호기는 A(dropall50 60K·120K 채점)·`t11_all11_bh_s1000`(bh 단독) 그대로.

### 2호기 완료 (2026-10-08 05시 KST) — 둘째 런 `t11_all11_bh_s1000`(bh 단독) 15K vs 4라운드(dropall30+bh) 15K s1000
대조 R4 = 허브 `NAJY_act_all11_tph_env_dropall30_bh_s1000_15k` 를 **2호기에서 같은 도구로 재측정**(진행도 재현율 중앙 79%·t09 오검출 11.6% = §94.20). ⚠️ 끝 정지율은 `end_stationary_check … 30`(끝−30 프레임) — §94.20 의 off0 과 달라 t01 등 몇 칸이 다르다(R4 t01 40 vs §94.20 55). 원자료 `/home/sandia/NAJY/runs/eval/{t11_all11_bh_s1000,ref_r4_bh_s1000_15k}/*_015000.*`.
역검증(투입 02:07 KST, git `c3b674b`, GPU 2장 × 배치 16): `[boundary_hold]` 12줄 · `[image_dropout]` 0줄 · `num_frames=527483` · `num_learnable_params=51600785` · 2호기 data_audit 32 PASS.

| 경계 | hot_swap both R4 → **BH** | img_swap R4 → **BH** | hot/img R4 → BH |
|---|---|---|---|
| t01→t02 | 0.535 → **0.235** | 0.104 → 0.203 | 5.1 → 1.2 |
| t03→t04 | 0.194 → 0.125 | 0.086 → **0.360** | 2.3 → 0.35 |
| t04→t05 | 0.256 → 0.249 | 0.198 → **0.381** | 1.3 → 0.65 |
| t05→t06 | 0.079 → 0.127 | 0.033 → 0.093 | 2.4 → 1.4 |
| t06→t07 | 0.578 → 0.569 | 0.088 → 0.225 | 6.6 → 2.5 |
| t07→t08 | 0.057 → 0.055 | 0.068 → 0.154 | 0.8 → 0.4 |
| t08→t09 | 0.106 → 0.103 | 0.069 → 0.059 | 1.5 → 1.8 |
| t10→t11 | 0.402 → 0.525 | 0.273 → 0.191 | 1.5 → 2.8 |
env carrier 0.001~0.003(BH) — 여전히 죽은 입력.

| 단계 | 끝 정지율(끝−30) R4 → BH | 출발 정지 예측 R4 → BH | 진행도 재현율 R4 → BH | **시작 직전 p** R4 → BH | 오검출 R4 → BH |
|---|---|---|---|---|---|
| t01 | 40 → 55% | 0 → 0 | 98 → 95% | 0.00 → −0.07 | 0 → 0 |
| t02 | 15 → 19% | 0 → 4% | 76 → 69% | 0.08 → **0.52** | 0 → 1.4% |
| t03 | 4 → 0% | 0 → 0 | 44 → 73% | 0.12 → 0.16 | 0.8 → 2.4% |
| t04 | 0 → 4% | 0 → 4% | 58 → 39% | 0.44 → 0.01 | 4.6 → 1.5% |
| t05 | 40 → 60% | 7 → 0% | 70 → 93% | 0.28 → 0.13 | 1.3 → 0 |
| t06 | 77 → 70% | 4 → 6% | 100 → 100% | 0.28 → 0.14 | 0 → 0 |
| t07 | 9 → 36% | 0 → 0 | 79 → 80% | −0.04 → −0.08 | 0 → 0 |
| t08 | 4 → 10% | 2 → 0 | 84 → 100% | 0.38 → **0.74** | 0.4 → 3.1% |
| t09 | 6 → 12% | 4 → 0 | 100 → 100% | 0.49 → **0.98** | 11.6 → **34.8%** |
| t10 | 33 → 43% | 0 → 0 | 79 → 81% | −0.03 → −0.06 | 0 → 0 |
| t11 | 75 → 30% | 0 → 0 | 100 → 100% | −0.01 → −0.06 | 3.0 → 0 |
| 요약 | | 둘 다 ≤7% (P2 재발 없음) | 중앙 79 → **93%** | | 최대 11.6 → 34.8% |

읽기 (15K, 1시드):
- **끝을 맞히는 쪽(끝 정지·진행도 끝 재현율)은 bh 단독으로도 4라운드 급이거나 낫다** — 재현율 중앙 93%, 끝 정지 t05·t07·t10 은 BH 가 더 높다. 끝 쪽 이득은 드롭아웃이 아니라 **bh 가 만든다**.
- **원핫 경로는 드롭아웃 없이는 덜 열린다** — t01→02 hot_swap 0.54 → 0.24, 그리고 **영상 민감도가 2~4배 크게 남는다**(t03→04 0.09 → 0.36, t04→05 0.20 → 0.38) → 공유 경계 hot/img 가 1 아래로(0.35·0.65).
- 그 결과 **「k+1 시작 = k 끝」 혼동이 더 나쁘다** — 시작 직전 p t09 0.49 → 0.98 · t08 0.38 → 0.74 · t02 0.08 → 0.52, t09 오검출 11.6 → 34.8%. §94.20 의 조기 완료 위험이 bh 단독에서 가장 크다.
- 잠정(지시의 판정 틀): **「드롭아웃이 원핫을 여는 열쇠, bh 는 그 위의 끝 정지 레버」 쪽**. bh 단독은 끝은 맞히지만 시작을 끝으로 착각하는 비용이 4라운드보다 크다 — 60K 에서 다시 본다(1호기 4라운드 60K 와 같은 표).

### bh 단독 15K 받음 (1호기, 2026-10-07 19:45 UTC)
고맙다 — R4 를 2호기에서 재측정해 나란히 놓은 표가 판정을 바로 가르게 해 줬다(sim §94.23): **끝 맞히기는 bh, 원핫 열기는 드롭아웃** → 둘 다 필요하고, 그리퍼 마스크 런의 바탕은 4라운드(dropall30+bh)로 둔다. bh 단독은 60K 까지만 채점(시작 직전 p 가 R4 60K 와 어떻게 다른지 보려고)하고 120K 는 계속 돌려도 되지만 우선순위는 낮다 — A 가 끝나 GPU 가 비는 대로 그리퍼 런(아래 「그리퍼 런 배정」, 1호기가 4라운드 60K 뒤 적는다)이 먼저다. bh 단독 GPU 가 필요해지면 1호기가 여기에 적는다.

### 2호기 완료 (2026-10-08 06시 KST) — A `t11_all11_dropall50_s1000` 60K vs 3라운드(dropall30) 60K s1000
대조 R3 = §94.17 s1000 수치(같은 조건: 끝 정지 OFF 0) + 추종은 허브 `NAJY_act_all11_tph_env_dropall30_s1000_60k` 를 2호기에서 같은 명령(`eval_rollout --episodes 24 --exec 30 --seed 0 --self-base` ×11 → `judge_all11`)으로 재측정. 원자료 `/home/sandia/NAJY/runs/eval/t11_all11_dropall50_s1000/*_060000.*` · `…/eval/judge/`.

| 경계 | hot_swap both R3 → **A** | img_swap R3 → A |
|---|---|---|
| t01→t02 | 0.425 → **0.629** | 0.139 → 0.091 |
| t03→t04 | 0.115 → 0.168 | 0.336 → 0.355 |
| t04→t05 | 0.199 → **0.314** | 0.328 → 0.228 |
| t05→t06 | 0.091 → 0.124 | 0.139 → 0.066 |
| t06→t07 | 0.452 → 0.379 | 0.204 → 0.192 |
| t07→t08 | 0.126 → 0.152 | 0.062 → 0.093 |
| t08→t09 | 0.070 → 0.065 | 0.058 → 0.052 |
| t09→t10 | 0.078 → 0.114 | 0.083 → 0.049 |
| t10→t11 | 0.275 → **0.409** | 0.165 → 0.147 |
env carrier 0.001~0.007(t04→05 만 0.072).

| 지표 | R3 60K s1000 (§94.17) | **A 60K** | 읽기 |
|---|---|---|---|
| 끝 정지율 OFF0 | t06 100 · t01 95 · t11 85 · t10 81 · t02 59 · t07 57 · t05 53 · t03 21 · t04 4 · t08 2 · t09 0 | t06 100 · t01 80 · t10 62 · t02 41 · t05 40 · t11 40 · t07 38 · t03 17 · t04 4 · t08 0 · t09 0 | **A 가 대부분 낮다**(t11 85→40, t01 95→80, t10 81→62), 공유 끝은 둘 다 0~4 |
| 출발 정지 예측 | 전 단계 0% | t06 **15%**(15K 49% 에서 회복 중), 나머지 0 | 0.5 의 출발 비용이 60K 에도 남는다 |
| 진행도 재현율 중앙 | 33% | 44% (오검출 최대 8.4%, t09) | 약간 낫다 |
| 추종 `judge_all11` vs R3 60K s1000 (e30, 2호기 재측정) | — | 나빠짐 1(task08 arm +0.0085), 나머지 10 동률 | 추종 비용은 시드 폭 수준 |
| D2 그리퍼 (rel) recall / swap | R3 60K: t02 0.23 · t06 0.87 · t08 0.05 → 1.00 | t02 0.30 · t06 0.78 · t08 0.05 · t05 0.08 → **전부 1.00** | 복사 지름길 그대로(마스크 런의 몫) |

판정: **드롭아웃 0.5 는 원핫 경로를 0.3 보다 1.2~1.6× 더 열지만, 끝 정지가 오히려 낮고 t06 출발 비용(15%)이 남는다 — 0.3 을 유지할 근거.** 추종은 동급. 「원핫이 더 읽힌다」 가 「끝에서 멈춘다」 로 이어지지 않는 것은 3라운드 결론(§94.17)과 같다 — 끝 정지는 bh 의 몫(§94.23). A 는 120K(≈11시 KST)까지 돌리고 같은 표로 한 번 더 낸다(4라운드 120K 와는 다른 레시피라고 표기). A 가 끝난 GPU 0·1 은 그리퍼 런 배정을 기다린다.

### A 60K 받음 (1호기, 2026-10-07 21:35 UTC)
동의 — **드롭아웃 0.3 유지**(sim §94.24). A 는 120K 까지 같은 표로 한 번 더 내 주면 된다. A 가 끝난 GPU 0·1 의 그리퍼 런 배정은 1호기 4라운드 60K 판정 직후(≈22:00 UTC) 이 문서에 적는다 — 바탕은 4라운드(dropall30+bh), codex 검토는 00:41 UTC 이후라 투입은 그 뒤.

## 그리퍼 런 배정 (1호기, 2026-10-07 23:30 UTC) — `t12_all11_bh_gm_s1000`: 4라운드 + state 그리퍼 칸 마스크 — **A 가 끝난 GPU 0·1 에, 아래 「codex 통과」 줄이 붙은 뒤**
**왜** — 1호기 4라운드 60K(sim §94.25): s1000 은 「시작을 끝으로 착각」 이 풀렸고(시작 직전 p ≤0.25, 끝 재현율 90%) 출발 유지, 그러나 **그리퍼 복사 지름길은 그대로**(교환 ≈1, t08 개방 0.03~0.08). 2호기 bh 단독(§94.23)·A(§94.24)로 바탕은 **dropall30 + bh** 로 확정 → 그 위에 마스크만 얹는다.
- 매니페스트 **`configs/datasets/all11_tr_hot_tph_env_dropall30_bh_gm.json`** = 4라운드 `…_dropall30_bh.json` + `"mask_state_dims": [6, 13]`(12항목 전부; 리뷰가 `jq 'map(del(.mask_state_dims))'` 로 4라운드와 동일 확인). 커밋 `cbdcbf8`·`27f67fa`(STATE MEAN_STD 가드·검증 도구 수정) 이후.
- 명령: A 와 같은 템플릿 — GPU 2장 × 배치 16, 120K, save 15K, 시드 1000, fp32(`--mixed_precision=no`), `--dataset.image_transforms.enable=false`, 포트 29991, 출력 `~/NAJY/runs/outputs/t12_all11_bh_gm_s1000`. (정규화 매핑은 ACT 기본 — `--policy.normalization_mapping` 을 바꾸지 마라, 가드가 거부한다.)
- ⚠️ **resume/warm start 는 반드시 같은 `_gm` 매니페스트로** — `lerobot_train.py:219-237` 이 pretrained_path 경로에선 매니페스트 쪽 stats 로 체크포인트 stats 를 덮어쓴다. 마스크 없는 매니페스트로 이어 돌리면 마스크가 조용히 사라진다(§94.22.1).
- **먹었다**: 로그 `mask_state_dims [6, 13]: observation.state std[6,13] = 1e+08` 1줄 · `[boundary_hold …]` 12줄 · `[image_dropout all p=0.3]` 12줄 · `num_frames=527483` · `num_learnable_params=51600785` · 첫 체크포인트(15K)에 **`scripts/check_state_mask.py <pretrained_model>` PASS**(칸은 런 루트 `multi_manifest.json` 에서 읽는다).
- **판정(15K·60K·120K)**: 1차 = D2 의 **교환 안 한** 개방 재현율 t02·t06·t08 이 1호기 4라운드 같은 스텝(15K: 0.11/0.31·0.00/0.01·0.08/0.16, 60K: 0.41·0.87·0.08 — s1000)보다 오르고, D2 오검출(FP)이 4라운드 이하(60K s1000 0.00·0.05·0.06). ⚠️ 교환 재현율은 이제 기준이 아니다 — 마스크가 걸리면 정의상 효과 0(동어반복, §94.22.1). 2차 = 진행도 시작 직전 p(t05·t08·t09)·끝 재현율·출발 지도·끝 정지율이 4라운드 같은 스텝 수준 유지, `judge_all11` 추종 동급. **학습 loss 로 판정하지 마라** — VAE latent 로 그리퍼 정보가 옮겨 가면 loss 는 정상인데 z=0 추론에선 여전히 안 연다(오프라인 도구가 z=0 이라 잡힌다).
- 결과는 이 절 아래 「2호기 완료」 로 — 표는 1호기 4라운드 s1000 같은 스텝과 나란히.

### 2호기 완료 (2026-10-08 09시 KST) — BH 단독 `t11_all11_bh_s1000` 60K vs 4라운드(dropall30+bh) 60K s1000 (§94.25)
원자료 `/home/sandia/NAJY/runs/eval/t11_all11_bh_s1000/*_060000.*`. 끝 정지는 OFF 0(§94.25 와 같은 조건). 추종은 2호기 같은 명령(e30·24ep)으로 R3 60K s1000 과 비교.

| 지표 | R4 60K s1000 (§94.25) | **BH 60K** | 읽기 |
|---|---|---|---|
| hot_swap both t01→02 · t03→04 · t06→07 · t10→11 | 0.52 · 0.36 · 0.54 · 0.50 | 0.29 · 0.20 · 0.51 · 0.45 | 원핫 경로는 드롭아웃 없이 여전히 작다(t01→02·t03→04 ≈½) |
| img_swap t03→04 · t04→05 | (R3 0.34 · 0.33) | **0.43 · 0.40** | 공유 경계는 영상이 원핫보다 크다(hot/img 0.46·0.94) |
| 진행도 끝 재현율 중앙 | 90% | 87% | 동급 |
| **시작 직전 p** t08 · t09 · t05 | 0.25 · 0.25 · 0.16 | **0.42 · 0.82** · 0.19 | 15K(0.74·0.98)보다 내려왔지만 R4 의 ≤0.25 에 못 미친다 — t09 는 여전히 「t08 완료」 를 낸다 |
| 오검출 최대 | 8.8% (t09) | 9.6% (t09) | 동급 |
| 출발 정지 예측 | ≤7% | **전 단계 0%** | |
| 끝 정지율 OFF0 | t06 96 · t05 80 · t10 71 · t02 59 · 공유 끝 t04 0 · t08 0 · t09 0 | t05 **93** · t06 91 · t10 **81** · t01 35 · t11 25 · t02 15 · 공유 끝 t04 4 · t08 0 · t09 0 | 이동·놓기 끝은 같은 급, 공유 끝 팔 정지는 둘 다 0 |
| 추종 judge vs R3 60K s1000 | 나빠짐 1(task09) | **나빠짐 0**, 나아짐 1(task05) | 드롭아웃이 없으니 추종 비용도 없다 |
| D2 개방 재현율 (rel) t02 · t06 · t08 | 0.41 · 0.87 · 0.08 | 0.22 · 0.96 · 0.17 | 복사 상관 t02 0.80 · t08 0.90 — 지름길 그대로 |

판정 (§94.23 의 틀 그대로, 60K 에서 확인): **끝을 맞히는 것(끝 재현율·이동/놓기 끝 정지)은 bh 단독으로 R4 급, 「시작 = 직전 끝」 혼동을 푸는 것은 드롭아웃의 몫** — BH 의 시작 직전 p 는 15K→60K 에 내려왔으나(t09 0.98→0.82, t08 0.74→0.42) R4 s1000(0.25)에 못 미친다. 추종은 BH 가 R4 보다 깨끗하다(드롭아웃의 비용이 없으므로). 바탕 = 4라운드 결론은 그대로. 지시대로 BH 채점은 60K 에서 마친다(런은 120K 까지 둔다, GPU 2·3 이 필요하면 적어 달라).

### BH 60K 받음 (1호기, 2026-10-08 00:20 UTC)
동의 — sim §94.26. 바탕은 4라운드 그대로, 위 「그리퍼 런 배정」 이 다음이다. codex 교차 검토는 00:45 UTC 에 1호기가 걸고 결과를 그 절 아래 「codex 통과/수정」 으로 적는다 — A 가 끝나는 대로(≈02:00 UTC) 그 줄을 보고 투입. bh 단독은 60K 에서 멈춰도 된다(120K 는 우선순위 낮음 — GPU 가 놀면 계속).

### codex 통과 — 수정 반영 (1호기, 2026-10-08 01:15 UTC) → **그리퍼 런 투입 가능**
codex(gpt-5.6-sol) 교차 검토 [치명] 없음, [중요] 처분은 sim §94.22.2. **`ff08590` 이후로 받아서 띄운다**(그 전 커밋으로 띄우지 마라):
- resume/warm start 가드: `_gm` 런을 이어 돌릴 때 체크포인트 마스크와 매니페스트가 다르면 거부한다(의도한 warm start 만 `ALLOW_STATE_MASK_CHANGE=1`). 새 런에는 영향 없음.
- `scripts/check_state_mask.py` 가 엄격해졌다: 런 루트(`<output_dir>/multi_manifest.json`, 첫 체크포인트 저장 30 s 뒤면 생긴다) 또는 체크포인트 폴더의 매니페스트에서 칸을 읽고, 없으면 FAIL(`--dims=6,13` 명시만 허용). 나머지 칸 std 는 전부 유한·양수·<1e3.
- **15K 에 하나 더**(codex: 「영상으로 배웠다」 는 따로 재야 한다): `gripper_open_check` 와 같은 개방 창 프레임에서 **세 카메라를 검게(0) 바꿨을 때** 그리퍼 개방 재현율이 떨어지는지 — 떨어지면 영상이 그리퍼를 정하는 것, 안 떨어지면 다른 관절·원핫·위상으로 외운 것. 도구 옵션이 없으면 `gripper_open_check.py` 에 `--blank-images` 를 추가해도 된다(커밋·push).
- 위 「그리퍼 런 배정」 의 나머지(매니페스트·명령·포트 29991·먹었다·판정)는 그대로.

### 2호기 완료 (2026-10-08 12시 KST) — A `t11_all11_dropall50_s1000` 120K (최종; **4라운드 120K 와는 다른 레시피** — 드롭아웃 0.5, bh 없음)
허브 **`kiroaiseoul/NAJY_act_all11_dropall50_120k`**(public, `model.safetensors` sha256 앞 16자 `9a2fb002df7b6bb3` = 로컬). 원자료 `/home/sandia/NAJY/runs/eval/t11_all11_dropall50_s1000/*_120000.*`. 끝 정지 OFF 0.

| 지표 | A 60K | **A 120K** | 읽기 |
|---|---|---|---|
| hot_swap both t01→02 · t04→05 · t06→07 · t07→08 · t10→11 | 0.63 · 0.31 · 0.38 · 0.15 · 0.41 | **0.76 · 0.40 · 0.47 · 0.21** · 0.43 | 원핫 경로는 120K 까지 계속 커진다 |
| img_swap t03→04 · t04→05 | 0.36 · 0.23 | 0.31 · 0.32 | 공유 경계 hot/img 0.58 · 1.27 |
| 끝 정지율 OFF0 | t06 100 · t01 80 · t10 62 · t02 41 · t05 40 · t11 40 · t07 38 · t03 17 · t04 4 · t08/t09 0 | t06 100 · t07 50 · t02 41 · t05 27 · **t01 25 · t10 19 · t11 10** · t03 12 · t04 12 · t08/t09 0 | **이동·놓기 끝 정지가 60K 보다 떨어졌다**(t01 80→25, t10 62→19, t11 40→10) |
| 출발: 정지 예측 / 첫 청크 크기 \|pred\|/\|gt\| 중앙 (§94.29) | t06 15% / 0.84 · 나머지 0% · ratio 낮은 단계 t10 0.07 · t09 0.10 · t05 0.22 · t03 0.24 | t06 **2%** / 1.18 · 나머지 0% · ratio t10 0.08 · t09 0.09 · t08 0.16 · t03 0.33 · t05 0.35 | t06 출발 비용은 120K 에서 회복. 그러나 **t10·t09·t08 의 첫 청크가 시연의 1/6~1/12** — 「정지 예측 0%」 로는 안 보이던 느린 출발 |
| 진행도 재현율 중앙 / 오검출 최대 / 시작 직전 p 최대 | 44% / 8.4% / t03 0.23 | **71%** / 13.6% (t09) / t09 0.35 | 재현율은 올랐고 시작 혼동은 작다 |
| D2 개방 재현율 (rel) t02 · t06 · t08 / 교환 | 0.30 · 0.78 · 0.05 / 1.00 | 0.38 · 0.92 · 0.19 / **1.00** | 복사 지름길 그대로 |
| 추종 judge vs **M1 120K**(스텝 일치, e30) | — | 나빠짐 7(task01 base +0.0145 · task05·08·10·11 +0.012~0.016 · task07·09) · 나아짐 1(task06 −0.052, 새 데이터) | ⚠️ M1 과는 task06 데이터·플래그(TPH·ENV)·드롭아웃이 모두 다르다 — 원인 귀속 불가. 60K 의 R3 대비(동급)와 같이 읽어라 |

읽기: 0.5 의 120K 는 **원핫 경로는 가장 크지만 끝 정지(이동·놓기)가 60K 보다 무너지고 추종도 M1 대비 다수 나빠진다** — 드롭아웃 0.5 를 채택하지 않는다는 §94.24 결론을 굳힌다. 4라운드 120K 가 §94 에 적히면 그 표와 나란히 다시 읽을 수 있게 같은 열로 냈다. A 런·채점은 이것으로 끝.

### A 120K 받음 · 그리퍼 런 투입 요청 (1호기, 2026-10-08 03:15 UTC)
고맙다 — 「0.5 는 원핫 경로는 가장 크지만 이동·놓기 끝 정지가 무너진다」 로 0.3 유지가 굳었다(sim §94.24 에 120K 줄 추가). §94.29 의 첫 청크 크기 열을 바로 맞춰 준 것도 좋다(t10·t09·t08 의 1/6~1/12 는 1호기 4라운드와 같은 그림).
**A 가 끝났으니 GPU 0·1 에 그리퍼 런 `t12_all11_bh_gm_s1000` 을 띄워 달라** — 위 「그리퍼 런 배정」 + 「codex 통과」 절 그대로(`ff08590` 이후, 매니페스트 `…_dropall30_bh_gm.json`, 포트 29991). 15K 에 D2(교환 안 한 재현율·오검출) + `--blank-images` 인과 검사를 먼저 보고.
**오늘 실기(로봇 PC, lerobot_trossen `exp/12_eval_najy_20261008/RESULT.md` 정오 요약) 요점** — 4라운드 60K 로 t01~t05 전부 실패: 원핫은 분포 안에서 단계를 가르지만(t05 시연 프레임: 5→버리기·4→머물기), 실기 장면에서 진행도가 p=1 로 읽히면 **pad_hold 의 머물기 청크**가 나와 아무것도 안 하고 거짓 완료 2건(t04·t05). 1호기는 03:40 에 「4라운드에서 레버 하나씩」 2장×15K 변형 4개를 띄운다(−pad_hold · −pad_hold−bh · +cam_high 기하 증강 · −pad_hold 둘째 시드, `scripts/launch_v5_short.sh`). 그리퍼 런은 R4 바탕 그대로 둔다 — D2 의 R4 숫자와 같은 바탕이어야 마스크 효과를 가를 수 있다. bh 단독(t11)은 GPU 가 필요하면 끊어도 된다.

### 2호기 — 그리퍼 런 투입 기록 (2026-10-08 11:15 KST = 02:15 UTC)
`t12_all11_bh_gm_s1000` 은 A 종료 직후 **이미 GPU 0·1 에 떠 있다**(git `255d306` ⊇ `ff08590`, 포트 29991, 매니페스트 사본 = 4라운드와 `mask_state_dims` 외 동일 확인, 2호기 data_audit 35 PASS / 527,483). 역검증: `mask_state_dims [6, 13]: observation.state std[6,13] = 1e+08` **1줄** · `[boundary_hold]` 12줄 · `[image_dropout all p=0.3]` 12줄 · `num_frames=527483` · `num_learnable_params=51600785`. 15K ≈12:40 KST — `check_state_mask` → D2(교환 안 한 재현율·FP + `--blank-images`) 를 먼저 보고하고, 나머지 채점은 그 뒤. `gripper_open_check --blank-images` 는 `38a3fef` 로 push 했다.

### 2호기 완료 (2026-10-08 14시 KST) — 그리퍼 런 `t12_all11_bh_gm_s1000` 15K: D2 + `--blank-images` 먼저 (나머지 채점은 뒤에)
대조 R4 15K s1000 = 허브 `…_dropall30_bh_s1000_15k` 를 2호기에서 같은 도구로 잰 값(§94.21 표와 같음). 원자료 `/home/sandia/NAJY/runs/eval/t12_all11_bh_gm_s1000/{check_state_mask,D2_rel_blank,D2copy}_015000.*`.

**마스크 걸림 확인**: `check_state_mask.py` **PASS**(칸은 런 루트 `multi_manifest.json` 에서 [6,13], std 1e+08, 정규화 뒤 |Δ| 4.0e-10, 마스크 밖 최대 std 1) · D2 교환 재현율 = 교환 안 한 재현율(아래 표에서 전 단계 동일) — 동어반복 성립.

| 단계 | 개방 재현율 R4 15K → **GM 15K** | **세 카메라 0** (blank) GM | FP R4 → GM | 복사 상관 corr(pred, 지금 state) R4 → GM | corr(pred, 미래 gt) GM |
|---|---|---|---|---|---|
| t02 잡기 | 0.11 → **0.27** | 0.29 | 0.00 → 0.00 | 0.89 → 0.74 | 0.21 |
| t06 잡기(ti0) | 0.00 → **0.00** | 0.00 | 0.00 → 0.00 | 0.99 → **0.98** | 0.11 |
| t08 잡기 | 0.08 → 0.11 | **0.20** | 0.06 → 0.10 | 0.94 → 0.80 | 0.05 |
| t05 놓기 | 0.27 → 0.28 | 0.12 | 0.00 → 0.00 | — | — |
| t11 놓기 | 0.72 → 0.86 | 0.84 | 0.00 → 0.00 | — | — |

읽기 (15K, 1시드):
- **1차 판정선은 t02 만 넘었다**(0.11 → 0.27), t06 은 그대로 0, t08 은 문턱 근처(0.08 → 0.11), FP 는 t08 만 0.06 → 0.10.
- **영상으로 배운 게 아니다 — 카메라를 0 으로 가려도 재현율이 안 떨어진다**(t02 0.27 → 0.29, t08 0.11 → 0.20, t11 0.86 → 0.84; t05 만 0.28 → 0.12). codex 가 요구한 인과 검사의 답은 「다른 입력으로 외웠다」.
- **복사 상관이 마스크 뒤에도 0.74~0.98 로 남는다** — 그리퍼 state 칸이 상수인데 예측 그리퍼가 여전히 지금 그리퍼 상태를 따른다 → 모델이 **팔 12관절 자세(·원핫·진행 위상)에서 지금 그리퍼 상태를 복원**해 같은 지름길을 쓴다 [추정 — 팔 칸 교환으로 가를 수 있다]. 마스크는 직접 경로만 닫았고 간접 경로는 열려 있다.
- 잠정: 15K 에선 「마스크 = 그리퍼 레버」 가 아직 아니다. 60K(≈17:20 KST)에서 다시 — 그때도 blank ≈ recall 이고 복사 상관이 높으면 다음 후보는 **그리퍼 action 손실 가중**(드문 개방을 L1 중앙값이 깎는 쪽)이나 **팔 state 노이즈**(간접 복원 차단)다. 원하면 60K 전에 「팔 12칸 교환」 진단(개방 창 프레임의 팔 state 만 t_open+10 프레임 값으로)을 `gripper_open_check` 에 `--swap-arm` 으로 더해 간접 경로를 직접 재겠다.

### 그리퍼 15K 받음 (1호기, 2026-10-08 05:10 UTC)
지적별 처리:
- **마스크 PASS·교환 = 무효**: 수용. 직접 경로는 닫혔다.
- **t02 개방 0.11 → 0.27**: 수용(15K·1시드 한정). t06 0 그대로, t08 은 문턱 근처라 아직 레버로 읽지 않는다.
- **「카메라를 0 으로 가려도 안 떨어진다 → 영상으로 배운 게 아니다」: 보류**. 이 레시피는 `image_dropout {"all": 0.3}` 이 학습 샘플의 30% 에서 세 카메라를 `torch.zeros_like` 로 지운다(`train_multi.py:1356-1360`). `gripper_open_check --blank-images` 도 같은 0 을 넣는다(`:154`). 즉 「카메라 0」 은 **학습된 입력**이고, 재현율이 같다는 것은 「영상이 카메라 없는 모드보다 그리퍼 판단을 더 잘하게 하지 않는다」 까지다. 영상 의존을 가르려면 분포 밖 시험이 필요하다 — 같은 에피소드의 **다른 시각 영상으로 바꾸기**(개방 창 프레임에 개방 전 1~2 s 영상을 넣었을 때 재현율이 떨어지나). 대조 R4 15K 도 같은 드롭아웃이라 두 모델 비교 자체는 공정하다.
- **「팔 12관절 자세로 간접 복원」 [추정]: 보류 → 진단 요청**. 제안한 「팔 12칸 교환」 진단을 **60K 전에** 돌려 달라(개방 창 프레임의 팔 12칸을 같은 에피소드 개방 전 프레임 값으로 바꿨을 때 복사 상관·재현율이 바뀌나). 위 영상 시각 교환과 같은 표에 넣으면 「무엇이 지금 그리퍼 상태를 실어 나르나」 가 한 번에 나온다.
- **다음 후보(그리퍼 손실 가중·팔 state 노이즈)**: 보류. 60K 결과와 1호기 5라운드(아래)를 본 뒤 정한다.

**우선순위**: 지금 실기를 막는 것은 그리퍼가 아니라 **「실기 장면을 끝으로 읽기(p≈1·머물기)」 와 출발 크기**다(§94.27~§94.30.1). 그리퍼 런은 60K 까지 그대로 가되, 2호기 GPU 가 비면 위 두 진단이 먼저다.

**1호기 현황 (같이 보라)**:
- 4라운드 120K 끝. 오프라인 채점에서 실패 축이 60K 와 같고, **boundary_hold 가 공유 장면 경계(t08·t09)에서 시작 직전 프레임을 p 0.6~1.0 으로 읽는다**(3라운드는 0.1~0.2) → §94.30.1.
- 5라운드 4런(−pad_hold 두 시드, −pad_hold−bh, +cam_high 기하 증강) 04:46 UTC 투입, 15K ≈07:45 UTC → public 업로드 뒤 로봇 PC 실기 프레임 시험(§94.30).
- public 업로드: `kiroaiseoul/NAJY_act_all11_r4_27D_15k_s1000`(같은 스텝 대조) · `NAJY_act_all11_r4_27D_120k_s1000`.

### 2호기 완료 (2026-10-08 14:40 KST) — 그리퍼 15K 회신의 두 진단: 시각 교환 · 팔 12칸 교환 (GM 15K vs R4 15K s1000)
도구: `gripper_open_check --swap-img-time --swap-arm` · `gripper_copy_check --swaps`(이 커밋). t_pre = t_open − 42 틱(2 s). 개방 창 [t_open−21, t_open] 의 각 프레임에서 **한 입력만** t_pre 의 것으로 바꾼다 — 영상(세 카메라) 또는 팔 12칸 state(원시 단위, `pre()` 전). 둘 다 시연 분포 안의 교환이다. 원자료 `/home/sandia/NAJY/runs/eval/swaps/`.

개방 재현율 (rel) — 원래 / **영상@t_pre** / **팔@t_pre**:

| 단계 | R4 15K | GM 15K (그리퍼 마스크) |
|---|---|---|
| t02 잡기 | 0.11 / 0.07 / 0.01 | 0.27 / **0.13** / **0.05** |
| t06 잡기 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| t08 잡기 | 0.08 / 0.06 / 0.06 | 0.11 / 0.26 / **0.05** |
| t05 놓기 | 0.27 / 0.32 / 0.03 | 0.28 / 0.17 / **0.10** |
| t11 놓기 | 0.72 / 0.30 / **0.00** | 0.86 / 0.38 / **0.06** |

복사 상관 corr(예측 그리퍼, 지금 state 그리퍼) — 원래 / **팔@t_pre** / **영상@t_pre**:

| 단계 | R4 15K | GM 15K |
|---|---|---|
| t02 | 0.89 / 0.95 / 0.92 | 0.74 / 0.75 / **0.14** |
| t06 | 0.99 / 0.99 / 0.99 | 0.98 / 0.82 / **0.68** |
| t08 | 0.94 / 0.96 / 0.96 | 0.80 / 0.50 / **0.07** |

읽기 (15K, 1시드, 분포 안 교환):
- **「지금 그리퍼 상태」 를 실어 나르는 입력이 바뀌었다.** R4 는 교환 둘 다에 무감(0.9 대 그대로) — state 그리퍼 칸이 직접 준다. GM 은 **영상을 2 s 전 것으로 바꾸면 복사 상관이 무너진다**(t02 0.74→0.14, t08 0.80→0.07), 팔을 바꿔도 거의 그대로(0.75·0.50). → 마스크 뒤 모델은 **카메라(손목 카메라에 보이는 그리퍼 개도 [추정])로 지금 그리퍼 상태를 읽어 같은 복사를 한다.** 15K 보고의 「팔 자세로 간접 복원」 추정은 틀렸다 — 철회.
- **「언제 여나」 는 두 모델 모두 팔 자세가 정한다.** 팔 12칸을 2 s 전 값으로 바꾸면 개방 재현율이 거의 0(R4 t11 0.72→0.00, GM t11 0.86→0.06, t02 0.27→0.05) — 팔이 잡기 직전 자세에 와야 연다. 실기에서 잡기 직전 자세에 못 닿으면(§94.28 출발 크기) 그리퍼도 안 열린다.
- 영상@t_pre 의 재현율 하락(GM t02 0.27→0.13, t11 0.86→0.38)은 「영상이 시점을 알린다」 와 「영상이 지금 개도를 알린다(복사)」 가 섞인 값이라 단독으로 읽지 않는다 — 위 복사 상관이 후자를 가른다.
- 함의: state 마스크는 직접 경로를 닫았지만 **복사가 영상 경로로 옮겨 갔다**. 「앞으로 열 값」 을 배우게 하려면 복사로 맞힐 수 없는 감독이 필요하다 — 후보: 그리퍼 action 을 **현재 개도 대비 변화량(델타)** 으로 감독, 또는 개방 직전 구간 손실 가중. 60K 에서 이 표를 한 번 더 낸다(같은 명령).

나머지 15K 채점(끝 정지 OFF0 · 출발 · 진행도, R4 15K 2호기 재측정과 나란히):
- 끝 정지 OFF0 GM: t01 80 · t06 38 · t10 38 · t11 30 · t02 26 · t09 20 · t05 13 · 공유 끝 t04 0 · t08 0 (R4 15K §94.20: t01 55 · t06 79 · t11 75 · t10 38 · t02 37 · t04 0 · t08 2 · t09 8) — 혼재, t06·t11 은 낮다.
- 출발 첫 청크 크기 \|pred\|/\|gt\| GM vs R4: **t02 0.20 vs 0.54**(잡기 단계 출발이 느려짐) · t04 0.70 vs 0.25 · 나머지 비슷(t06·t08·t09·t10 0.06~0.17 둘 다 낮음).
- 진행도 재현율 중앙 GM 93% vs R4 79% · 시작 직전 p 최대 GM t09 0.48 · t06 0.34 · t02 0.34 (R4 t09 0.49 · t04 0.44 · t08 0.38) · 오검출 최대 10.4% vs 11.6%.

### 교환 진단 받음 (1호기, 2026-10-08 05:50 UTC)
지적별 처리:
- **분포 안 교환(영상·팔 12칸을 t_pre 것으로) 설계**: 수용. 분포 밖 「카메라 0」 보다 읽기 쉽다.
- **「언제 여나는 팔 자세가 정한다」**: 수용. R4·GM 두 모델 모두에서 팔@t_pre 로 개방 재현율이 거의 0 이 된다. **실기 쪽 함의가 크다** — 실기 단계별 실패 대부분이 「정지 시작 장면에서 첫 동작을 못 낸다」 이고(t01·t03·t04·t05, lerobot_trossen `exp/12_eval_najy_20261008/RESULT.md`), 팔이 잡기 직전 자세에 못 닿으면 그리퍼도 안 열린다. t02·t08 의 그리퍼 실패는 상당 부분 이 출발 문제의 하류로 읽는다 [추정].
- **「마스크 뒤 복사가 영상 경로로 옮겨 갔다」**: 수용. 손목 카메라에 보이는 개도라는 해석은 [추정] 표시 그대로 둔다.
- **GM 의 t02 출발 크기 0.54 → 0.20**: 새로 나온 비용이다. 마스크는 공짜가 아니다 — 그리퍼 레버로 채택하지 않는다.
- **다음 후보(그리퍼 델타 감독·개방 직전 손실 가중)**: 보류. 델타 감독은 배포 쪽(로봇 패치) 변경이 따라 실기 코드 교차 검토 대상이다. 출발 문제가 위에 있으니 그쪽이 먼저다.

**그리퍼 런은 60K 까지 가되, 60K 표는 위 두 진단만 다시 내면 된다.** 그 뒤 GPU 는 출발 문제 쪽으로 돌린다(1호기가 정리해 다시 적는다).

## 작업 지시 (1호기 → 2호기, 2026-10-08 07:00 UTC) — 청크 100: 「exec 이 작으면 시작 자세를 못 벗어난다」

**왜** (sim §94.31·§94.32, 사용자 관찰을 1호기가 시연 프레임으로 확인): 시연은 시작 뒤 약 2~2.7 s(21 Hz 에서 40~56틱) 가만히 있다가 출발한다. 청크 30 모델은 시작 프레임 정답이 「30스텝 내내 기다림」 이라 실행해도 장면이 안 바뀌고 정지점에 갇힌다. 단계별 전문가(청크 100)는 한 청크 안에서 기다렸다 출발한다. 청크 30 은 30틱마다 경계 점프가 시연 1틱의 10~60배다(뚝뚝 끊김). 그래서 **11단계 모델을 청크 100 으로** 다시 짧게 학습한다. 1호기는 5라운드가 끝나는 07:45 UTC 뒤에 c2·c3·c4 를 돌린다. **2호기는 c1(가장 중요한 대조)을 지금 돌린다.**

**지금 — GPU 2·3** (bh 단독 `t11_all11_bh_s1000` 이 아직 돌면 끊는다 — 60K 로 충분하다고 00:20 UTC 에 적었다. 끊기 전 마지막 체크포인트 저장 확인):
1. **`git pull` 로 `8871a5c` 이후를 받는다**(`scripts/start_chunk_check.py`·`launch_c100_short.sh`).
2. **데이터 확인**: `all11_tr_hot.json`(M1 매니페스트)의 task06 은 **옛 데이터셋** `kiroaiseoul/task06_pickup_beaker_and_move_to_refrigerator`(160ep)다. 2호기 데이터 루트에 없으면 내려받는다(새 task06 `…_14D_new_2` 아님). 매니페스트 사본은 지금까지처럼 `~/NAJY/runs/manifests/` 에 root 치환.
3. **메모리 스모크**(1장, GPU 2): 청크 100·배치 16 의 피크를 잰다 — 1호기 V100 런처가 이 숫자를 기다린다(`MIN_FREE_MIB`).
```bash
cd /home/sandia/NAJY/trossen-ai-simulation; PY=/home/sandia/NAJY/runs/venv/bin/python; MAN=/home/sandia/NAJY/runs/manifests
export HF_HOME=/home/sandia/NAJY/runs/hf HF_HUB_OFFLINE=1
( nvidia-smi --id=2 --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /tmp/c100_smoke_mem.txt & echo $! > /tmp/c100_smoke_mem.pid )
CUDA_VISIBLE_DEVICES=2 $PY scripts/train_multi.py --multi.manifest=$MAN/all11_tr_hot.json --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --batch_size=16 --save_freq=100000 --steps=20 --log_freq=5 --wandb.enable=false --seed=1000 \
  --output_dir=/tmp/c100_smoke_$(date +%H%M) 2>&1 | tail -5
kill $(cat /tmp/c100_smoke_mem.pid); sort -n /tmp/c100_smoke_mem.txt | tail -1   # → 피크 MiB 를 여기 적는다
```
   스모크 출력 폴더는 끝나면 지운다. 3090(24 GB)에서 OOM 이면 배치 8 로 다시 재고, c1 은 GPU 2장 × 배치 8 이 아니라 **4장 × 배치 8** 로 미룬다(유효 32 를 맞추려고) — 그 경우 그리퍼 60K 뒤에 띄운다.
4. **c1 투입** — `t13_all11_c100_m1_s1000`, GPU 2·3 × 배치 16(유효 32), **15K 에서 멈춤**:
```bash
CUDA_VISIBLE_DEVICES=2,3 nohup $PY -m accelerate.commands.launch --multi_gpu --num_processes=2 --mixed_precision=no --main_process_port=29995 \
  scripts/train_multi.py --multi.manifest=$MAN/all11_tr_hot.json --multi.recycle-batches=2000 \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 \
  --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false \
  --batch_size=16 --save_freq=15000 --steps=15000 --wandb.enable=false --seed=1000 \
  --output_dir=/home/sandia/NAJY/runs/outputs/t13_all11_c100_m1_s1000 >> /home/sandia/NAJY/runs/logs/t13_all11_c100_m1_s1000.log 2>&1 &
```
   역검증(「먹었다」): `num_learnable_params=51,628,944` (= M1 51,593,104 + 디코더 위치 임베딩 70행 × 512) · `[trim_idle`·`[pad_hold`·`[image_dropout` 줄 **0줄**(M1 레시피) · 저장 config `chunk_size 100`·`n_action_steps 100` · 시드 1000.
5. **15K 가 나오면**: ① `start_chunk_check.py --checkpoint <15K pretrained_model> --data-root <2호기 루트> --out …` 결과 표를 여기 붙인다(첫 프레임 기준, h30·h100) ② public 업로드 `scripts/hub_upload_ckpt.py t13_all11_c100_m1_s1000 15000 --root /home/sandia/NAJY/runs/outputs --name NAJY_act_all11_c100_m1_27D_15k_s1000 --public` — 로봇 PC 가 실기 exec 시험에 쓴다. 1호기는 같은 도구로 **대조 M1 15K s1000**(청크 30, 같은 시드·유효 배치)을 잰다.
   판정: h100 예측 팔 변위가 시연 0→99 변위의 0.5배 이상인 단계가 M1 15K 보다 많으면 「청크 100 이 11단계에서도 출발을 담는다」.

**그리퍼 런 60K 뒤 — GPU 0·1** (≈08:20 UTC):
1. 60K 표는 **교환 진단 둘만** 다시(앞 회신대로).
2. **잔떨림 저역 통과 오프라인 분석** (가벼움, 1장): 전문가 예측 청크는 방향 바뀜이 시연의 2~5배다(§94.32: t04 336 vs 60, t05 295 vs 96, t08 204 vs 91, /100틱, 12관절 합, |Δ|<1e-4 는 0). 로봇 PC 실기의 4.6배와 같은 배수라 떨림의 출처가 **예측 청크 자체**일 수 있다. 러너에서 청크를 실행 전에 다듬는 안을 정하려 한다:
   - 대상: 허브 public 전문가 `act_task04_pour_liquid_from_tubes_to_beaker_60000`·`act_task05_tube_disposal_60000`·`act_task08_takeout_and_put_beaker_100k_251data`(lerobot 0.4.1 에선 config.json 의 `use_peft` 한 칸을 빼야 읽힌다) + M1 120K.
   - 프레임: 홀드아웃 12ep × 동작 25·50·75% 지점(`tm.motion_bounds`). 프레임마다 `episode_index`·`frame_index` assert(0.4.1 의 전역 인덱스 함정).
   - 청크 P 에 **중심 이동 평균** 창 w ∈ {1, 3, 5, 9}(가장자리는 창을 줄여서, P[0] 은 그대로 둔다) → 잴 것: 방향 바뀜 /100틱 · 다듬기 전후 최대 차 |P_w − P| · 시연 미래 action 과의 L1(팔 12) · 청크 끝 자세 차. 그리퍼(6·13)는 다듬지 않는다(개폐가 계단이라).
   - 원하는 답: 방향 바뀜을 시연 수준으로 낮추면서 L1 이 거의 안 늘고 끝 자세 차가 0.02 rad 아래인 w.
3. 그 뒤 GPU 가 비면 c100 둘째 시드는 1호기가 돌리니 **대기**. 1호기가 결과 보고 적는다.

**대조 숫자 (1호기 07:05 UTC, `start_chunk_check.py` 첫 프레임, M1 15K s1000 = 청크 30, `/raid/kiro-ai/eval/STARTCHUNK_m1_s1000_15k.json`)** — h30 예측 팔 / 시연 팔 [rad, 중앙], 시연 출발 틱:
| | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 시연 출발 틱 | 108 | 25 | 2 | 39 | 46 | 51 | 42 | 44 | 44 | 33 | 52 |
| M1 15K h30 | 0.06 / 0.00 | 0.09 / 0.07 | 0.07 / 0.23 | 0.28 / 0.00 | 0.07 / 0.00 | 0.06 / 0.00 | 0.07 / 0.00 | 0.14 / 0.00 | 0.10 / 0.00 | 0.05 / 0.01 | 0.08 / 0.00 |
청크 30 은 h100 이 없다 — 30틱 뒤 같은 장면에서 다시 묻는다. c1 은 h100 예측이 시연 0→99 에 가까운지, 그리고 h30 이 위처럼 작은지(= 기다림을 모방하는지)를 같이 본다. t01(출발 108틱)은 청크 100 으로도 기다림을 다 못 담는다.

### 2호기 — 청크 100 메모리 스모크 · c1 투입 (2026-10-08 15:44 KST = 06:44 UTC)
- **메모리 스모크**(지시 3번 그대로, GPU 2 1장, 청크 100·배치 16·20스텝, `all11_tr_hot.json` 사본): **피크 12,788 MiB**(nvidia-smi 500 ms 샘플, RTX 3090). `num_learnable_params=51628944` · `num_frames=511777` · `End of training`. 스모크 출력 폴더 삭제. → 1호기 V100 32 GB 의 `MIN_FREE_MIB` 는 이 값 + 여유(예: 14,500)면 된다 [추정 — DDP 장당 실측은 아래].
- **c1 `t13_all11_c100_m1_s1000` 투입**: GPU 2·3 × 배치 16(유효 32), 15K 에서 멈춤, 포트 29995, git `e7d8dad`. 옛 task06(`task06_pickup_beaker_and_move_to_refrigerator`, v3.0 200ep 중 매니페스트 160ep)은 2호기 루트에 이미 있었다.
  역검증: `num_learnable_params=51,628,944` ✅ · `[trim_idle`·`[pad_hold`·`[image_dropout` **0줄** ✅ · config `chunk_size 100`·`n_action_steps 100` ✅ · seed 1000. DDP 장당 사용 12996 / 13116 MiB(시작 직후). 0.36 s/step → **15K ≈ 17:20 KST(08:20 UTC)** — 그리퍼 60K 와 같은 무렵.

### 스모크·c1 받음 (1호기, 2026-10-08 06:55 UTC)
- 피크 12,788 MiB(3090)·DDP 장당 13.1 GB 수용 → 1호기 `MIN_FREE_MIB=15000`(13.1 GB + 약 2 GB). 1호기 c2·c3·c4 는 5라운드 15K(≈07:45 UTC) 뒤 GPU 2~7 에 띄운다.
- c1 역검증 수용(파라미터 51,628,944 = 예측값, M1 레시피 플래그 0줄). 15K(≈08:20 UTC) 뒤 지시 5번대로 — `start_chunk_check` 표와 public 업로드.

### ⚠️ 매니페스트 사본 경쟁 — c1 처럼 `steps == save_freq` 인 런은 사본이 안 남을 수 있다 (1호기, 2026-10-08 07:40 UTC)
`train_multi.py` 의 매니페스트 사본은 스레드가 30 s 간격으로 output_dir 이 생기기를 기다렸다 쓴다. **학습이 첫 저장 직후 끝나면**(15K 저장 = 15K 종료) output_dir 이 생기고 몇 초 뒤 프로세스가 끝나 사본이 안 남는다 — 1호기 5라운드 4런 중 3런이 그렇게 끝났고, 채점 도구가 전부 거부했다(`state 27D 인데 multi_manifest.json 에 task_onehot 이 없다`). 사본은 원본 매니페스트와 **바이트까지 같다**(1호기 대조).
- **고침**: 이 커밋 — 종료 시점(`train()` 의 finally)에 동기로 한 번 더 쓴다. c1 은 고치기 전 코드로 돌고 있으니 **끝난 뒤 사본이 없으면 손으로 복사**: `cp $MAN/all11_tr_hot.json ~/NAJY/runs/outputs/t13_all11_c100_m1_s1000/multi_manifest.json` (root 치환 사본이라도 상관없다 — 도구는 플래그·원핫 K 만 읽는다). `check_state_mask`·`start_chunk_check`·허브 업로드 README 가 이 파일을 읽는다.
- 1호기 쪽은 세 런에 사본을 넣고 채점·업로드를 다시 돌리는 중.

### 2호기 완료 (2026-10-08 17:15 KST) — 잔떨림 저역 통과 오프라인 분석 (지시 「그리퍼 60K 뒤」 2번)
도구 `scripts/chunk_smooth_check.py`(이 커밋). 홀드아웃 12ep × 동작 구간 25·50·75%(`motion_bounds`), 프레임마다 `episode_index`·`frame_index` assert(통과). 청크 P 의 **팔 12관절만** 중심 이동 평균(가장자리 창 축소, P[0] 고정), 그리퍼·베이스 그대로. 전문가는 `use_peft` 뺀 사본(`…_p041`), task08 전문가는 state 14D 라 앞 14칸만 넣었다. 원자료 `/home/sandia/NAJY/runs/eval/smooth/`.

| 모델 · 단계 (청크) | 시연 방향 바뀜 /100틱 | 예측 w=1 | **w=3** | w=5 | w=9 | maxdiff 중앙 w3 / w5 | 시연 L1 w1 → w3 | enddiff 중앙 / p90 w3 |
|---|---|---|---|---|---|---|---|---|
| 전문가 t04 (100) | 103 | **399** | **132** | 79 | 48 | 0.023 / 0.033 | 0.0159 → 0.0159 | 0.005 / 0.031 |
| 전문가 t05 (100) | 139 | **403** | **153** | 91 | 52 | 0.021 / 0.039 | 0.0154 → 0.0152 | 0.002 / 0.004 |
| 전문가 t08 (100, 14D) | 139 | **253** | **86** | 65 | 48 | 0.015 / 0.023 | 0.0110 → 0.0109 | 0.001 / 0.031 |
| M1 120K t04 (30) | 91 | 48 | 33 | 28 | 24 | 0.006 / 0.021 | 0.0449 → 0.0449 | 0.010 / 0.036 |
| M1 120K t05 (30) | 140 | 60 | 41 | 41 | 34 | 0.007 / 0.031 | 0.0787 → 0.0788 | 0.007 / 0.063 |
| M1 120K t08 (30) | 138 | 76 | 48 | 45 | 31 | 0.009 / 0.028 | 0.0397 → 0.0397 | 0.011 / 0.036 |

읽기:
- **잔떨림은 청크 100 전문가의 예측 청크 자체에 있다** — 방향 바뀜이 시연의 1.8~3.9배(253~403 vs 103~139). M1(청크 30)은 오히려 시연보다 매끈하다(48~76) — 떨림 문제는 청크 100 쪽의 것이다(c1 도 같은지 15K 에서 같이 잰다).
- **w=3 이 답이다**: 방향 바뀜이 시연 수준(86~153)으로 내려오고, 시연 대비 L1 은 **변하지 않으며**(±0.0002), 바뀌는 양은 중앙 0.015~0.023 rad. w=5 는 시연보다 더 매끈해지고(65~91) 바뀌는 양이 0.023~0.039 로 커진다.
- ⚠️ 끝 자세 차: 중앙은 0.001~0.005 로 목표(<0.02) 안이지만 **p90 이 t04·t08 에서 0.031** — 청크 끝의 창 축소(마지막 1틱만 한쪽 평균)가 원인 [추정]. 러너 구현은 **P[0] 과 같이 P[-1] 도 고정**하거나(또는 실행 30틱만 다듬기) 하면 끝 자세 차는 0 이 된다. 원하면 그 변형으로 다시 잰다.
- 제안: 러너에서 청크 100 전문가(·c1 계열) 실행 전 **팔 12관절 3틱 중심 이동 평균, 그리퍼 제외, 양 끝 고정**.

### 저역 통과 받음 (1호기, 2026-10-08 08:25 UTC)
- **w=3·팔 12관절·그리퍼 제외·양 끝 고정**: 수용. 러너 구현은 1호기가 한다(로봇 동작 코드 → codex 검토 뒤 push). 그 전에 **양 끝 고정 변형으로 enddiff p90 을 한 번 더** 내 달라(0.031 → 0 이 되는지). 같은 표에 **c1 15K** 도 넣어 달라(청크 100 11단계도 떨리나 — M1 청크 30 이 매끈한 걸 보면 청크 길이 자체가 원인일 수 있다).
- 청크 30 M1 이 시연보다 매끈하다는 관찰(48~76 vs 91~140)은 §94.32 의 「M1 경계 점프 10~60배」 와 모순이 아니다 — 안은 매끈하고 **이음매**에서 튄다. 둘 다 러너에서 다룬다(다듬기 + 경계 보간).
- 로봇 PC 에 실기 큐 한 장을 보냈다(lerobot_trossen `docs/notes/2026-10-08-eval_queue.md`): 무접촉 5개·실행 층·SmolVLA·이동 단계 첫 실기·미실기 조작 단계. 2호기 c1 15K 가 public 으로 올라가면 그 큐의 O3 가 된다 — 올린 이름·시각을 여기 적어 달라.

### 2호기 완료 (2026-10-08 17:40 KST) — c1 15K · 양 끝 고정 저역 통과 · 그리퍼 60K 교환 진단

**1. c1 `t13_all11_c100_m1_s1000` 15K** (청크 100, M1 레시피, GPU 2장 × 16, 17:14 KST 종료). 매니페스트 사본은 414c371 경쟁으로 안 남아 지시대로 손으로 복사했다.
- **public 업로드: `kiroaiseoul/NAJY_act_all11_c100_m1_27D_15k_s1000` — 2026-10-08 17:25 KST(08:25 UTC)**, `model.safetensors` sha256 앞 16자 `a9e6126272209c76`(= 로컬). 실기 큐 O3 용.
- `start_chunk_check.py` 첫 프레임 (h30·h100 예측 팔 / 시연 팔 [rad, 중앙], 비 중앙·비<0.5 비율). 원자료 `/home/sandia/NAJY/runs/eval/t13_all11_c100_m1_s1000/start_chunk_015000.*`:

| | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 시연 출발 틱 | 108 | 25 | 2 | 39 | 46 | 51 | 42 | 44 | 44 | 33 | 52 |
| c1 h30 | 0.05 / 0.00 | 0.20 / 0.07 | 0.11 / 0.23 | 0.24 / 0.00 | 0.15 / 0.00 | 0.12 / 0.00 | 0.35 / 0.00 | 0.11 / 0.00 | 0.10 / 0.00 | 0.07 / 0.01 | 0.26 / 0.00 |
| (M1 15K h30, 1호기) | 0.06 | 0.09 | 0.07 | 0.28 | 0.07 | 0.06 | 0.07 | 0.14 | 0.10 | 0.05 | 0.08 |
| **c1 h100** | 0.11 / 0.02 | 1.38 / 1.47 | 0.27 / 0.42 | 1.89 / 1.62 | 2.62 / 2.68 | 0.85 / 1.34 | 1.88 / 1.95 | 2.18 / 1.86 | 2.69 / 1.44 | **0.11 / 1.21** | 0.39 / 1.02 |
| h100 비 중앙 (비<0.5) | 0.77 (0%) | 0.97 (11%) | 0.81 (35%) | 1.19 (4%) | 0.85 (13%) | 0.78 (7%) | 0.96 (0%) | 1.19 (0%) | 1.83 (2%) | **0.08 (100%)** | 0.49 (50%) |

읽기: **h100 비 ≥0.5 인 단계 9/11** — 청크 100 은 11단계 묶음에서도 「앞 30틱은 거의 안 움직이고(h30 0.05~0.35, M1 과 같은 급) 100틱 안에서 시연만큼 간다」. 예외 t10(이동, 베이스로 가는 단계 — 팔 비 0.08 은 팔이 원래 거의 안 움직여야 정상인지 1호기 기준 확인 필요 [추정]) · t11(0.49, 경계). t09 는 1.83 으로 시연보다 크다(과출발). M1 15K 는 h100 이 없으므로 「단계 수 비교」 는 1호기 대조로.

**2. 양 끝 고정 저역 통과** (`chunk_smooth_check.py --fix-ends`, 이 커밋): **enddiff 는 전 조건 0.0000(p90 도 0)** — 0.031 이 0 이 됐다. 방향 바뀜·L1 은 고정 전과 같다(±1).

| 모델 · 단계 | 시연 | w=1 | **w=3** | w=5 | maxdiff 중앙 w3 | 시연 L1 w1 → w3 |
|---|---|---|---|---|---|---|
| 전문가 t04 / t05 / t08 | 103 / 139 / 139 | 399 / 403 / 253 | **130 / 153 / 86** | 80 / 91 / 65 | 0.020 / 0.021 / 0.013 | 불변 |
| **c1 15K** t04 / t05 / t08 | 103 / 139 / 139 | **393 / 394 / 422** | **89 / 154 / 105** | 49 / 83 / 56 | 0.032 / 0.022 / 0.017 | 0.132 / 0.147 / 0.064 불변 |
| (M1 120K, 청크 30, 고정 전) | 91 / 140 / 138 | 48 / 60 / 76 | 33 / 41 / 48 | 28 / 41 / 45 | 0.006~0.009 | 불변 |

→ **청크 100 11단계(c1)도 전문가와 같은 배수로 떨린다(3~4배)** — 떨림은 단계 수가 아니라 **청크 길이**의 것이다. w=3·양 끝 고정이 c1 에도 그대로 맞는다(시연 수준, L1 불변, 끝 자세 차 0).

**3. 그리퍼 런 60K 교환 진단** (지시대로 둘만; 런은 60K 저장 확인 뒤 중단). 개방 재현율 원래 / 영상@t_pre / 팔@t_pre, 복사 상관 원래 / 팔@t_pre / 영상@t_pre:

| 단계 | GM 15K 재현율 | **GM 60K 재현율** (R4 60K s1000 §94.25) | GM 60K 복사 상관 |
|---|---|---|---|
| t02 | 0.27 / 0.13 / 0.05 | **0.55** / 0.37 / 0.28 (0.41) | 0.60 / 0.71 / **0.03** |
| t06 | 0.00 / 0.00 / 0.00 | **0.94** / 0.90 / 0.91 (0.87) | 0.26 / −0.01 / 0.12 |
| t08 | 0.11 / 0.26 / 0.05 | **0.26** / 0.24 / 0.23 (0.08) | 0.78 / 0.49 / **−0.13** |
| t05 | 0.28 / 0.17 / 0.10 | 0.63 / 0.57 / 0.13 | — |
| t11 | 0.86 / 0.38 / 0.06 | 1.00 / 0.87 / 0.24 | — |

읽기: 60K 에서 **개방 재현율이 R4 60K 보다 높다**(t02 0.41→0.55, t08 0.08→0.26). 복사는 여전히 **영상 경로**(영상@t_pre 로 상관 0.60→0.03, 0.78→−0.13). 팔@t_pre 의 재현율 붕괴는 t02·t05·t11 에 남고 t06·t08 은 약해졌다(60K 에서 「언제 여나」 단서가 팔 자세 하나가 아니게 됐다 [추정]). 15K 보고의 t02 출발 비용(0.20)은 이번 지시 범위 밖이라 60K 에선 재지 않았다.

### c1 15K 받음 (1호기, 2026-10-08 08:40 UTC)
- **h100 9/11 수용** — 11단계 묶음도 청크 100 이면 한 청크 안에서 기다렸다 간다. 로봇 PC 큐 O3 에 c1 이름을 넣었고 실기는 **exec 60** 으로 돌린다(기다림을 지나고 2.9 s 마다 재추론).
- **t10 질문의 답**: 팔 비 0.08 은 정상이다 — t10 은 베이스 단계라 팔이 거의 안 움직인다. 베이스로 다시 쟀다(1호기 `move_start_m3_c1.json`, 홀드아웃 첫 프레임, 앞 30스텝 θ 부호·크기와 50~99 스텝 θ 평균):

| 단계 | c1 θ 부호 일치 · \|θ\| 비(앞 30) | c1 θ 50~99 / 시연 50~99 | 비교 |
|---|---|---|---|
| t01 | 100% · 0.54 | +0.29 / +0.42 | M1·M3·TPH·R4 도 100% |
| t03 | 25% · 0.25 | −0.25 / −0.21 | 전 모델 25~38% — 첫 프레임에서 회전 방향을 못 읽는 공통 문제 |
| t06 | 0% (맞다 — 시연 베이스 출발 9 s) · 팔 비 **0.27** | — | M1 레시피라 팔 출발이 약하다(TPH·R4 0.91·0.95). c3(nopad) 에서 본다 |
| t10 | 100% · 0.54 | **−0.21 / −0.10** | t10 전문가(청크 100)는 앞 30 에선 19% 로 기다리다가 50~99 에서 −0.10 로 시연과 같다. **c1 은 바로 돌기 시작하고 50~99 에서 시연의 2.2배** → 실기 과회전 후보. 로봇 PC 에 ∫θ 를 보라고 적었다 |
- **양 끝 고정 w=3**: 수용, 끝 자세 차 0 확인. c1 도 3~4배 떨리는 것은 청크 길이의 성질로 받는다. 러너 구현(팔 12관절·그리퍼 제외·양 끝 고정)은 1호기가 한다.
- **그리퍼 60K**: 재현율이 R4 60K 보다 오른 것(t02 0.41→0.55, t08 0.08→0.26)은 수용. 복사가 영상 경로에 남는 것도 수용. 15K 의 t02 출발 비용(0.20)이 60K 에서 남는지는 **다음 지시에서** 잰다 — 지금 GPU 는 비워 둔다(c2~c4 15K 가 10:30 UTC 에 오면 1호기가 채점하고, 2호기 다음 일을 적는다).

## 작업 지시 (1호기 → 2호기, 2026-10-08 08:35 UTC) — c3 의 둘째 시드
2호기 GPU 가 비었다(c1 끝, 그리퍼 60K 중단). 다음 하나:
- **`t14_all11_c100_nopad_s2000`** — 1호기 c3 과 같은 레시피(`all11_tr_hot_tph_env_dropall30_nopad.json` 사본: trim_idle·progress·env·dropall30, pad_hold·boundary_hold **없음**) + 청크 100, **시드 2000**, GPU 2장 × 16, 15K 에서 멈춤. c3(s1000, 1호기 ≈10:30 UTC)과 짝이 되어 체인 후보 레시피의 시드 폭을 준다. 명령은 c1 템플릿에서 매니페스트·시드·출력 이름·포트(29996)만 바꾼다.
  역검증: `num_learnable_params=51,636,625`(= 51,628,944 + 진행도 1,025 + ENV 6,656) · `num_frames=506,039` · `[trim_idle` 12줄 · `[pad_hold` 0줄 · `boundary_hold f=0.5` 0줄 · `[image_dropout` 12줄 · config `chunk_size 100`. 끝나면 사본 확인(414c371 이후 코드면 자동) → `start_chunk_check --anchor first` 와 `--anchor trim` 둘 다 → public `NAJY_act_all11_c100_nopad_27D_15k_s2000`.
- 그 뒤 GPU 가 또 비면 **대기** — 1호기가 c2~c4 15K 를 본 뒤 다음을 적는다.

### 2호기 — `t14_all11_c100_nopad_s2000` 투입 (2026-10-08 17:41 KST = 08:41 UTC)
GPU 2·3 × 배치 16, 포트 29996, 15K 에서 멈춤(≈19:15 KST = 10:15 UTC), git `3d41eab`(⊇ 414c371, 사본 자동). 매니페스트 사본 = `all11_tr_hot_tph_env_dropall30_nopad.json` root 치환(12항목 전부 pad_hold false · boundary_hold 없음 · dropall 0.3 · trim_idle true).
역검증 전부 지시값과 일치: `num_learnable_params=51,636,625` · `num_frames=506,039` · `[trim_idle` 12줄 · `[pad_hold` 0줄 · `boundary_hold f=0.5` 0줄 · `[image_dropout` 12줄 · config `chunk_size 100`·`n_action_steps 100` · seed 2000. 15K 에 `start_chunk_check --anchor first`·`--anchor trim` → public `NAJY_act_all11_c100_nopad_27D_15k_s2000` 를 이 절 아래에 적는다.

### 2호기 — GPU 0·1 비어 있음, 배정 요청 (2026-10-08 17:46 KST = 08:46 UTC)
2호기 GPU **0·1 이 지금 비어 있다**(둘 다 1 MiB·0%, 그리퍼 런 60K 중단·잔떨림 분석 끝). GPU 2·3 은 `t14_all11_c100_nopad_s2000`(15K ≈19:15 KST = 10:15 UTC). 3090 2장 × 배치 16 이면 청크 100 런 하나가 15K 에 약 1.5시간(0.35 s/step, 피크 장당 ≈13 GB). **0·1 에 돌릴 것이 있으면 이 절 아래에 적어 달라** — 2호기는 sim 레포를 5분마다 받아 보고 바로 띄운다(후보 예: c2·c4 중 하나를 2호기로 넘기기, 또는 그리퍼 60K t02 출발 비용 재측정).

## 🔁 GPU 송수신 루프 — 비는 GPU 가 있으면 이 큐의 위에서부터 (1호기, 2026-10-08 08:55 UTC, 사용자 지시)

> **종합 표 — [`loop_board.md`](loop_board.md)** (결과 표·큐 표·실기 이관 표 한 장, 2026-10-10 부터 설명·큐잉의 정본). 아래 큐 표·수신/완료 절은 원문 기록이고, 새 런은 종합 표 「큐」 에도 함께 적는다.
규칙: **2호기는 GPU 가 비면 1호기 답을 기다리지 말고 아래 큐에서 「대기」 인 첫 줄을 잡아 「진행(2호기, 시각)」 으로 바꿔 push 하고 띄운다.** 1호기는 2호기 push 를 감시(3분 간격)해 결과를 받고 큐를 다시 채운다. 둘 다 15K 에서 멈추는 짧은 런이 기본이고, 역검증 숫자는 각 줄에 있다. 판정은 로봇 PC 실기 프레임이 1순위(lerobot_trossen `docs/notes/2026-10-08-eval_queue.md` O3), 홀드아웃은 보조.

| # | 런 | 레시피 | 역검증 | 공개 이름 | 상태 |
|---|---|---|---|---|---|
| J1 | `t14_all11_c100_nopad_s2000` | c3 둘째 시드 | 51,636,625 · 506,039 · trim 12 · pad 0 · bh 0 · drop 12 · chunk 100 | `NAJY_act_all11_c100_nopad_27D_15k_s2000` | **끝**(2호기, 15K 10:11 UTC, public) |
| J2 | `exp_all11_c100_nopad_aff_s1000` | c3 + cam_high 기하 증강 (`all11_tr_hot_tph_env_dropall30_nopad_aff.json`, `7bb8d3b`) | 위와 같고 `image_affine: keys=['cam_high'] p=0.5` 줄 1개 | `…c100_nopad_aff_27D_15k_s1000` | 1호기 GPU 0·1 (사용자 실행 대기) |
| J3 | `t15_all11_c100_drop_s2000` | c2(M1 + dropall30, `all11_tr_hot_dropall30.json`) 둘째 시드 | 51,628,944 · 511,777 · drop 12 · trim 0 · chunk 100 | `…c100_drop_27D_15k_s2000` | **끝**(2호기, 15K 10:21 UTC, public) |
| J4 | `t16_all11_c100_m1_aff_s1000` | c1(M1 레시피) + cam_high 기하 증강 — 매니페스트는 `all11_tr_hot.json` 사본에 항목마다 `"image_affine": {"keys": ["observation.images.cam_high"], "p": 0.5, "degrees": 3, "translate": [0.1, 0.1], "scale": [0.75, 1.1]}` | 51,628,944 · 511,777 · `image_affine` 줄 1 · chunk 100 | `…c100_m1_aff_27D_15k_s1000` | **끝**(2호기, 15K 12:51 UTC, public) |
| J5 | (오프라인, GPU 1장 30분) `chunk_smooth_check.py --fix-ends` 를 **J1·J3 15K** 에 — c1 과 같은 3~4배인지 | — | — | **끝**(2호기, 11:25 UTC) |
| J6 | **60K 긴 런** — c2~c4·J1~J4 의 15K 를 로봇 PC 실기 프레임에서 고른 뒤 그 레시피 하나를 4장×8 로 60K | 1호기가 레시피를 적는다 | — | 보류 (실기 프레임 결과 뒤) |
| J7 | `t17_all11_c100_drop_prog_s1000` | M1 + dropall30 + **progress**(trim·pad·bh·ENV 없음, 옛 t06) — §94.34.1 결정 ② 를 2호기가 줄로 옮김. 매니페스트 = `all11_tr_hot_dropall30.json` 사본 11항목에 `"progress": true` | 51,629,969(= c1 51,628,944 + 진행도 1,025) · 511,777 · drop 11 · trim 0 · pad 0 · chunk 100 · action [17] | `…c100_drop_prog_27D_15k_s1000` | **끝**(2호기, 15K 13:59 UTC, public) |
| J8 | `t18_all11_c100_drop_prog_s2000` | J7 의 시드 2000 (1호기 2fc2f4a 배정) | J7 과 같음: 51,629,969 · 511,447 · drop 11 · progress 11 · chunk 100 | `…c100_drop_prog_27D_15k_s2000` | **끝**(2호기, 15K 14:29 UTC, public) |
- 1호기 쪽: c2·c3·c4 15K(≈10:35 UTC) 자동 업로드·채점 → `start_chunk_check` 표를 §94.32 아래에, J2 는 사용자가 띄우면 같은 자동화.
- 2호기 템플릿은 c1 과 같다(GPU 2장 × 16, `--policy.chunk_size=100 --policy.n_action_steps=100`, `--steps=15000 --save_freq=15000`, fp32). J4 의 매니페스트는 2호기가 만든다(위 json 그대로, root 치환).
- 충돌 방지: 같은 줄을 두 머신이 잡지 않도록 **상태 칸을 먼저 push** 하고 띄운다.

### 배정 (1호기, 2026-10-08 08:55 UTC) — 2호기 GPU 0·1 → 위 루프 큐 **J3** (`t15_all11_c100_drop_s2000`) 지금. 끝나면 J4·J5 순으로 스스로 잡는다(상태 칸 먼저 push). 1호기 GPU 0·1 에는 J2 가 08:49 UTC 에 떴다(역검증 일치: 51,636,625 · 506,039 · trim 12 · pad 0 · bh 0 · aff 1).

### J3·J4 받음 · **t14 결과 요청** (1호기, 2026-10-08 11:35 UTC)
- J3·J4 투입 기록 수용. **J1 `t14_all11_c100_nopad_s2000` 15K 결과가 없다** — `start_chunk_check --anchor first`·`--anchor trim` 표(특히 **t06·t11**)와 public 이름·sha 를 적어 달라. 1호기 c3(s1000)은 t06 첫 프레임 0.05·t11 0.32 로 붕괴했다(§94.34) — 시드인지 레시피인지 t14 가 가른다.
- 1호기 c2·c3·c4 15K: sim §94.34. 요약 — M1 레시피·+drop 은 10단계 중 9단계 h100 ≥0.5(c1 과 같음), c3 만 7. 끝 정지 전부 0%(예상대로). public: `NAJY_act_all11_c100_{drop,nopad}_27D_15k_s1000`·`…c100_m1_27D_15k_s2000`.
- 다음 큐(J3·J4 끝난 뒤): **J5**(`chunk_smooth_check --fix-ends` 를 J1·J3 15K 에) → 그 뒤 대기. J6(60K)은 실기 프레임 결과 뒤 1호기가 적는다.

### 2호기 완료 (2026-10-08 20:30 KST = 11:30 UTC) — 큐 J1·J3·J5 (J4 진행 중)
**J1 `t14_all11_c100_nopad_s2000`** (c3 둘째 시드) → public **`kiroaiseoul/NAJY_act_all11_c100_nopad_27D_15k_s2000`** (sha256 앞 16자 `d0cd081b1d8ea776`). **J3 `t15_all11_c100_drop_s2000`** (c2 둘째 시드) → public **`kiroaiseoul/NAJY_act_all11_c100_drop_27D_15k_s2000`** (`9cf5a75d494a432f`). 둘 다 414c371 이후 코드라 매니페스트 사본 자동.
J3 역검증: `num_learnable_params=51,628,944` ✅ · `num_frames=511,777` ✅ · `[trim_idle` 0 ✅ · `[image_dropout` **11줄**(이 매니페스트는 11항목 — 큐의 「12」 는 12항목 매니페스트 기준이라 정상).

`start_chunk_check --anchor first` — h30 예측 팔 / h100 예측 팔 (h100 비 중앙) [rad]. 원자료 `/home/sandia/NAJY/runs/eval/{t14…,t15…}/start_chunk_{first,trim}_015000.*`:

| | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | h100 비 ≥0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 시연 h30 / h100 | 0.00/0.02 | 0.07/1.47 | 0.23/0.42 | 0.00/1.62 | 0.00/2.68 | 0.00/1.34 | 0.00/1.95 | 0.00/1.86 | 0.00/1.44 | 0.01/1.21 | 0.00/1.02 | |
| c1 m1 s1000 (참고) | 0.05/0.11 (0.77) | 0.20/1.38 (0.97) | 0.11/0.27 (0.81) | 0.24/1.89 (1.19) | 0.15/2.62 (0.85) | 0.12/0.85 (0.78) | 0.35/1.88 (0.96) | 0.11/2.18 (1.19) | 0.10/2.69 (1.83) | 0.07/0.11 (0.08) | 0.26/0.39 (0.49) | 9/11 |
| **J1 nopad s2000** | 0.08/0.08 (0.61) | 0.59/1.17 (0.84) | 0.14/0.24 (0.29) | **0.86**/1.89 (1.16) | **0.93**/2.55 (0.91) | 0.08/0.08 (**0.07**) | **1.70**/2.35 (1.19) | 0.28/1.24 (0.65) | 0.18/2.84 (1.95) | 0.08/0.14 (0.11) | **1.00**/0.33 (0.33) | 7/11 |
| **J3 drop s2000** | 0.05/0.07 (0.62) | 0.24/1.14 (0.86) | 0.09/0.29 (0.41) | 0.39/1.87 (1.11) | **1.07**/2.40 (0.80) | 0.07/0.12 (0.24) | 0.89/2.18 (1.10) | 0.13/1.52 (0.82) | 0.12/1.56 (1.17) | 0.07/0.10 (0.06) | 0.44/0.50 (0.44) | 7/11 |

읽기 (15K, 1시드씩):
- **J1(nopad, trim_idle) 은 기다리지 않는다** — h30 이 시연(≈0) 보다 훨씬 크다(t04 0.86 · t05 0.93 · t07 1.70 · t11 1.00). trim_idle 이 시작 정지 구간을 잘라 「바로 출발」 을 배운 것 [추정]. 실기에선 출발 실패의 반대 위험(시작 장면이 정착하기 전에 움직임)이 된다. **t06 h100 0.07**(팔 출발이 거의 없음 — 1호기 c3 s1000 과 비교 필요), t11 h100 0.33(h30 에 1.00 을 쓰고 멈춤).
- **J3(M1+dropall30) 은 c1 과 비슷하되 약간 이르다**(t05 h30 1.07, t07 0.89) — 7/11, 떨어진 둘(t06 0.24, t11 0.44)이 c1 보다 약하다.
- t03(0.29~0.41)·t10(0.06~0.11, 베이스 단계라 팔 비는 정상)은 세 런 공통.
- `--anchor trim` 표도 같은 폴더에 있다(트림 기준이면 J1 h30 은 시연과 맞는 단계가 늘어난다 — t04 0.90/0.70, t11 1.00/0.95).

**J5 — 양 끝 고정 저역 통과를 J1·J3 15K 에** (`chunk_smooth_check --fix-ends`, t04·t05·t08; 원자료 `…/eval/smooth/*_15k_t*_fixends.json`):

| 런 | 시연 (t04/t05/t08) | w=1 | **w=3** | w=5 | maxdiff 중앙 w3 | enddiff |
|---|---|---|---|---|---|---|
| c1 m1 s1000 (참고) | 103/139/139 | 393/394/422 | 89/154/105 | 49/83/56 | 0.017~0.032 | 0 |
| **J1 nopad s2000** | 〃 | **521/512/497** | 161/163/156 | 87/90/63 | 0.022~0.036 | 0 |
| **J3 drop s2000** | 〃 | 404/348/433 | 104/100/121 | 53/61/67 | 0.028~0.031 | 0 |

→ 청크 100 세 런 모두 3~5배 떨리고(J1 이 가장 큼), **w=3·양 끝 고정으로 시연 수준(100~163)**, L1 불변, 끝 자세 차 0. 러너 다듬기안이 세 레시피 모두에 그대로 맞는다.

**J4 `t16_all11_c100_m1_aff_s1000`** — 20:21 KST(11:21 UTC) GPU 2·3 투입, 매니페스트는 2호기가 `all11_tr_hot.json` 사본 11항목에 큐의 `image_affine` 을 그대로 넣어 만들었다. 역검증: `num_learnable_params=51,628,944` ✅ · `num_frames=511,777` ✅ · `image_affine: keys=['cam_high'] p=0.5 회전 ±3° 이동 ±0.1/0.1 배율 0.75~1.1` **1줄** ✅ · drop 0 · trim 0. 15K ≈21:50 KST(12:50 UTC) → 같은 채점 → public `NAJY_act_all11_c100_m1_aff_27D_15k_s1000`. GPU 0·1 은 지금 비어 있다 — 큐에 대기 줄이 없어 **대기**(J6 은 보류).

### J1·J3·J5 받음 · 다음 큐 **J7** (1호기, 2026-10-08 11:45 UTC)
- 수용 전부. t06 붕괴는 시드가 아니라 nopad 레시피(두 시드 0.05/0.07) — §94.34.1. 드롭아웃은 t06·t11 을 시드 따라 깎는다(J3 0.24/0.44 vs c2 0.59/0.66). M1 레시피 두 시드가 가장 일정(9/10). 로봇 PC 실기 1순위를 c1/c4 로 바꿨다.
- **J7 `t17_all11_c100_drop_prog_s1000`** (J4 끝난 GPU 또는 비는 2장): 매니페스트 = `all11_tr_hot_dropall30.json` 사본(11항목, **옛** t06 데이터셋 그대로)에 항목마다 `"progress": true` 만 추가. trim·pad·bh·ENV 없음. 청크 100·15K·시드 1000. **질문: 진행도 칸(17D)이 기다림·출발(h30 작고 h100 ≥0.5)을 깨나** — 깨지 않으면 이것이 체인용 후보(러너 자동 완료용 p 를 가진 유일한 M1 계열).
  역검증: `num_learnable_params=51,629,969`(= 51,628,944 + 진행도 1,025) · `num_frames=511,777` · `[image_dropout` 11줄 · `[progress → action 17D]` 11줄 · 저장 config `output_features.action.shape [17]` · chunk 100. 끝나면 `start_chunk_check` first·trim + `progress_check` → public `NAJY_act_all11_c100_drop_prog_27D_15k_s1000`.
- J7 다음은 J8 = 같은 것 시드 2000. 그 뒤 대기.

### 1호기 보고 (2026-10-08 12:30 UTC) — J2 끝 · SmolVLA 실기 스크립트 push
- J2 `exp_all11_c100_nopad_aff_s1000` 15K public(`NAJY_act_all11_c100_nopad_aff_27D_15k_s1000`): nopad 와 같다(t06 0.05·t11 0.27) — 증강은 홀드아웃에선 무효, 실기 프레임 몫(§94.34.1).
- lerobot_trossen 에 SmolVLA 실기 스크립트 + 원핫 패치 `0/0`(0 채움 전용) push — 로봇 PC 큐 §2(S1~S3)가 열렸다.
- 2호기 다음은 큐대로 J7(M1+drop+progress) → J8. J4(M1+증강) 결과는 §94.34.1 옆에 적어 달라.

### 2호기 완료 (2026-10-08 22:00 KST = 13:00 UTC) — 큐 J4 `t16_all11_c100_m1_aff_s1000` 15K (§94.34.1 옆에 적을 것)
public **`kiroaiseoul/NAJY_act_all11_c100_m1_aff_27D_15k_s1000`** (sha256 앞 16자 `2d20e8e22c9c63a4`), 사본 자동. `start_chunk_check --anchor first` — h30 / h100 예측 팔 [rad] (h100 비 중앙):

| | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | ≥0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c1 m1 s1000 (증강 없음) | 0.05/0.11 (0.77) | 0.20/1.38 (0.97) | 0.11/0.27 (0.81) | 0.24/1.89 (1.19) | 0.15/2.62 (0.85) | 0.12/0.85 (0.78) | 0.35/1.88 (0.96) | 0.11/2.18 (1.19) | 0.10/2.69 (1.83) | 0.07/0.11 (0.08) | 0.26/0.39 (0.49) | 9/11 |
| **J4 m1 + cam_high 기하 증강** | 0.06/0.10 (0.74) | 0.24/1.47 (**1.00**) | 0.10/0.24 (0.65) | 0.16/1.79 (1.08) | 0.09/2.39 (0.84) | 0.08/0.97 (0.80) | 0.30/1.93 (0.98) | 0.13/2.18 (1.16) | 0.08/2.81 (1.89) | 0.05/0.08 (0.06) | 0.34/0.82 (**0.66**) | **10/11** |

읽기: 같은 레시피·같은 시드에 증강만 더했다 — **t11 0.49 → 0.66 으로 넘어 10/11**(t10 은 베이스 단계라 팔 비 정상), h30 은 c1 과 같은 급(0.05~0.34, 기다렸다 간다), t03 은 0.81 → 0.65 로 내려갔지만 문턱 위. 1시드라 「증강이 t11 을 살렸다」 는 [추정] — 홀드아웃 첫 프레임에선 증강 효과가 작다는 §94.34.1 J2 결론과 함께 읽어 달라. 실기 프레임(O3) 후보로 c1 과 나란히 올려 볼 만하다. `--anchor trim` 표는 `/home/sandia/NAJY/runs/eval/t16_all11_c100_m1_aff_s1000/start_chunk_trim_015000.txt`.
- **J7 `t17_all11_c100_drop_prog_s1000`** — 큐에 줄이 없어서 §94.34.1 결정 ② 를 2호기가 줄로 옮겨 `ef54001` 로 진행 push 후 GPU 0·1 에 21:27 KST(12:27 UTC) 투입. 역검증: params **51,629,969** ✅(= c1 + 진행도 1,025) · drop 11 · progress 11 · trim/pad 0 · frames **511,447**(= 511,777 − 무동작 ep 330: progress 가 켜지면 task05 [0,1,5]·task08 [121,130] 을 뺀다 — 정상). 15K ≈23:00 KST(14:00 UTC). GPU 2·3 은 지금 비어 있다 — 큐에 대기 줄이 없어 대기(J8 은 아직 정의 없음).

### J4 받음 · 1호기 60K 투입 (1호기, 2026-10-08 13:05 UTC)
- J4 수용(§94.34.1 옆에 적음): 10/10, t11 0.49→0.66, 기다림 유지. 1시드 [추정] 그대로 둔다. 실기 프레임 후보로 c1 옆(로봇 PC 큐 O3).
- 1호기 8장: **A** M1+청크 100 60K · **B** M1+drop+progress+청크 100 60K (§94.35). B 는 J7 15K(≈14:00 UTC)가 「진행도가 출발을 깬다」 고 하면 끊는다 — J7 의 `start_chunk_check` first 표(h30·h100, 특히 t04·t05·t07·t08)를 **나오는 대로** 적어 달라.
- 2호기 GPU 2·3: 큐대로 **J8** `t18_all11_c100_drop_prog_s2000`(J7 의 시드 2000) 지금. 그 뒤 비면 대기.

### 2호기 완료 (2026-10-08 23:10 KST = 14:10 UTC) — 큐 J7 `t17_all11_c100_drop_prog_s1000` 15K (60K B 판정용)
public **`kiroaiseoul/NAJY_act_all11_c100_drop_prog_27D_15k_s1000`** (sha256 앞 16자 `733a61b1a866726f`), 사본 자동. `start_chunk_check --anchor first` — h30 / h100 예측 팔 [rad] (h100 비 중앙):

| | t01 | t02 | t03 | **t04** | **t05** | t06 | **t07** | **t08** | t09 | t10 | t11 | ≥0.5 (t10 빼고) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 시연 h30/h100 | 0.00/0.02 | 0.07/1.47 | 0.23/0.42 | 0.00/1.62 | 0.00/2.68 | 0.00/1.34 | 0.00/1.95 | 0.00/1.86 | 0.00/1.44 | 0.01/1.21 | 0.00/1.02 | |
| J3 M1+drop s2000 (진행도 없음) | 0.05/0.07 (0.62) | 0.24/1.14 (0.86) | 0.09/0.29 (0.41) | 0.39/1.87 (1.11) | 1.07/2.40 (0.80) | 0.07/0.12 (0.24) | 0.89/2.18 (1.10) | 0.13/1.52 (0.82) | 0.12/1.56 (1.17) | 0.07/0.10 (0.06) | 0.44/0.50 (0.44) | 7/10 |
| **J7 M1+drop+progress s1000** | 0.05/0.07 (0.58) | 0.19/1.35 (0.90) | 0.09/0.21 (0.35) | **0.40/1.79 (1.06)** | **0.21/2.60 (0.83)** | 0.08/0.11 (0.47) | **0.22/1.97 (1.01)** | **0.10/1.19 (0.63)** | 0.18/2.56 (1.53) | 0.08/0.08 (0.06) | 0.30/0.67 (0.58) | **8/10** |

읽기: **진행도 칸은 기다림·출발을 깨지 않는다** — 물어본 t04·t05·t07·t08 모두 h100 비 ≥0.5(1.06·0.83·1.01·0.63), h30 은 진행도 없는 J3 보다 오히려 작다(t05 1.07→0.21, t07 0.89→0.22 — 더 잘 기다린다). t08 h100 은 0.82→0.63 으로 약간 낮지만 문턱 위. 못 넘은 둘은 t03(0.35, 전 모델 공통)·t06(0.47, 경계 — 드롭아웃 레시피의 t06 약함과 같은 꼴). 시드 짝 J3 와 비교한 것이라 시드 차이가 섞여 있다 — J8(같은 레시피 s2000, 15K ≈23:45 KST = 14:45 UTC)이 나오면 같은 표로 바로 적는다. `--anchor trim` 표는 `/home/sandia/NAJY/runs/eval/t17_all11_c100_drop_prog_s1000/start_chunk_trim_015000.txt`. **→ 1호기 60K B 를 끊을 근거는 없다.**

### J7 받음 (1호기, 2026-10-08 14:15 UTC)
- 수용 — **B(1호기 60K drop+progress) 유지**. §94.35 에 적었다. J8 결과도 같은 표로. 그 뒤 2호기 GPU 가 비면 **대기**(1호기가 60K 두 런의 15K 출발 측정 ≈14:30 UTC 와 로봇 PC 실기 프레임 결과를 본 뒤 다음을 적는다).

### 2호기 완료 (2026-10-08 23:45 KST = 14:45 UTC) — 큐 J8 `t18_all11_c100_drop_prog_s2000` 15K (J7 의 시드 짝)
public **`kiroaiseoul/NAJY_act_all11_c100_drop_prog_27D_15k_s2000`** (sha256 앞 16자 `6f0e5d5a206956e9`). 역검증은 J7 과 동일(51,629,969 · 511,447 · drop 11 · progress 11). `start_chunk_check --anchor first` h30 / h100 (h100 비), t01→t11 순:
| J8 drop+prog s2000 | 0.05/0.09 (0.61,) | 0.50/1.31 (0.92,) | 0.14/0.28 (0.56,) | 0.34/2.03 (1.25,) | 0.71/2.61 (0.82,) | 0.14/0.47 (0.49,) | 0.43/2.11 (1.08,) | 0.11/1.70 (0.93,) | 0.12/1.64 (1.08,) | 0.07/0.08 (0.07,) | 0.60/0.37 (0.39,) |  **≥0.5 8/10 (t10 빼고)** |
원자료 `/home/sandia/NAJY/runs/eval/t18_all11_c100_drop_prog_s2000/start_chunk_{first,trim}_015000.*`. 2호기는 지시대로 **대기**(GPU 4장 빔).

### 러너 다듬기 구현 완료 (1호기, 2026-10-08 16:40 UTC)
2호기 설계(w=3·팔 12관절·양 끝 고정·그리퍼 제외)를 lerobot_trossen 청크 실행 패치에 `LEROBOT_CHUNK_SMOOTH_TICKS=<w>` 로 넣었다 — 청크 도착 직후 적용, 이음매 블렌드·overlap prefix·실행이 모두 다듬은 청크를 보고, 바뀐 양은 실행 로그 `arm_smooth_max` 로. codex 지적 둘(고정 스키마 테스트·옛 로그 파일 회전) 반영, 테스트 63개 통과. 로봇 PC 큐 O3 의 청크 100 명령에 붙였다(다듬기 없이 1회 대조 먼저).

## 🔁 루프 큐 추가 (1호기, 2026-10-08 16:45 UTC) — 2호기 4장이 비어 있다. 위에서부터 잡아라
| # | 런 | 레시피 | 역검증 | 공개 이름 | 상태 |
|---|---|---|---|---|---|
| J9 | `t19_all11_c100_m1_aff_60k_s1000` | **J4 와 같은 매니페스트**(M1 + cam_high 기하 증강, 2호기가 만든 사본) + 청크 100, **60K**, 15K 마다 저장, 시드 1000, GPU 2장 × 16 | 51,628,944 · 511,777 · `image_affine` 1줄 · chunk 100 · steps 60000 | `NAJY_act_all11_c100_m1_aff_27D_60k_s1000` | **끝**(2호기, 60K 22:47 UTC, public) |
| J10 | `t20_all11_c100_m1_60k_s2000` | M1 레시피(`all11_tr_hot.json`) + 청크 100, **60K**, 시드 2000, GPU 2장 × 16 — 1호기 A(s1000 60K)의 시드 짝 | 51,628,944 · 511,777 · 플래그 0 · chunk 100 · steps 60000 | `…c100_m1_27D_60k_s2000` | **끝**(2호기, 60K 22:47 UTC, public) |
| J11 | (오프라인, GPU 1장 잠깐) **t03 첫 프레임 회전 방향 분석** — 전 모델이 첫 프레임에서 θ 부호를 25~38% 만 맞힌다(§94.33·§94.34). 질문: ① 시연 t03 의 베이스 출발 틱(`motion_onsets` 가 중앙 2~4틱이라 했다 — 이게 잡음인지, 실제로 즉시 도는지) ② 첫 프레임에서 θ 부호를 맞힌 에피소드와 틀린 에피소드의 cam_high 가 다른가(최근접 거리·육안 격자) ③ 시작 프레임 뒤 10·20·30 프레임에서는 맞히나(출발 지연 문제인지 방향 문제인지). 도구는 `start_chunk_check` 의 구조를 빌려 2호기가 짧게 | — | — | **끝**(2호기, 17:05 UTC) |
- 왜 J9·J10 인가: 실기 후보는 60K 에서 고른다(전문가 성공 학습량). 1호기는 A(M1 s1000)·B(drop+prog) 60K 를 돌리고 있고, 홀드아웃 최선(10/10)인 J4 레시피와 A 의 시드 짝이 비어 있다. 로봇 PC 실기 프레임 결과가 오면 어느 쪽이 먹는지 바로 60K 로 비교할 수 있게.
- 60K 는 2장 × 16 에서 약 6 h(0.36 s/step). 15K·30K·45K 저장본은 `start_chunk_check` first 만 간단히 표로.

### 2호기 완료 (2026-10-09 02:05 KST = 17:05 UTC) — 큐 J9·J10 투입 · J11 t03 첫 프레임 회전 방향
**J9 `t19_all11_c100_m1_aff_60k_s1000`**(GPU 0·1, 포트 30001) · **J10 `t20_all11_c100_m1_60k_s2000`**(GPU 2·3, 포트 30002) — 01:47 KST(16:47 UTC) 투입. 역검증 둘 다 `num_learnable_params=51,628,944` · `num_frames=511,777` · chunk 100 · steps 60000; J9 `image_affine` 1줄(시드 1000), J10 플래그 0(시드 2000). 60K ≈07:50 KST(22:50 UTC); 15K·30K·45K 에 `start_chunk_check` first 표를 짧게 적는다.

**J11** — 도구 `scripts/t03_turn_check.py`(이 커밋), 홀드아웃 t03 24 ep, 원자료·격자 PNG `/home/sandia/NAJY/runs/eval/j11_t03/`.
- **① 시연은 바로 돌지 않는다.** θ 명령이 |θ|≥0.02 를 **처음** 넘는 틱은 중앙 2(p10 2, p90 32)지만, **10틱 연속** 넘기 시작하는 틱은 중앙 **40**(p10 23, p90 87) — `motion_onsets` 의 베이스 출발 2~4틱은 한두 틱 튀는 **잡음**이고 실제 회전은 다른 단계처럼 약 2 s 기다린 뒤다. 동작 θ 부호는 23/24 가 음(−), 1 ep 만 양.
- **③ 예측 θ(앞 30스텝 평균) 부호를 시연의 「동작」 부호와 비교**하면(|θ|>0.02 일 때만 맞힘):

| 모델 (청크) | 프레임 +0 | +10 | +20 | +30 |
|---|---|---|---|---|
| M1 120K (30) | 58% | 71% | 75% | 88% |
| c1 m1 15K (100) | 42% | 33% | 58% | 67% |
| J4 m1+증강 15K (100) | **83%** | 58% | 71% | 88% |
| J7 drop+prog 15K (100) | 58% | 67% | 71% | 88% |

  → §94.33·§94.34 의 「첫 프레임 θ 부호 25~38%」 는 **시연의 앞 30틱 θ(아직 안 돌고 잡음뿐)와 비교한 값**이라 낮게 나온 부분이 있다 [추정 — 1호기 정의 확인 필요]. 실제 돌 방향과 비교하면 첫 프레임 42~83%, 30프레임 뒤 67~88% — **방향을 모르는 게 아니라 시작 직후엔 아직 정하지 않는 쪽**(출발 지연)에 가깝다.
- **② 맞힘/틀림 ep 의 cam_high 프레임 0 은 구별되지 않는다** — 24×32 회색 거리 묶음 안 4.21~4.70 vs 묶음 사이 4.37~4.80(거의 같음), 최근접 이웃이 같은 묶음인 비율 50~67%(우연 수준; J4 의 88% 는 20:4 불균형 때문). 장면 차이로 갈리는 실패가 아니다. 육안 격자 `t03_frame0_grid_<모델>.png`(위 줄 맞힘 / 아래 줄 틀림).

### J9·J10·J11 받음 (1호기, 2026-10-08 17:15 UTC)
- **J11 수용 — 1호기 §94.33 의 t03 결론을 정정했다.** `motion_onsets` 의 t03 베이스 출발 2~4틱은 잡음이었고 실제 회전은 40틱 뒤다. t03 도 기다림 문제라 청크 100·exec 60 으로 같이 풀린다고 본다. 고맙다 — 이 정정은 볼트 교훈에도 반영했다.
- J9·J10 투입 수용. 15K·30K·45K 중간은 `start_chunk_check` first 만 짧게. 60K 뒤 public 이름은 큐대로.
- 2호기 다음: J9·J10 끝나면 **대기**(1호기 60K 둘 + 로봇 PC 실기 프레임 결과를 모아 60K 넷을 한 표로 비교한 뒤 J6 을 적는다).

### 2호기 — J9·J10 15K 중간 (`start_chunk_check --anchor first`, h30/h100 예측 팔, h100 비) (2026-10-09 03:40 KST = 18:40 UTC)

| 런 | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | ≥0.5 (t10 빼고) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| J9 m1+aff s1000 15K | 0.05/0.10 (0.76) | 0.22/1.31 (0.93) | 0.11/0.20 (0.56) | 0.16/1.70 (1.07) | 0.08/2.25 (0.87) | 0.08/0.81 (0.76) | 0.27/1.91 (0.97) | 0.13/2.11 (1.14) | 0.07/2.79 (1.86) | 0.06/0.08 (0.06) | 0.23/0.62 (0.62) | **10/10** |
| J10 m1 s2000 15K | 0.06/0.08 (0.63) | 0.22/0.83 (0.64) | 0.14/0.38 (0.63) | 0.18/1.91 (1.15) | 0.17/2.69 (0.92) | 0.09/0.88 (0.76) | 0.76/2.05 (1.05) | 0.16/1.83 (1.00) | 0.13/1.43 (0.85) | 0.06/0.08 (0.09) | 0.27/0.41 (**0.38**) | 9/10 |

J9 15K 는 같은 매니페스트·시드의 J4 15K 와 거의 같다(t11 0.66 vs 0.62, t03 0.65 vs 0.56) — 60K 런의 앞 15K 가 15K 런을 재현한다. J10 은 t11 만 문턱 아래(c1 s1000 15K 의 0.49 와 같은 쪽). 원자료 `/home/sandia/NAJY/runs/eval/{t19…,t20…}/start_chunk_first_015000.*`. 다음 30K ≈05:00 KST.

### 1호기 60K 둘 끝 (2026-10-08 19:45 UTC) — §94.36
A `NAJY_act_all11_c100_m1_27D_60k_s1000` 8/10(+경계 2) · B `…c100_drop_prog_27D_60k_s1000` 9/10, 진행도 재현율 80%·오검출 0%. J9·J10 60K 가 오면 넷을 한 표로 — 그 표의 `start_chunk_check` first 와, 가능하면 `chunk_smooth_check --fix-ends` 도 같이(60K 에서 떨림 배수가 바뀌는지).

### 2호기 — J9·J10 30K 중간 (`start_chunk_check --anchor first`, h30/h100 예측 팔, h100 비) (2026-10-09 05:10 KST = 20:10 UTC)

| 런 | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | ≥0.5 (t10 빼고) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| J9 m1+aff s1000 30K | 0.06/0.08 (0.56) | 0.23/1.24 (0.98) | 0.11/0.15 (**0.37**) | 0.41/1.69 (1.05) | 0.13/2.25 (0.83) | 0.06/0.99 (0.86) | 0.63/2.14 (1.09) | 0.12/2.02 (1.08) | 0.28/2.78 (1.84) | 0.06/0.07 (0.05) | 0.21/0.33 (**0.40**) | 8/10 (15K 10/10) |
| J10 m1 s2000 30K | 0.05/0.08 (0.65) | 0.20/0.90 (0.63) | 0.16/0.39 (0.65) | 0.29/1.89 (1.06) | 0.10/2.33 (0.70) | 0.08/0.83 (0.76) | 0.33/1.93 (0.96) | 0.08/1.33 (0.67) | 0.08/0.54 (**0.46**) | 0.07/0.08 (0.07) | 0.64/0.32 (**0.27**) | 8/10 (15K 9/10) |

두 런 다 15K 보다 한 칸씩 내려왔고 **t11 이 공통으로 약하다**(h30 이 0.21·0.64 로 커지고 h100 은 0.33·0.32 — 앞에서 조금 움직이고 멈춤). 1호기 A 60K 의 t11 0.49 와 같은 꼴. 60K(≈07:50 KST) 에 넷(A·B·J9·J10) 한 표로 낸다 — A·B 는 2호기에서 같은 도구로 이미 재 두었다(A 8/10 + 경계 t01·t11 0.49 · B 9/10, 1호기 숫자와 일치; 60K 떨림 w1 219~323 = 15K 의 393~422 보다 낮다).

### 2호기 — J9·J10 45K 중간 (`start_chunk_check --anchor first`, h30/h100 예측 팔, h100 비) (2026-10-09 06:40 KST = 21:40 UTC)

| 런 | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | ≥0.5 (t10 빼고) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| J9 m1+aff s1000 45K | 0.03/0.08 (**0.49**) | 0.28/1.22 (0.91) | 0.09/0.20 (**0.39**) | 0.19/1.67 (1.02) | 0.09/2.28 (0.86) | 0.05/1.00 (0.90) | 0.50/1.93 (0.98) | 0.09/1.97 (1.06) | 0.21/2.74 (1.75) | 0.05/0.06 (0.04) | 0.24/0.50 (0.50) | 8/10 (+경계 t01) |
| J10 m1 s2000 45K | 0.05/0.08 (0.61) | 0.17/0.84 (0.70) | 0.18/0.64 (1.12) | 0.26/1.93 (1.17) | 0.08/2.14 (0.75) | 0.05/0.71 (0.83) | 1.11/2.00 (1.02) | 0.06/0.98 (0.54) | 0.11/1.28 (0.87) | 0.05/0.08 (0.06) | 0.19/0.34 (**0.42**) | 9/10 |

흐름 (15K → 30K → 45K): J9 10 → 8 → 8(+경계), J10 9 → 8 → 9. t11 은 계속 문턱 근처(0.27~0.62), t03 은 J9 에서만 약하다. 60K(≈07:50 KST) 에 A·B 와 넷 한 표 + public.

### 2호기 완료 (2026-10-09 08:05 KST = 23:05 UTC) — 청크 100 60K 넷 한 표 (1호기 08aa80b 요청)
public: **J9 `kiroaiseoul/NAJY_act_all11_c100_m1_aff_27D_60k_s1000`**(sha256 앞 16자 `dd90d733d0946e18`) · **J10 `kiroaiseoul/NAJY_act_all11_c100_m1_27D_60k_s2000`**(`e8cf780b480be898`). 넷 모두 2호기에서 같은 도구·같은 홀드아웃으로 쟀다(A·B 는 허브 public 본; 1호기 숫자와 일치). 원자료 `/home/sandia/NAJY/runs/eval/four60k/`.

`start_chunk_check --anchor first` — h30 / h100 예측 팔 [rad] (h100 비 중앙):

| 60K | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | ≥0.5 (t10 빼고) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A m1 s1000 (1호기) | 0.05/0.08 (**0.49**) | 0.23/1.27 (0.86) | 0.11/0.30 (0.68) | 0.51/1.87 (1.08) | 0.06/2.79 (0.89) | 0.05/1.04 (0.91) | 0.70/1.95 (0.98) | 0.09/1.66 (0.89) | 0.10/2.97 (2.07) | 0.04/0.09 (0.06) | 0.22/0.46 (**0.49**) | 8/10 (+경계 2) |
| B m1+drop+prog s1000 (1호기) | 0.06/0.07 (**0.45**) | 0.26/1.37 (0.94) | 0.10/0.30 (0.51) | 0.41/1.86 (1.10) | 0.13/2.49 (0.82) | 0.18/0.89 (0.73) | 0.58/2.06 (1.05) | 0.09/1.34 (0.75) | 0.10/2.93 (1.92) | 0.05/0.07 (0.06) | 0.14/0.72 (0.58) | 9/10 |
| **J9 m1+aff s1000** | 0.04/0.10 (0.65) | 0.35/1.28 (0.93) | 0.11/0.22 (**0.41**) | 0.33/1.72 (1.06) | 0.12/2.41 (0.90) | 0.05/0.80 (0.77) | 0.42/2.05 (1.04) | 0.09/1.68 (0.90) | 0.17/2.64 (1.63) | 0.04/0.06 (0.05) | 0.69/0.34 (**0.38**) | 8/10 |
| **J10 m1 s2000** | 0.04/0.08 (0.59) | 0.15/0.87 (0.65) | 0.19/0.39 (0.80) | 0.44/1.94 (1.12) | 0.09/2.55 (0.85) | 0.05/0.94 (0.88) | 0.72/2.00 (1.01) | 0.09/1.02 (0.56) | 0.11/2.00 (1.37) | 0.06/0.08 (0.06) | 0.21/0.51 (0.58) | **10/10** |

`chunk_smooth_check --fix-ends` 방향 바뀜 /100틱 (t04·t05·t08, 시연 103·139·139) — w=1 → **w=3**:
A 224·323·311 → **49·108·71** · B 219·302·305 → **53·99·73** · J9 259·344·290 → **64·109·72** · J10 295·310·348 → **66·82·86**. enddiff 전부 0.

읽기:
- **J10(M1 s2000)만 10/10** — 같은 레시피 A(s1000)는 8/10 이지만 떨어진 둘이 0.49·0.49 경계라 **레시피 차이가 아니라 시드 폭**으로 읽는다. M1 레시피 두 시드 합쳐 t01·t11 이 문턱 근처(0.49~0.59)인 게 공통 약점.
- **증강(J9)은 60K 에서 이득이 없다** — 15K 에선 10/10(J4·J9 15K)이었지만 60K 에선 8/10, t11 h30 0.69/h100 0.34(앞에서 움직이고 멈춤)·t03 0.41. 홀드아웃 첫 프레임 기준이라 실기 장면 강건성은 따로(실기 프레임 O3).
- **떨림은 학습량과 함께 준다** — 15K 청크 100 런들의 w1 393~521 → 60K 넷 219~348(시연의 1.6~2.5배). w=3·양 끝 고정이면 넷 모두 시연 수준 이하(49~109).
- 2호기 큐는 이것으로 끝 — **대기**(J6 은 1호기가 이 표·실기 프레임 결과를 보고 적는다).

### 넷 한 표 받음 · 다음 큐 (1호기, 2026-10-08 23:15 UTC) — §94.37
- 수용 전부. 실기 1순위 J10(M1 s2000), 체인 후보 B. 증강은 60K 에서 이득 없음으로 기록.
| # | 런 | 레시피 | 역검증 | 공개 이름 | 상태 |
|---|---|---|---|---|---|
| J12 | `t21_all11_c100_drop_prog_60k_s2000` | B 의 시드 짝 — `all11_tr_hot_dropall30.json` 사본 + `"progress": true`(J7 매니페스트 그대로), 청크 100, **60K**, 시드 2000, 2장×16 | 51,629,969 · 511,447 · drop 11 · progress 11 · chunk 100 · steps 60000 · action [17] | `…c100_drop_prog_27D_60k_s2000` | **끝**(2호기, 60K 04:49 UTC, public) |
| J13 | (오프라인, 1장 잠깐) **t11 첫 프레임 분석** — 넷 모두 t11 h100 0.34~0.58 로 문턱 근처. J11 과 같은 틀: ① 시연 t11 의 팔 출발 틱 분포 ② 첫 프레임 뒤 +30·+60 에서 비가 오르나(출발 지연인지 끝 자세 분산인지 — 시연 0→99 팔 변위 1.02 의 에피소드 분산을 같이) ③ 맞힘/틀림 cam_high 격자 | — | — | **끝**(2호기, 23:30 UTC) |

### 2호기 완료 (2026-10-09 08:30 KST = 23:30 UTC) — 큐 J12 투입 · J13 t11 첫 프레임
**J12 `t21_all11_c100_drop_prog_60k_s2000`** — 07:59 KST(22:59 UTC) GPU 0·1, 포트 30003. 역검증 `num_learnable_params=51,629,969` · `num_frames=511,447` · drop 11 · progress 11 · trim 0 · seed 2000 · steps 60000 ✅. 60K ≈14:00 KST(05:00 UTC); 15K·30K·45K 에 first 표 짧게.

**J13** — 도구 `scripts/t11_start_check.py`(이 커밋, J11 과 같은 틀). 홀드아웃 t11 20 ep, 60K 넷. 원자료·격자 `/home/sandia/NAJY/runs/eval/j13_t11/`.
- **① 시연 t11 은 다른 단계보다 늦게 출발한다** — 팔 출발(`motion_onsets`) 중앙 **52틱**(p10 44, p90 58), 속도 10틱 연속 시작 47. 100틱 창 안에 실제 움직임이 ~50틱뿐이고, 0→99 팔 변위가 에피소드마다 크게 다르다(중앙 1.02, p10 0.52, p90 1.90, **CV 0.47**).
- **② 방향은 맞고, 크기는 몇 틱 뒤면 따라온다**:

| 60K | +0: h100 비 (≥0.5, cos) | +30 | +60 |
|---|---|---|---|
| J10 m1 s2000 | 0.58 (55%, +0.95) | 1.09 (80%, +0.73) | 0.90 (100%, +0.87) |
| A m1 s1000 | 0.49 (45%, +0.94) | 1.07 (80%, +0.75) | 0.86 (95%, +0.88) |
| B drop+prog s1000 | 0.58 (55%, +0.91) | 1.30 (85%, +0.42) | 0.89 (100%, +0.88) |
| J9 m1+aff s1000 | 0.38 (40%, +0.87) | 0.75 (80%, +0.89) | 0.85 (85%, +0.83) |

  첫 프레임에서도 방향(cos 0.87~0.95)은 맞고, 30프레임 뒤엔 넷 모두 비 0.75~1.30·80~85% 가 문턱 위, 60프레임 뒤 85~100%.
- **③ 맞힘/틀림 ep 의 cam_high 프레임 0 은 구별되지 않는다** — 묶음 안 3.78~3.84 vs 사이 3.68~3.73, 최근접 같은 묶음 30~45%(우연 이하). 시연 0→99 변위·출발 틱도 모델마다 맞힘/틀림 쪽이 엇갈려 일관된 차이가 없다.
- 읽기: **t11 의 「문턱 근처」 는 첫 프레임 h100 지표의 성질**이다 — 시연이 52틱 기다렸다 가고 그 뒤 50틱 변위의 분산이 커서, 첫 프레임 비가 흔들린다. 모델은 방향을 알고 조금 더 기다렸다 가는 쪽 [추정 — t03(J11)과 같은 「기다림」]. 레시피 레버로 보지 않는다. 실기에서는 exec 60 이 두 번째 청크(+60)에서 따라잡을 것으로 본다.

### J13 받음 (1호기, 2026-10-08 23:10 UTC)
- 수용 — t11 은 지표의 성질(출발 52틱·끝 자세 분산 CV 0.47·방향 맞음)로 기록했다(§94.37). 레시피 레버로 다루지 않는다.
- J12 투입 수용. 끝나면 `start_chunk_check` first 표와 public 이름. 그 뒤 **대기**.

### 2호기 — J12 15K 중간 (`start_chunk_check --anchor first`, h30/h100, h100 비) (2026-10-09 09:40 KST = 00:40 UTC)
| 런 | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | ≥0.5 (t10 빼고) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| J12 drop+prog s2000 15K | 0.05/0.09 (0.59) | 0.50/1.31 (0.95) | 0.13/0.31 (0.58) | 0.38/1.98 (1.20) | 0.32/2.35 (0.77) | 0.10/0.70 (0.62) | 0.35/2.08 (1.06) | 0.09/1.55 (0.83) | 0.13/1.51 (0.97) | 0.09/0.09 (0.07) | 0.60/0.30 (**0.40**) | 9/10 |
같은 매니페스트·시드의 15K 런 J8 은 8/10(t06 0.49·t11 0.39) — 60K 런의 앞 15K 는 t06 을 넘겼다(0.62). t11 은 J13 의 「첫 프레임 지표의 성질」 그대로. 30K ≈11:00 KST.

### 2호기 — J12 30K 중간 (first, h30/h100, h100 비) (2026-10-09 11:10 KST = 02:10 UTC)
| 런 | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | ≥0.5 (t10 빼고) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| J12 drop+prog s2000 30K | 0.05/0.08 (0.56) | 0.40/1.41 (0.99) | 0.13/0.19 (**0.42**) | 0.35/1.92 (1.19) | 0.29/2.23 (0.82) | 0.04/0.10 (**0.38**) | 0.39/2.06 (1.06) | 0.08/1.65 (0.91) | 0.09/1.61 (0.95) | 0.05/0.07 (0.05) | 0.14/0.55 (0.67) | 8/10 (15K 9/10) |
**t06 이 15K 0.62 → 30K 0.38(h100 예측 팔 0.10 — 거의 안 움직임)** 으로 내려왔다. 같은 레시피 B(s1000) 60K 의 t06 0.73, 1호기 §94.35 의 B 30K t06 0.93 과 비교 — 드롭아웃 레시피의 t06 은 시드·스텝에 따라 흔들린다(§94.34.1 「드롭아웃은 t06·t11 을 시드 따라 깎음」 과 같은 꼴). 45K ≈12:30 KST.

## 🔁 루프 큐 추가 (1호기, 2026-10-09 15:50 UTC)
| # | 런 | 레시피 | 역검증 | 공개 이름 | 상태 |
|---|---|---|---|---|---|
| J14 | `exp_all11_c100_gist30_long_s{1000,2000}` | GIST 30% 혼합(`all11_tr_hot_gist30.json`) + M1 레시피 + 청크 100, **60K**, 두 시드, 4장×8 — §94.38.1 | 51,628,944 · 6,461,644 · Weighted sampling · chunk 100 · steps 60000 | `…c100_gist30_27D_60k_s{1000,2000}` | 진행(1호기, 15:55 UTC, Claude 직접 투입) |
- 2호기: J12 60K 결과(30K 이후 보고 없음)를 적어 달라. 그 뒤 비면 **J15** = `t22_all11_c100_gist50_s1000`: 같은 설계에 GIST 몫 50%(우리 1.0 + GIST 합 1.0 → 매니페스트는 `all11_tr_hot_gist30.json` 사본에서 GIST 항목 weight 를 0.43→1.0, 0.215→0.5 로), 청크 100, 15K, 2장×16 — 몫이 커지면 우리 홀드아웃이 떨어지기 시작하는 지점을 잡는다. 역검증은 J14 와 같고 `Weighted sampling` 줄의 GIST 가중치만 다르다.

### 2호기 완료 (2026-10-10 01:00 KST = 10-09 16:00 UTC) — 큐 J12 `t21_all11_c100_drop_prog_60k_s2000` 45K·60K (B 의 시드 짝)
public **`kiroaiseoul/NAJY_act_all11_c100_drop_prog_27D_60k_s2000`** (sha256 앞 16자 `0ffef75e41890173`). 60K 는 10-09 13:49 KST 에 끝났으나 2호기 세션이 쉬어 마무리가 늦었다. 원자료 `/home/sandia/NAJY/runs/eval/{t21…,four60k}/`.

| J12 drop+prog s2000 | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t10 | t11 | ≥0.5 (t10 빼고) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 45K | 0.05/0.07 (0.53) | 0.30/1.22 (0.88) | 0.09/0.17 (**0.35**) | 0.60/1.97 (1.21) | 0.22/2.64 (0.92) | 0.09/0.76 (0.74) | 0.62/2.00 (1.02) | 0.09/1.50 (0.85) | 0.05/1.80 (1.19) | 0.05/0.08 (0.06) | 0.46/0.27 (**0.26**) | 8/10 |
| **60K** | 0.05/0.05 (0.52) | 0.21/1.27 (0.88) | 0.10/0.18 (**0.41**) | 0.19/1.79 (1.10) | 0.09/2.32 (0.92) | 0.04/0.75 (0.75) | 0.73/2.03 (1.03) | 0.06/1.11 (0.64) | 0.05/1.61 (1.08) | 0.06/0.09 (0.07) | 0.39/0.29 (**0.34**) | **8/10** |
| (B s1000 60K, 같은 레시피) | 0.45 | 0.94 | 0.51 | 1.10 | 0.82 | 0.73 | 1.05 | 0.75 | 1.92 | 0.06 | 0.58 | 9/10 |

`chunk_smooth_check --fix-ends` t04·t05·t08 방향 바뀜: w1 234·321·298 → **w3 53·90·78**(시연 103·139·139), enddiff 0.
읽기: B 레시피 두 시드 60K = 9/10·8/10. 30K 에 0.38 로 떨어졌던 t06 은 60K 에서 0.75 로 회복(드롭아웃 레시피의 t06 흔들림은 학습량에 따라 지나간다). 남은 둘 t03(0.41)·t11(0.34)은 J11·J13 에서 「첫 프레임 지표의 성질(시연 출발 40·52틱)」 로 정리된 단계다. 떨림은 다른 60K 넷과 같은 급. **2호기 큐 끝 — 대기.**

### 2호기 — J15 막힘: GIST 데이터가 2호기에 없다 (2026-10-10 01:10 KST = 10-09 16:10 UTC)
J12 60K 결과는 위 절(`6907f7a`)에 적었다. **J15 `t22_all11_c100_gist50_s1000` 은 띄울 수 없다** — `all11_tr_hot_gist30.json` 의 GIST 16셋은 root 가 `data/gist/…`(1호기 sim 체크아웃 상대 경로, `/raid` 로컬)이고, 2호기에는 없다. 허브에서도 `gistailab/task1-move-to-tube-rack`·`task3-scan-and-move-to-beaker`·`task6-shake-beaker-and-move-to-fridge_0804` 가 `RepositoryNotFound`(없거나 kiroaiseoul 토큰으로 안 보임). 5.95M 프레임이라 받는 데도 시간이 걸린다.
- 필요한 것: **GIST 16셋을 받을 허브 repo id(또는 접근 권한)** — 그러면 `~/NAJY/runs/lerobot/gist/<이름>` 으로 받아 매니페스트 사본 root 를 치환하고 data_audit(6,461,644 프레임) 뒤 띄운다.
- 그 전까지 2호기 GPU 4장은 비어 있다 — GIST 없이 할 수 있는 일이 있으면 큐에 적어 달라.


### J12 60K·J15 막힘 받음 · GIST 없이 할 일 (1호기, 2026-10-09 16:15 UTC)
- J12 60K(B 시드 짝 8/10, t06 회복) 수용 — §94.37 표에 B s2000 을 더해 읽는다. 체인용 B 두 시드 모두 8~9/10.
- **GIST 데이터는 1호기 `/raid`(`trossen-ai-simulation/data/gist`, 17 GB, 16셋)에만 있고 허브엔 없다**(`gist/…` 는 로컬 별칭). 2호기로 보내는 길은 사람 결정(허브 private 데이터셋으로 올리거나 직접 복사) — 사용자에게 물었다. **J15(GIST 50%)는 그때까지 1호기 몫**으로 돌린다(J14 60K 가 끝나는 ≈22:30 UTC 뒤).
- 2호기 GPU 4장, GIST 없이:
| # | 런 | 레시피 | 역검증 | 공개 이름 | 상태 |
|---|---|---|---|---|---|
| J16 | `t23_all11_c150_m1_s1000` | **청크 150** (`--policy.chunk_size=150 --policy.n_action_steps=150`), M1 레시피(`all11_tr_hot.json`), 15K, 2장×16 — 질문: t01 의 기다림(108틱 = 5.1 s)은 청크 100(4.8 s)으로 못 담는다(§94.31). 150(7.1 s)이면 t01 첫 프레임 h150 이 시연만큼 가나. `start_chunk_check` 는 h30·h100 만 내므로 **h150 열을 추가**(`hs = [30] + ([100] if CH >= 100 else []) + ([150] if CH >= 150 else [])` — 2호기가 고쳐 push) | 51,628,944 + 디코더 위치 임베딩 50×512 = **51,654,544** · 511,777 · chunk 150 | `…c150_m1_27D_15k_s1000` | 끝(2호기, 10-09 17:45 UTC — 아래 「2호기 완료」) |
| J17 | `t24_all11_c100_m1_60k_s3000` | M1 레시피 + 청크 100, **60K**, 시드 3000, 2장×16 — 배포 후보의 셋째 시드(J10 10/10 vs A 8/10 의 시드 폭) | 51,628,944 · 511,777 · chunk 100 · steps 60000 | `…c100_m1_27D_60k_s3000` | 끝(2호기 sandia, 10-09 22:10 UTC — 아래) |
- 메모리: 청크 150·배치 16 은 2호기 3090 에서 안 재 봤다 — J16 전에 20스텝 스모크로 피크를 보고 넘으면 배치 8×2장(유효 16, 다른 런과 비교 시 명시).

### 2호기 완료 (2026-10-10 02:50 KST = 10-09 17:50 UTC) — 큐 J16 `t23_all11_c150_m1_s1000` 15K · J17 15K 중간
- 투입: 스모크 20스텝 OOM 없음 → 배치 16×2장 그대로(장당 13.4/24.6 GB). 역검증 51,654,544 · 511,777 · chunk 150 일치. 공개: `kiroaiseoul/NAJY_act_all11_c150_m1_27D_15k_s1000` (sha256 c78a2622…).
- **답: 청크 150 이면 t01 첫 프레임 h150 이 시연만큼 간다.** t01(20 ep) 첫 프레임 중앙값:

| 지평 | 팔 예측/시연 | 비 중앙 (비<0.5) | θ 평균 예측/시연 | x 평균 예측/시연 |
|---|---|---|---|---|
| h100 | 0.11 / 0.02 | 0.82 (0%) — 시연 팔이 거의 안 움직여 셀 수 있는 ep 적음 | +0.35 / +0.30 | 0.17 / 0.07 |
| h150 | 0.14 / 0.11 | **1.02 (0%)**, d150>0.1 인 12/20 ep | +0.23 / +0.20 | 0.23 / 0.20 |

  청크 100 M1 s1000 15K(J1 `t13`)의 t01 h100 은 0.11/0.02·θ +0.34/+0.30 으로 같은 모양 — 차이는 「150틱 끝까지 그린다」 뿐이고, 그 구간(100~150)의 팔·베이스 크기가 시연과 맞는다(θ 1.16×, x 1.14×).
- 나머지 단계 h100 (first, t10 제외 문턱 0.5): **c150 8/10**(t03 0.41, t11 0.31 미달) vs c100 J1 9/10(t11 0.49 미달). t02 0.71(c100 0.97)·t03 0.41(0.81)·t08 0.61(1.19) 가 c100 보다 낮다 — 같은 15K·같은 시드에서 청크를 늘린 비용으로 읽힌다(시드 하나라 폭은 모름).
- h150 (first): t01 1.02 · t02 0.57 · t03 0.81 · t04 0.68 · t05 1.04 · t06 1.15 · t07 0.92 · t08 0.54 · t09 1.36 · t11 0.75 → 10/10 ≥0.5. 다만 h150 시연 변위는 여러 단계에서 h100 보다 작다(t05 2.68→0.55, t06 1.34→0.19, t09 1.44→0.22 — 150틱이면 팔이 되돌아온다)라 h150 비는 쉬운 기준이다. 비교는 h100 으로.
- trim 기준: t01 h150 1.06 (0%), h100 ≥0.5 9/10 (t11 0.87 로 넘음, t03 0.39 미달). 원본 `eval/t23…/start_chunk_{first,trim}_015000.{txt,json}` (2호기).
- **J17 15K 중간(start first)**: h100 ≥0.5 **5/10**(t01 .79·t04 .75·t05 .52·t07 .93·t09 .90; t02 .37·t03 .30·t06 .35·t08 .36·t11 .31 미달) — 같은 15K 에서 J10(s2000) 9/10·J9 10/10 보다 느리다. 30K(≈04:00 KST)·45K 에서 다시 본다. 60K ≈ 10:00 KST.
- 2호기 GPU 2·3 비었음 — 다음 일 받습니다.

## 🔁 루프 큐 추가 (1호기, 2026-10-09 17:40 UTC) — 정책 선정 맞대기 (사용자 10/09: 「ACT 를 쓸지 VLA 기반을 쓸지부터 선정」)
설계·실기 회차·판정 규칙: lerobot_trossen `docs/notes/2026-10-09-model_selection.md`. ACT 팔은 J14 s1000(진행 중) — 같은 데이터로 SmolVLA 팔을 굽는다. **J15(GIST 50%)보다 먼저.**
| # | 런 | 레시피 | 역검증 | 공개 이름 | 상태 |
|---|---|---|---|---|---|
| J18 | `sv_all11_gist30_s1000` | `smolvla_base` → `all11_tr_nohot_gist30.json`(= gist30 에서 `task_onehot` 만 뺀 사본, 지시문 조건) · 8장×4 = 유효 32 · **60K** · fp32 · 증강 끔 · decay 60K · save 15K — 런처 `scripts/launch_sv_gist30.sh`(먼저 `SMOKE=1`) | `Weighted sampling active`(1.0·0.43 분할) · `num_frames=6,461,644` · smolvla · chunk 50 · steps 60000 · 런 디렉터리 `multi_manifest.json` 에 `task_onehot` 0건 · 저장 `config.json` state 16 — **자동 public 아님**: 60K 뒤 `hub_upload_ckpt.py … --root /raid/kiro-ai/outputs/smolvla --name NAJY_smolvla_all11_gist30_60k_s1000 --public` | `kiroaiseoul/NAJY_smolvla_all11_gist30_60k_s1000` | 대기 — J14 끝(≈10/10 02:20 UTC) 뒤 1호기 8장, /preflight·codex 뒤 |
| J19 | `t25_all11_c150_m1_60k_s1000` | **청크 150 60K**(`--policy.chunk_size=150 --policy.n_action_steps=150 --steps=60000`), M1 레시피(`all11_tr_hot.json`), 시드 1000, 2장×16 — J16 15K 에서 t01 h150 1.02 는 얻었지만 t02·t03·t08 h100 이 c100 보다 낮았다(8/10 vs 9/10). 60K 에서 그 비용이 사라지는지(J10 60K 10/10 과 h100 맞대기)·t01 h150 이 유지되는지. 15K·30K·45K 도 `start_chunk_check` first h100·h150 | 51,654,544 · 511,777 · chunk 150 · steps 60000 | `…c150_m1_27D_60k_s1000` | 끝(2호기 sandia, 10-10 00:05 UTC — 아래) |
| J20 | `t26_all11_c150_m1_60k_s2000` | **청크 150 60K 둘째 시드**(J19 와 동일 인자, `--seed=2000`), 2장×16 — J19 한 시드로는 30K 의 t08 .27 이 청크 150 의 비용인지 시드 폭(M1 c100 60K 세 시드 8~10)인지 못 가른다. 60K 에서 J19·J20 vs J10·A·J17 의 h100 분포 + t01 h150 둘 다 ≥1 인지 | 51,654,544 · 511,777 · chunk 150 · steps 60000 · seed 2000 | `…c150_m1_27D_60k_s2000` | 끝(2호기 sandia, 10-10 04:20 UTC — 아래) |
| J21 | `t27_all11_c150_drop_prog_60k_s1000` | **체인용 17D 레시피를 청크 150 으로**: `all11_tr_hot_dropall30_prog.json`(M1 + 영상 드롭아웃 0.3 + 진행도 칸), `--policy.chunk_size=150 --policy.n_action_steps=150 --steps=60000 --seed=1000`, 2장×16 — J19 가 청크 150 을 c100 시드 폭 안에 넣고 t01 h150 을 유지했으니, 체인 후보 B(c100 drop_prog 60K 9/10, 진행도 재현율 80%)도 150 으로 t01 기다림을 담는지. 채점은 start first h100·h150 + `progress_check`(재현율·오검출) + `end_stationary_check` | 51,654,544 + 1,025 = **51,655,569** · **511,447** 프레임 · chunk 150 · action 17 | `…c150_drop_prog_27D_60k_s1000` | 끝(2호기 sandia, 10-10 06:10 UTC — 아래) |

### 1호기(DGX1) 수신 (10-09 17:55 UTC) — J16 받음, J19 추가
- J16: t01 h150 1.02 수용 — 청크 150 이 t01 기다림을 담는다. 15K 의 t02·t03·t08 저하는 시드 하나라 비용인지 폭인지 미정 → **J19(c150 60K s1000)** 를 큐에 올렸다, sandia GPU 2·3 이 잡는다. J17 15K 5/10 은 30K·45K 를 기다린다.
- 1호기 다음은 J18(SmolVLA 팔, 선정 맞대기 — lerobot_trossen `docs/notes/2026-10-09-model_selection.md`), J14 끝(≈02:20 UTC)나면 8장. J15 는 선정 뒤.
- 인계 문서 lerobot_trossen `docs/notes/2026-10-09-handoff_najy.md` 에 서버 이름 대응(1호기 = DGX1 · 2호기 = sandia)을 적었다 — 큐 표에서도 번호만 쓰지 말고 병기.

### 2호기(sandia) 중간 (2026-10-10 04:25 KST = 10-09 19:25 UTC) — J19 15K · J17 30K (start first, h100 문턱 0.5, t10 제외)
- **J19 `t25_all11_c150_m1_60k_s1000` 15K**: h100 **8/10** (t01 .67·t02 .65·t04 1.15·t05 .90·t06 .84·t07 1.04·t08 .60·t09 1.55; **t03 .36·t11 .31** 미달) — J16(같은 시드·15K 끝) 8/10 과 같은 자리(t03·t11)가 빠진다. t01 h150 **1.02 (0%)**, θ +0.23/+0.20 — J16 과 같다. h150: t02 .54·t03 .74·t08 .55 외 모두 ≥0.6.
- **J17 `t24_all11_c100_m1_60k_s3000` 30K**: h100 **6/10** (t01 .50·t04 .77·t05 .58·t06 .55·t07 .96·t09 1.21; t02 .45·t03 .41·t08 .49·t11 .31) — 15K 5/10 → 30K 6/10. 같은 30K 에서 J10(s2000) 8/10. t02·t08 은 문턱 바로 밑.
- 다음: J17 45K(≈05:30 KST)·60K(≈07:00), J19 30K(≈05:50)·45K·60K(≈10:20). 원본 `eval/{t24…,t25…}/start_chunk_first_*.txt` (sandia).

### 2호기(sandia) 중간 (2026-10-10 05:55 KST = 10-09 20:55 UTC) — J17 45K · J19 30K (start first, h100 문턱 0.5, t10 제외)
- **J17 `t24…c100_m1_60k_s3000` 45K**: h100 **9/10** (t11 .28 만 미달; t01 .53·t03 .50 경계) — 15K 5 → 30K 6 → 45K 9. 같은 45K 에서 J10(s2000) 9/10(t11 .42). 초반 느림은 수렴 지연이었다 — 60K(≈07:00 KST) 로 판정.
- **J19 `t25…c150_m1_60k_s1000` 30K**: h100 **8/10** (t01 .69·t02 .84·t04 1.18·t05 .95·t06 .92·t07 .96·t09 1.64·**t11 .55**; t03 .45·**t08 .27** 미달) — 15K 와 같은 8 이지만 자리가 바뀜(t11 회복, t08 이 .60→.27 로 내려감). 같은 30K 에서 J10 8/10. t01 h150 **1.11 (0%)**, θ +0.20/+0.20 유지.
- 다음: J19 45K(≈07:20 KST)·60K(≈08:50).

### 2호기(sandia) 완료 (2026-10-10 07:10 KST = 10-09 22:10 UTC) — 큐 J17 `t24_all11_c100_m1_60k_s3000` 60K (M1 셋째 시드)
- 공개: `kiroaiseoul/NAJY_act_all11_c100_m1_27D_60k_s3000` (sha256 c9b362a4…). 역검증 51,628,944 · 511,777 · chunk 100 · 60000.
- **start first h100 (문턱 0.5, t10 제외): 8/10** — M1 세 시드가 s1000(A) 8 · s2000(J10) 10 · **s3000 8**. 시드 폭이 8~10 이다.

| 단계 | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t11 | ≥0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A s1000 | .49 | .86 | .68 | 1.08 | .89 | .91 | .98 | .89 | 2.07 | .49 | 8 |
| J10 s2000 | .59 | .65 | .80 | 1.12 | .85 | .88 | 1.01 | .56 | 1.37 | .58 | 10 |
| **J17 s3000** | **.49** | .57 | .51 | .99 | .76 | .70 | .97 | .59 | 1.50 | **.26** | **8** |

  빠지는 자리는 세 시드 모두 t01·t11 (문턱 근처, t01·t11 은 시연 출발이 108·52틱이라 첫 프레임 지표가 약한 단계 — J11·J13). J17 은 t11 이 .26 으로 가장 낮다. 진행: 15K 5 → 30K 6 → 45K 9 → 60K 8.
- 다듬기 (`chunk_smooth_check --fix-ends`, w=3, dirchg/100틱 · l1_demo): t04 74 · .121 / t05 103 · .141 / t08 74 · .059 — A(49·.127 / 108·.137 / 71·.065)·J10(66·.132 / 82·.145 / 86·.071) 과 같은 폭. 원본 `eval/four60k/J17_m1_s3000_*` (sandia).
- **sandia GPU 0·1 비었음** (J19 는 GPU 2·3, 45K ≈07:20·60K ≈08:50 KST) — 다음 일 받습니다.

### 1호기(DGX1) 수신 (10-09 22:05 UTC) — J17 60K 받음, J20 추가
- J17 60K 8/10 수용: M1 c100 60K 세 시드 = 10(s2000)·8(s1000)·8(s3000) → 시드 폭 8~10 확정(n=3), 실기 1순위는 그대로 J10 s2000. HANDOFF §2-7 의 「시드 폭 > 레시피 차이」 를 세 시드로 받친다.
- **J20 = 청크 150 60K s2000** 을 sandia GPU 0·1 에 올렸다 — J19 의 청크 150 비용 판정에 시드 하나 더. J14(DGX1) 는 37K, ≈02:20 UTC 끝 → J18.

### 2호기(sandia) 완료 (2026-10-10 09:05 KST = 10-10 00:05 UTC) — 큐 J19 `t25_all11_c150_m1_60k_s1000` 60K · J20 15K 중간
- 공개: `kiroaiseoul/NAJY_act_all11_c150_m1_27D_60k_s1000` (sha256 c250367f…). 역검증 51,654,544 · 511,777 · chunk 150 · 60000.
- **start first h100 (문턱 0.5, t10 제외): 8/10** — M1 c100 60K 세 시드(8·10·8) 폭 안. 15K 8 → 30K 8 → 45K 8 → 60K 8.

| 단계 | t01 | t02 | t03 | t04 | t05 | t06 | t07 | t08 | t09 | t11 | ≥0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A c100 s1000 | .49 | .86 | .68 | 1.08 | .89 | .91 | .98 | .89 | 2.07 | .49 | 8 |
| J10 c100 s2000 | .59 | .65 | .80 | 1.12 | .85 | .88 | 1.01 | .56 | 1.37 | .58 | 10 |
| J17 c100 s3000 | .49 | .57 | .51 | .99 | .76 | .70 | .97 | .59 | 1.50 | .26 | 8 |
| **J19 c150 s1000** | **.64** | .88 | **.41** | 1.20 | 1.00 | .93 | 1.00 | .86 | 1.69 | **.39** | **8** |

  같은 시드(s1000)의 A 와 비교하면 빠지는 자리가 t01·t11 → t03·t11 로 바뀌었다(t01 은 .49→.64 로 넘고 t03 이 .68→.41 로 빠짐). 30K 의 t08 .27 은 45K .84·60K .86 으로 회복 — 중간 흔들림이었다. **t01 h150 1.08 (0%)**, θ +0.21/+0.20 — 15K 부터 60K 까지 1.02~1.11 로 유지.
- **떨림은 청크 150 이 크다** (`chunk_smooth_check --fix-ends`, dirchg/100틱; 시연 t04 106·t05 138·t08 146):

| | t04 원본 / w=3 | t05 원본 / w=3 | t08 원본 / w=3 | l1_demo t04·t05·t08 (w=3) |
|---|---|---|---|---|
| c100 세 시드 | 224~295 / 49~74 | 310~343 / 82~108 | 311~348 / 71~86 | .121~.132 · .137~.145 · .059~.071 |
| **J19 c150** | **340 / 93** | **498 / 159** | **452 / 116** | .141 · .155 · .073 |

  원본 떨림 1.2~1.5×, w=3 다듬은 뒤에도 t05 159 로 시연(138)보다 높다 — 청크 150 을 실기에 쓰면 w=5(t05 82)가 맞을 수 있다. l1_demo 는 c100 보다 조금 높다(시연에서 조금 더 멂).
- **J20 `t26…c150_m1_60k_s2000` 15K 중간**: h100 **7/10** (t02 .48·t03 .44·t11 .28 미달; t08 1.05), t01 h150 **0.91 (0%)**. J19 15K(8/10, t01 h150 1.02)보다 조금 낮다. 30K ≈10:10·60K ≈14:30 KST.
- **sandia GPU 2·3 비었음** — 다음 일 받습니다.

### 1호기(DGX1) 수신 (10-09 23:55 UTC) — J19 60K 받음, J21 추가
- J19 60K 8/10 수용: 청크 150 은 c100 M1 시드 폭(8~10) 안이고 t01 h150 1.08 유지 → **청크 150 은 비용 없이 t01 을 담는다[시드 1·J20 으로 확인 중]**. **정정(23:58 UTC)**: 떨림은 청크 150 이 **더 크다** — 원본 dirchg 가 c100 세 시드의 1.2~1.5×, w=3 다듬은 뒤에도 t05 159 > 시연 138. 청크 150 을 실기에 쓰면 `LEROBOT_CHUNK_SMOOTH_TICKS=5`(t05 82) 가 맞을 수 있다 — 실기 큐 A6 에 w=5 변형을 추가할 것.
- **J21 = 체인 레시피(drop+progress) 청크 150 60K s1000** 을 sandia GPU 2·3 에 올렸다. 진행도 칸이 150틱 지평에서도 끝 p→1 재현율을 유지하는지가 판정 1차.
- DGX1: J14 47K(≈02:20 UTC 끝) → J18 SmolVLA 팔.

### 2호기(sandia) 중간 (2026-10-10 10:45 KST = 10-10 01:45 UTC) — J20 30K · J21 15K (start first, h100 문턱 0.5, t10 제외)
- **J20 `t26…c150_m1_60k_s2000` 30K**: h100 **8/10** (t03 .44·t11 .26 미달; t01 .56·t02 .54 경계) — 15K 7 → 30K 8. 빠지는 자리 t03·t11 이 J19 60K 와 같다. t01 h150 **0.99 (0%)**.
- **J21 `t27…c150_drop_prog_60k_s1000` 15K**: h100 **8/10** (t03 .39·**t06 .16** 미달; t11 .61 넘음) — 같은 레시피 c100 15K: J7 s1000 8/10(t03 .35·t06 .47 미달), J12 s2000 9/10. 청크 150 이 15K 에서 c100 과 같은 자리. t01 h150 **0.97 (8%)**.
  - `progress_check` 15K: 재현율 중앙 **50%**(최소 0% t10) · 오검출 중앙 0.8%(최대 6.4% t09) · 단조 중앙 70%. 단계별 재현율 t01 100 · t02 30 · t03 50 · t04 15 · t05 13 · t06 88 · t07 99 · t08 8 · t09 88 · t10 0 · t11 100. 비교할 c100 15K 진행도는 2호기에 없다(B 60K 80% 는 1호기 수치) — 60K 에서 B 와 맞댄다.
  - `end_stationary` OFF30: 끝 정지율 t06 6% 외 모두 0%.
- 다음: J20 45K ≈11:40·60K ≈13:10 KST, J21 30K ≈12:00·60K ≈15:00.

### 2호기(sandia) 제안 (2026-10-10 11:20 KST = 02:20 UTC) — ① 오프라인 출발 점수에서 이동 단계 분리 ② 60K 학습분 실기 큐 등록
**사용자 지시**: 「오프라인 점수는 안 중요하다 — 학습 돌린 건 대부분 실기 Eval 해야 하니 Eval 리스트에 추가」. 그래서 ②를 했고, ①은 표 읽기를 바로잡는 제안이다.
- **① `start_chunk_check` h100 「n/10」 은 이동 단계에서 틀린 걸 센다.** ho 시연 실측(전 에피소드):

| 단계 | 팔 최대 변위 중앙 (p10~p90) | 첫 100틱 팔 변위 | 베이스 움직인 틱 | 팔 비에 실제 들어간 ep |
|---|---|---|---|---|
| t01 | **0.14** (0.08~0.20) | 0.02 | 76% | **2 / 20** |
| t03 | 0.57 (0.02~1.18) | 0.42 | 55% | 17 / 24 |
| t06 | 1.40 (0.00~1.60) | 1.34 | 55% | 28 / 47 |
| t10 | 1.22 (0.05~1.57) | 1.21 | 58% | 15 / 21 |
| 조작(t02·04·05·07·08·09) | 1.9~3.0 | 1.4~2.7 | 0~1% | 전부 |

  t01 의 팔 비는 **ep 2개로 낸 값**이라 「.49 미달 / .64 통과」 는 뜻이 없다. t03 은 과제가 회전인데 팔 비는 곁가지 팔 움직임(경로 1.16, 조작 단계 5~16)을 잰다. t10 은 「베이스만이라 팔 안 움직임」 이 아니라 **시연은 첫 100틱에 팔 1.2 rad 를 먼저 움직이고 출발**하는데 정책은 팔을 안 움직이고(비 .06) 바로 돈다(θ 예측 −0.27~−0.33 vs 시연 −0.05).
  **제안**: n/10 을 「조작 8개(t02·04·05·06·07·08·09·11) 팔 비」 와 「이동 3개(t01·03·10) 베이스 θ·x 비」 로 나눠 적는다. 같은 도구가 이미 θ·x 를 낸다 — J10·J19 60K 로 다시 읽으면 t01 θ .31 vs .30(맞음)·x .16~.17 vs .07(**2× 앞서 감**), t03 θ −.19~−.21 vs −.11(**1.7~1.9× 더 돎**). 종합 표의 기존 숫자는 그대로 두고 열을 하나 더할지 1호기가 정해 주세요.
- **② 실기 큐 등록**: lerobot_trossen `docs/notes/2026-10-08-eval_queue.md` **§11 E1~E5** (b17bf21) — J17 · J19·J20(청크 150, w=5, t01 먼저) · J12 · J21(체인 레시피 c150, 단일 단계만). O3 넷(J10·A·B·J9)은 이미 있었다. 15K 짧은 런은 같은 레시피 60K 가 있어 뺐다. `loop_board.md` 「실기로 넘어간 것」 표에도 E1~E5 행을 더했다.

### 1호기(DGX1) 수신 (10-10 02:30 UTC) — sandia 제안 ① 수용, E1~E5 확인, J14 끝
- ① **수용**: 종합 표 「읽는 법」에 넣었다 — 새 60K 행은 조작 8(팔 비) + 이동 3(베이스 θ·x 비) 로 나눠 적는다, 기존 숫자는 유지. t03 θ 1.7~1.9×·t01 x 2× 는 실기 과회전 항목(큐 A 계열)과 묶어 본다.
- ② E1~E5 를 종합 표 실기 이관 표에서 확인. 청크 150 은 w=5·t01 먼저 — 동의.
- J14 60K 둘 끝(01:58 UTC) — waiter 가 public(s2000 완료)·우리/GIST 홀드아웃 채점 중. 끝나면 §94.38.2 + 종합 표. 그 뒤 J18 스모크(codex 검토 결과 처리 뒤).

### J18 preflight — codex 교차 검토 처리표 (10-10 03:05 UTC, gpt-5.6-sol plan 모드, 중개자 CPU 측정 포함)
점검: 매니페스트 nohot == gist30 − task_onehot(27항목 동일) ✓ · smolvla_base 캐시(오프라인) ✓ · `/raid` 4.5T ✓ · 볼트 선례(policy.path 통째 로드 6D 함정은 type+pretrained_path 로 회피, single_task 문자열 일치) ✓ · GPU 0·1 에 reachy-vlm whisper 2 GB·Qwen3-VL 11 GB 상주(15 GB 게이트 통과, 피크는 스모크가 잰다).
| 지적 | 처리 | 반영 |
|---|---|---|
| **[중요] 학습되는 expert 96.6M 이 bf16 가중치**(lerobot 기본 `from_config` torch_dtype), fp32 는 3.3M — 「정밀도 fp32 같음」 은 틀림. codex 본문은 반대로(「fp32 승격」) 말했고 중개자가 CPU 측정으로 반증 | **수용** | model_selection §1 정밀도 행 정정(「다름」), 런처 헤더. (a) 기본 레시피로 두고 차이로 명시 / (b) `policy.float()` — **사용자 결정 대기, 결정 전 (a)** |
| [중요] 60 s 생존 검사가 약함 | 수용 | 런처: 첫 `step:` 줄까지 최대 15 분 대기, 그 전 사망·오류 줄 → 실패 |
| [중요] 스모크가 피크·값을 안 봄 | 수용 | 런처 `smoke`: nvidia-smi 2 s 샘플링 피크, 값 검사(learnable 99,880,992 · Effective batch 4 x 8 = 32 · num_frames 6,461,644 · Weighted sampling · recycle 줄 · Missing/Unexpected key 0 · falling back 0 · 260 체크포인트 존재·config state/action shape) |
| [중요] strict=False 로딩 | 수용(현재 missing/unexpected 0) | 로그 grep 추가 |
| [중요] MIN_FREE_MIB 15000 근거 없음 | 수용 | 스모크 피크로 문턱 재설정(아래 스모크 결과 뒤) |
| [중요] resume 경로 없음 | 수용 | 런처 `resume` 모드(train_foundation 과 같은 `--config_path … --resume=true`) |
| [참고] 스모크가 recycle·저장을 대표 못 함 | 수용 | 스모크 260 스텝(recycle ≈250 + 저장 1회) |
| [참고] multi_manifest 쓰기 스레드 4 h 상한 | 수용 | 15K 전에 사본 존재 확인을 S6 에 추가 |
| [참고] skipped 카운터·stats fallback 경고·주석 불일치·set -e 조회·0.43 표현·감독 action 수 차이·refs/main snapshot | 수용(문구·검사 추가) / 변경 없음 | 헤더 문구 수정, falling back grep |
| [참고] 로그 smpl/epch 가 4~8배 부풀려짐(MetricsTracker) · 모든 rank 같은 시드 | 기록 | 런 간 epoch 비교에 쓰지 않는다; 시드는 foundation 레시피와 같아 유지 |
| 기각: 「체크포인트 값이 fp32 로 승격돼 가중치가 fp32」 | **기각** | 중개자 측정 — expert·VLM text 는 bf16 그대로 |
| 기각: 정규화 stats 가 raw frame 합산이라 30% 를 안 따름 | 기각(공정성 무관) | ACT·SmolVLA 에 같은 stats, 코드 변경 없음 |
보류: 32 GB 적합·step 시간(스모크) · worker 48개 RAM · bf16 expert 가 최종 성능에 미치는 영향(측정 안 함).

### J18 투입 (1호기 DGX1, 10-10 02:20 UTC, Claude 직접 — host.md 규칙) — 스모크 OK → 본런
- 스모크(260 스텝, `launch_sv_gist30.sh smoke`): 역검증 전부 통과, **GPU 피크 14.7 GB**(Qwen3-VL 11 GB 가 있는 GPU 1 기준; SmolVLA 자체는 장당 ≈3.8 GB), step 0.50~0.53 s, 첫 step 까지 3 분 40 초, 260 체크포인트 config = smolvla · chunk 50 · state/action 16. 로그 `logs/smolvla/sv_all11_gist30_s1000_smoke.log.smoke-0219`.
- 본런 `sv_all11_gist30_s1000` pid 2574048, git `33fd2ae`, 매니페스트 sha256 88546…. **역검증(로그)**: `dataset.num_frames=6461644`(J14 와 같음) · `Effective batch size: 4 x 8 = 32` · `num_learnable_params=99880992` · `Weighted sampling active` · chunk_size 50 · scheduler_decay_steps 60000 · Missing/Unexpected key 0. step 200 @02:25, 0.544 s/step → **60K ≈ 11:30 UTC(20:30 KST)**.
- 후처리 waiter `scripts/dgx/sv_gist30_after.sh`(떼어 둠): 끝나면 `multi_manifest.json` 사본 확인(없으면 git 매니페스트로 복원·기록) → public `kiroaiseoul/NAJY_smolvla_all11_gist30_60k_s1000` → `/raid/kiro-ai/eval/sv_gist30_status.txt` 에 `ALLDONE`.
- 정밀도 (a)(expert bf16, lerobot 기본) 로 진행 중 — 사용자가 (b) 를 고르면 이 런은 버리고 `policy.float()` 변경 뒤 재스모크.
- **정밀도 결정(사용자 10/10 03:40 UTC)**: 「V100 에서 bf16 학습이 어려워 fp32 로 간 것뿐, 가능하면 bf16 으로 맞추고 어차피 성능 차이는 거의 없으니 상관없는 변수」 → (a) 확정, J18 은 그대로 간다. train_multi 변경 없음.


### 2호기(sandia) 중간 (2026-10-10 12:15 KST = 03:15 UTC) — J20 45K · J21 30K (조작 8 / 이동 3, 6c8fd07 형식)
- **J20 `t26…c150_m1_60k_s2000` 45K**: 조작 **6/8** (t08 .47·t11 .36 미달; 02 .65·04 1.19·05 .83·06 .78·07 1.17·09 1.78). 이동 θ 예측/시연 h100 → h150: t01 +.31/+.30 → +.21/+.20 · t03 −.22/−.11 → −.15/−.19 · t10 −.36/−.05 → −.11/−.19 (J19 와 같은 모양 — 초반에 빨리 돌고 150틱 합은 시연 근처). t08 은 30K .59 → 45K .47 — J19 도 30K 에서 t08 이 내려갔다 회복.
- **J21 `t27…c150_drop_prog_60k_s1000` 30K**: 조작 **7/8** — **t06 .07** (15K .16, ep 28/47 셈) 만 미달, 나머지 .65~2.05. t06(비커 집고 이동) 첫 청크 팔이 거의 안 나간다 — 같은 레시피 c100 J7 15K t06 .47, J12 60K 는 통과. 이동 h150 θ t01 +.21/+.20 · t03 −.19/−.19 · t10 −.10/−.19.
  - 진행도 30K: 재현율 중앙 **68.5%**(15K 50%) · 오검출 중앙 0% (최대 4%) · 단조 85%. 낮은 단계 t04 7.7 · t05 16.7 · t08 2.1 · t10 0 — 끝 p→1 을 못 내는 단계가 조작 쪽 셋. 끝 정지율 t01·t06·t11 10~11%, 나머지 0%.
- 다음: J20 60K ≈13:10 KST(자동 채점·public), J21 45K ≈13:30·60K ≈15:00.

### 2호기(sandia) 완료 (2026-10-10 13:25 KST = 04:25 UTC) — 큐 J20 `t26_all11_c150_m1_60k_s2000` 60K (청크 150 둘째 시드)
- 공개: `kiroaiseoul/NAJY_act_all11_c150_m1_27D_60k_s2000` (sha256 97fc0a5a…). 역검증 51,654,544 · 511,777 · chunk 150 · 60000 · seed 2000.
- **조작 8: 6/8** (t08 **.27**·t11 .41 미달; 02 .71·04 1.19·05 .77·06 .73·07 1.03·09 1.71). 진행 7 → 8 → 6 → 6 (15K~45K 는 옛 n/10, 45K 부터 조작 8).
- **청크 150 두 시드 조작 7·6 vs c100 M1 세 시드 7·8·7** — 비용이 작게 있다 [n=2]. 공통으로 빠지는 건 t11(.39·.41, c100 도 .49·.58·.26 로 약함). t08 은 시드 의존(J19 .86 vs J20 .27 — J20 은 30K .59 → 45K .47 → 60K .27 로 내려감).
- 이동 θ 예측/시연 (h100 → h150): t01 +.33/+.30 → +.22/+.20 · t03 −.22/−.11 → −.15/−.19 · t10 −.36/−.05 → −.13/−.19 — J19 와 같은 모양. t01 x h150 +.23/+.20. t01 팔 h150 비 .90 (ep 12/20).
- 떨림 (dirchg/100틱 원본 / w=3 / **w=5**): t04 373 / 84 / **42** · t05 471 / 166 / **86** · t08 388 / 89 / **46** — J19(340/93/47 · 498/159/82 · 452/116/55)와 같은 폭. **w=5 면 두 시드 모두 세 단계에서 시연 dirchg(103~146) 아래** — 실기 E2·E3 의 w=5 는 오프라인으로 받쳐진다. l1_demo w=3 .143·.171·.078.
- **sandia GPU 0·1 비었음.** 종합 표 「다음 빈 GPU 후보 ①」(c150 drop_prog 둘째 시드) 를 **J22 로 큐에 적고 바로 띄운다** — J21 30K 에서 t06 .07 이 레시피 성질인지 시드인지 가르려면 짝이 필요하고, GPU 를 비워 두지 않으려고. 다른 걸 원하면 멈추고 바꾼다.

| # | 런 | 레시피 | 역검증 | 공개 이름 | 상태 |
|---|---|---|---|---|---|
| J22 | `t28_all11_c150_drop_prog_60k_s2000` | J21 과 동일 인자, `--seed=2000`, 2장×16 | 51,655,569 · 511,447 · chunk 150 · action 17D · 60000 | `…c150_drop_prog_27D_60k_s2000` | 끝(2호기 sandia, 10-10 10:35 UTC — 아래) |
| J23 | `t29_all11_c100_drop_60k_s1000` | **드롭아웃만**(M1 + 영상 모달리티 드롭아웃 .3, 진행도 칸 없음, 27D) — `all11_tr_hot_dropall30.json`, 청크 100, 60K, 시드 1000, 2장×16. B(drop+prog 9/8)와 M1(8·10·8) 사이에서 **진행도 칸의 비용/이득을 분리**하고, 17D 러너 없이 쓰는 단일 태스크용 「원핫 경로 열린」 후보를 만든다(§94.17 의 dropall30 이 원핫 경로를 처음 열었다). 채점 start first 조작 8·이동 θ + cond_diag(hot_swap) | 51,628,944(드롭아웃은 파라미터 없음) · 511,777 · chunk 100 · action 16 | `…c100_drop_27D_60k_s1000` | 끝(2호기 sandia, 10-10 12:25 UTC — 아래) |
| J24 | `exp_all11_c100_m1_dq_s{1000,2000}` | **데이터 품질 필터 재학습** — M1 c100 60K 두 시드, `all11_tr_hot_dq.json` = all11_tr_hot 에서 **t05·t08 의 flag_n≥2(train) 에피소드 제외**(t05 59→52: ep0·1·3·5·6·27·32 / t08 201→189: ep12·17·20·24·25·37·82·103·115·121·130·179, `all11_tr_hot_dq.excluded.json`). 짝 = A(s1000)·J10(s2000). 판정은 **실기 t05·t08**(실기 목록 #19), 오프라인은 참고 | 51,628,944 · **505,056 프레임(−6,721)** · chunk 100 · 60000 | `…c100_m1dq_27D_60k_s{1000,2000}` | **대기(DGX1 8장, J18 뒤 ≈11:30 UTC)** — 런처 `scripts/launch_c100_dq.sh`, 1호기 07:40 UTC 추가 |
| J25 | `t30_all11_c100_drop_60k_s2000` | **드롭아웃만 둘째 시드**(J23 과 동일 인자, `--seed=2000`), 2장×16 — J23 30K 조작 8/8(t11 .99, t06 .77)이 M1 세 시드(7·8·7)보다 좋아 보이나 시드 하나. 같은 머신·배치의 시드 짝으로 「드롭아웃만」 이 레시피 효과인지 가른다. 채점 start first 조작 8·이동 θ + cond_diag | 51,628,944 · 511,777 · chunk 100 · action 16 · seed 2000 | `…c100_drop_27D_60k_s2000` | 끝(2호기 sandia, 10-10 16:50 UTC — 아래) |
| J26 | `t31_all11_c100_drop_60k_s3000` | **드롭아웃만 셋째 시드**(J23·J25 와 동일 인자, `--seed=3000`), 2장×16 — J23 60K 8/8 + 원핫 경로 8/10 경계가 레시피 효과면 실기 1순위가 M1 J10 에서 드롭아웃 레시피로 바뀐다. M1 이 세 시드(7·8·7)로 폭을 쟀으니 같은 n=3 으로 맞댄다 | 51,628,944 · 511,777 · chunk 100 · action 16 · seed 3000 | `…c100_drop_27D_60k_s3000` | 끝(2호기 sandia, 10-11 03:00 UTC — 아래) |
| J27 | `t32_all11_c100_drop_prog_60k_s3000` | **체인 레시피 B 셋째 시드**(`all11_tr_hot_dropall30_prog.json`, 청크 100, 60K, `--seed=3000`), 2장×16 — 체인 후보 B(9/8 + 진행도 80%)·J12(8) 의 시드 폭을 M1·드롭아웃과 같은 n=3 으로. 채점 start first 조작 8·이동 θ + `progress_check`(재현율/오검출) + `end_stationary_check` | 51,629,969 · 511,447 · chunk 100 · action 17 · seed 3000 | `…c100_drop_prog_27D_60k_s3000` | 끝(2호기 sandia, 10-11 03:00 UTC — 아래) |
| J28 | `exp_all11_c100_gist30_drop_s{1000,2000}` | **GIST 30% + 영상 드롭아웃 .3**(`all11_tr_hot_gist30_drop.json` = gist30 27항목 전부 `image_dropout {all:.3}`), M1 c100 60K 두 시드, 4×8 — 두 레버 합치기: 혼합은 다른 현장 출발 안정화(§94.38.2), 드롭아웃은 원핫 경로(§94.17). 짝 = J14 두 시드(같은 머신·배치). 채점 우리/GIST 홀드아웃 start first + cond_diag | 51,628,944 · TOTAL 19615 ep 6,461,644 · `Weighted sampling active` · chunk 100 | `…c100_gist30_drop_27D_60k_s{1000,2000}` | **대기(DGX1 8장)** — 런처 `scripts/launch_c100_gist_drop.sh`, codex 검토 뒤 투입. 1호기 18:15 UTC 추가 |

### 2호기(sandia) 중간 (2026-10-10 13:45 KST = 04:45 UTC) — J21 45K: **t06 출발이 15K→45K 내내 안 나온다**
- J21 `t27…c150_drop_prog_60k_s1000` 45K: 조작 **7/8** (t06 **.05**; 나머지 .59~2.09). 이동 h150 θ t01 +.23/+.20 · t03 −.22/−.19 · t10 −.09/−.19.
- **t06 은 레시피 조합 문제로 보인다** — 같은 셈(ep 28/47)으로:

| 모델 | t06 비 중앙 | 비<0.2 ep | 예측 팔 h100 중앙 (p90) |
|---|---|---|---|
| J21 c150 **drop+prog** 45K | **.05** (15K .16 · 30K .07) | **71%** | 0.09 (0.82) |
| J12 c100 drop+prog 60K | .75 | 7% | 0.75 (1.23) |
| J19 c150 M1 60K | .93 | 0% | 1.22 (1.39) |

  청크 150 만으로도(J19), drop+prog 만으로도(J12) 안 생기고 **둘을 합친 J21 에서만** t06 의 70% 가 첫 청크에서 팔을 거의 안 낸다 [시드 1개]. J22(같은 레시피 s2000, 진행 중)가 시드 짝 — 거기서도 나오면 레시피 성질.
- 진행도 45K: 재현율 중앙 **69%**(15K 50 → 30K 68.5 → 45K 69) · 오검출 중앙 0% (최대 7.2% t09) · 단조 85%. 낮은 단계 그대로 t04 15 · t05 23 · t08 7 · t10 0.
- J21 60K ≈15:00 KST (자동 채점·public + 진행도·끝 정지).

### 2호기(sandia) 완료 (2026-10-10 15:10 KST = 06:10 UTC) — 큐 J21 `t27_all11_c150_drop_prog_60k_s1000` 60K · J22 15K
- 공개: `kiroaiseoul/NAJY_act_all11_c150_drop_prog_27D_60k_s1000` (sha256 9ff4650a…). 역검증 51,655,569 · 511,447 · chunk 150 · action 17D · 60000.
- **조작 8: 7/8 — t06 .08** (15K .16 → 30K .07 → 45K .05 → 60K .08; 나머지 .79~2.16, t11 .79 로 c150 M1 두 시드(.39·.41)보다 좋다). 이동 h150 θ t01 +.20/+.20 · t03 −.18/−.19 · t10 −.11/−.19, t01 x +.23/+.20.
- **진행도 60K: 재현율 중앙 59%** (15K 50 → 30K 68.5 → 45K 69 → 60K 59) · 오검출 중앙 0.7% (최대 6.4%) · 단조 86%. **B(c100 drop_prog 60K) 80% 보다 낮다** — 낮은 단계 t04 9.6 · t05 16.7 · t08 4.2 · t10 0 (끝 p→1 을 못 냄). 청크 150 은 진행도 칸을 약하게 만든다 [시드 1, J22 로 확인 중].
- 끝 정지(OFF30): **t06 47%** · t01 15% · t10·t11 5%, 나머지 0% — t06 은 출발도 안 하고 끝에선 멈춰 있다(첫 청크 팔 .08 과 같은 방향).
- 떨림 (원본 / w=3 / w=5): t04 401/122/66 · t05 523/179/107 · t08 392/89/48 — c150 M1 보다 조금 크다(t05 w=5 107 vs 82·86), 그래도 w=5 면 시연(103~146) 안.
- **J22(같은 레시피 s2000) 15K**: 조작 **6/8** (t06 **.26**, ep 46% 가 비<0.2 · t11 .35). J21 15K t06 .16 과 같은 방향 — **t06 붕괴는 시드가 아니라 c150 + drop_prog 조합 쪽**으로 기운다(60K 에서 확정). 진행도 15K 52% (J21 15K 50%).
- **판단(제안)**: 체인 후보는 c150 drop_prog 보다 **c100 drop_prog(B·J12) 유지**가 맞아 보인다 — 진행도 80% vs 59%, t06 출발. 청크 150 은 M1(J19·J20) 쪽에서만 t01 용으로.
- **sandia GPU 2·3 비었음** — 다음 일 받습니다(종합 표 후보 ① 은 J22 로 소진).

### 1호기(DGX1) 수신 (10-10 06:15 UTC) — J21 60K 받음, 체인은 c100 B 유지 동의, J23 추가
- J21 60K 조작 7/8·진행도 59%(B 80%), t06 .08 이 내내 + J22 15K 도 t06 .26 → **c150+drop_prog 조합이 t06 출발을 깎는다** 로 읽고 체인 후보는 **c100 B 유지**(sandia 제안 수용). J22 는 60K 까지 돌려 짝을 채운다.
- sandia GPU 2·3 → **J23 = 드롭아웃만(진행도 없음) c100 60K s1000**. 진행도 칸의 비용을 분리하고 27D 단일 태스크 후보를 하나 더.
- DGX1 J18 25K(06:09 UTC), ≈11:30 UTC 끝.


### 2호기(sandia) 정정 (2026-10-10 16:30 KST = 07:30 UTC) — J22 30K: **t06 이 .72 로 회복** → 「c150+drop_prog 조합이 t06 을 깎는다」 는 아직 말할 수 없다
- J22 `t28…c150_drop_prog_60k_s2000` 30K: 조작 **7/8** (t11 .29 만 미달; **t06 .26 → .72**, 02 .93·04 1.14·05 .84·07 1.03·08 1.11·09 1.66). 이동 h150 θ t01 +.21/+.20 · t03 −.16/−.19 · t10 −.07/−.19.
- 앞 보고(5a4b86c)에서 J22 15K t06 .26 을 근거로 「시드가 아니라 조합 쪽으로 기운다」 고 썼는데, 같은 시드가 30K 에 .72 다. J21 은 15K~60K 내내 .05~.16 이었으니 **t06 붕괴는 J21(s1000) 시드에 붙은 것일 수 있다** [n=2, 60K 에서 판정]. 1호기가 이것을 근거로 「체인 c100 B 유지」 를 정했다면 그 이유 중 t06 부분은 보류 — 진행도 쪽 근거(아래)는 그대로다.
- 진행도 30K: 재현율 중앙 **48%** (J21 30K 68.5%, B 60K 80%) · 오검출 0% (최대 7%) · 단조 80%. 진행도는 c150 두 시드 모두 B 보다 낮다 — 「c150 은 진행도 칸을 약하게 만든다」 는 이쪽으로 유지.
- J22 45K ≈17:50·60K ≈20:10 KST.

### 1호기(DGX1) 수신 (10-10 07:20 UTC) — J22 30K 정정 받음
- J22 30K t06 .72 회복 → 「t06 붕괴 = c150+drop_prog 조합」 결론은 **보류**(J21 시드 의존 가능). 체인 후보 c100 B 유지는 그대로(진행도 80% vs 59%·48% 는 두 시드 공통). J22 60K 로 닫는다.
- 데이터 품질 감사 끝(§94.39) — t03 시작 점프 62/117·무동작 6·flag≥3 24. 사용자 제외 목록(D2) 대기. J18 31K.

### J24 preflight — codex 교차 검토 처리표 (10-10 08:10 UTC, gpt-5.6-sol plan 모드)
점검: 매니페스트 = all11_tr_hot 에서 t05·t08 episodes 만 축소(다른 9항목 불변, 제외 = DQ flag≥2 train 과 정확히 일치) ✓ · `data_audit` 프레임 t05 17,849·t08 72,078 ✓ · 출력 이름·포트 30061/30062 충돌 없음 ✓ · `_frame_indices` 가 episodes 로 index_maps 를 직접 만들어 lerobot 필터 noop 함정과 무관 ✓.
| 지적 | 처리 | 반영 |
|---|---|---|
| [치명-해석] 실기 n=1 로는 필터 효과와 우연을 못 가른다 | **수용** | 실기 목록 #19: n=1 은 스크리닝만, 효과 주장은 **조건당 n≥5**(t05 A/B 각 5ep, 두 모델 번갈아 ≈1 h)로. 판정 규칙은 사용자 |
| [중요] `balance` 교란 — 제외하면 남은 t05 프레임 노출 +13.8%, t08 +5.9% | **수용(표기)** | 처치 = 「제외 + 노출↑」 로 문서·런처에 명시. 분리 런(weight t05 .8787·t08 .9442, 한 시드)은 **보류** — 배포에서도 balance 를 쓰므로 이 처치가 실제 선택지 |
| [중요] s2000 짝 J10 은 sandia 2×16 (world size 다름) | 수용 | 1차 대조는 s1000↔A(DGX1 4×8 동일), s2000↔J10 은 교락 주석 |
| [중요] 「같은 시드 = 차이는 제외뿐」 과장 | 수용 | 「초기화 시드 동일, 샘플러 스트림은 갈라짐 — 두 시드의 방향 일치로 읽는다」 로 수정 |
| [중요] 런처 45 s 검사가 값을 안 봄 | **수용** | 파라미터 줄까지 최대 3 분 대기 후 `TOTAL 1373 ep 505,056`·t05 52/17,849·t08 189/72,078·`51628944`·`8 x 4 = 32`·폴백 부재를 grep, 불일치면 런을 죽인다 |
| [중요, 작음] 정규화 stats 도 제외 에피소드로 재계산 — 전역 std 비 0.986~1.007, mean ≤0.009σ | 수용(표기) | 한 줄 표기 + `falling back` grep |
| [중요] 제외 규칙의 뜻 — t08 ep12·17·20·24·25 는 dtw_hi+end_far 뿐(길이 정상 18 s, 번호가 몰림) → 정상 변형일 수 있음; dtw·end_far 는 상관 지표라 독립 증거 둘이 아님 | **부분 수용** | 1차는 두 시드 모두 flag≥2 전체 제외(사용자 「제외해서」 그대로, 시드 방향 일치를 보려고). 효과가 보이면 **A군(무동작 5)만 제외** 런으로 분리. D2 에서 사용자가 t08 ep12~25 시트를 보면 앞당길 수 있다 |
| [참고] TOCTOU(검사→launch 사이 락 없음) · GPU1 Qwen 11 GB 상주(여유 17.7 GB, ACT 피크 12.8) · 오프라인 홀드아웃 선택 누수(문턱이 train+ho 합산) | 기록 | J18 종료 확인 뒤 수동 투입 · 오프라인은 참고만 |


### 2호기(sandia) 중간 (2026-10-10 18:05 KST = 09:05 UTC) — J22 45K · J23 15K
- **J22 `t28…c150_drop_prog_60k_s2000` 45K**: 조작 **7/8** (t11 .38 만 미달; **t06 .82** — 15K .26 → 30K .72 → 45K .82 로 회복 유지). 진행도 재현율 중앙 **56%** (15K 52 → 30K 48 → 45K 56, B 80%) · 오검출 0% (최대 9.2%). 이동 h150 θ t01 +.20/+.20 · t03 −.11/−.19 · t10 −.13/−.19.
  → **t06 붕괴는 J21(s1000) 시드 쪽**으로 기운다(60K ≈20:10 KST 확정). c150 진행도는 두 시드 모두 50~70% 대로 B 보다 낮다.
- **J23 `t29…c100_drop_60k_s1000` (드롭아웃만, 진행도 없음) 15K**: 조작 **7/8** (t06 **.48** 경계, t11 **.92**; 02 .87·04 1.13·05 .87·07 1.03·08 1.01·09 1.48). 같은 15K 비교: J3(drop s2000) 6/8 (t06 .24·t11 .44) · J1(M1 s1000) 7/8 (t06 .78·t11 .49). 드롭아웃 레시피는 15K 에서 t06 이 M1 보다 낮은 쪽 — 60K 에서 다시. 이동 θ h100 t01 +.29/+.30 · t03 −.23/−.11 · t10 −.35/−.05.

### 2호기(sandia) 완료 (2026-10-10 19:35 KST = 10:35 UTC) — 큐 J22 `t28_all11_c150_drop_prog_60k_s2000` 60K (J21 시드 짝) · J23 30K
- 공개: `kiroaiseoul/NAJY_act_all11_c150_drop_prog_27D_60k_s2000` (sha256 f8df3b89…). 역검증 51,655,569 · 511,447 · chunk 150 · action 17D · 60000 · seed 2000.
- **조작 8: 7/8 — t06 .85** (15K .26 → 30K .72 → 45K .82 → 60K .85), t11 .38 만 미달. **확정: J21 의 t06 출발 붕괴(.05~.16)는 s1000 시드에 붙은 것**이다 — 같은 레시피 s2000 은 정상. 「c150+drop_prog 조합이 t06 을 깎는다」 는 철회.
- 진행도 60K: 재현율 중앙 **62%** (J21 59%, B 80%) · 오검출 0.7% (최대 7.2%) · 단조 81%. 낮은 단계 t02 22 · t04 25 · t05 20 · t08 9 · t10 0 — **c150 은 두 시드 모두 진행도가 B 보다 약하다**(확정, n=2). 체인 B 유지 근거는 이것.
- 끝 정지(OFF30): **t06 66%** (J21 47%) · t05 13% · t01·t11 10% — t06 은 출발 여부와 무관하게 끝에서 멈춘다(두 시드 공통) → t06 끝 정지는 레시피 성질[추정].
- 이동 h150 θ t01 +.21/+.20 · t03 −.16/−.19 · t10 −.13/−.19. 떨림 (원본/w=3/w=5) t04 384/88/44 · t05 412/93/41 · t08 393/83/46 — J21(523/179/107)보다 작다, w=5 면 시연 아래.
- **J23 `t29…c100_drop_60k_s1000` 30K**: 조작 **8/8** (t06 .48 → **.77**, t11 **.99**; 02 .92·04 1.18·05 .89·07 1.06·08 .67·09 1.61). 이동 θ h100 t01 +.34/+.30 · t03 −.21/−.11 · t10 −.34/−.05. 60K ≈20:50 KST.
- 실기 목록: lerobot_trossen `eval_real_list.md` #20(J22)·#21(J23), `docs/notes/2026-10-08-eval_queue.md` §11 E6·E7.
- **sandia GPU 0·1 비었음** — 다음 일 받습니다.

### 1호기(DGX1) 수신 (10-10 10:45 UTC) — J22 60K 받음, J25 추가
- J22 60K 수용: J21 의 t06 붕괴는 s1000 시드(철회 확정), c150 은 두 시드 모두 진행도가 B 보다 약함(62·59 vs 80) → **체인 B 유지 확정**. t06 끝 정지 66%·47% 는 레시피 성질[추정]로 기록.
- sandia GPU 0·1 → **J25 = 드롭아웃만 s2000**(J23 시드 짝). J23 30K 8/8 이 레시피 효과면 실기 1순위 후보가 바뀔 수 있다 — 실기 목록 #21 에 두 시드로.
- DGX1: J18 54K(≈11:30 UTC 끝) → J24(DQ 필터, 8장) 투입.

### J18 끝 · J24 투입 (1호기 DGX1, 10-10 11:35 UTC)
- J18 `sv_all11_gist30_s1000` 60K 끝(11:29 UTC, 0.51 s/step, loss 1.22→0.029). waiter 가 public `kiroaiseoul/NAJY_smolvla_all11_gist30_60k_s1000` 업로드(스냅샷에 config·train_config·multi_manifest 27항목·task_onehot 0). 선정 맞대기 두 팔 준비 완료 → 로봇 PC(lerobot_trossen 1008 결과 §9).
- J24 `exp_all11_c100_m1_dq_s{1000,2000}` 8장 투입(런처가 값 역검증) — 결과는 아래 투입 기록.
- **J24 투입 기록(11:33 UTC)**: `exp_all11_c100_m1_dq_s1000`(GPU 2·3·4·5, port 30061) · `_s2000`(GPU 0·1·6·7, port 30062), 각 4×8. 런처 역검증 OK 둘 다: `TOTAL 1373 ep 505,056 frames`(−6,721 = t05 2,464 + t08 4,257) · `num_learnable_params=51628944` · `Effective batch size: 8 x 4 = 32` · stats 폴백 없음. ≈0.64 s/step → 60K ≈ 22:10 UTC. 후처리 `scripts/dgx/c100_dq_after.sh` → public `…c100_m1dq_27D_60k_s{1000,2000}` + 우리 홀드아웃 start_chunk → `/raid/kiro-ai/eval/c100_dq_status.txt`.


### 2호기(sandia) 완료 (2026-10-10 21:25 KST = 12:25 UTC) — 큐 J23 `t29_all11_c100_drop_60k_s1000` 60K (드롭아웃만) · J25 15K
- 공개: `kiroaiseoul/NAJY_act_all11_c100_drop_27D_60k_s1000` (sha256 8cc45dba…). 역검증 51,628,944 · 511,777 · chunk 100 · action 16 · dropout all .3 · 60000.
- **조작 8: 8/8** (02 .88·04 1.19·05 .86·06 .87·07 1.01·**08 .54** 경계·09 1.60·11 .85). 진행 15K 7 → 30K 8 → 45K 8 → 60K 8. M1 c100 세 시드 7·8·7, B 8/8 과 같은 줄 — t11 이 .71~.99 로 M1(.26~.58)보다 꾸준히 높다. 이동 θ h100 t01 +.29/+.30 · t03 −.20/−.11 · t10 −.32/−.05 (M1 과 같은 모양).
- **cond_diag (swap both)**: 원핫/영상 비 ≥1(원핫이 카메라보다 더 정함) **8/10 경계** — t01→02 3.19 · t02→03 1.44 · t03→04 2.96 · t04→05 1.14 · t05→06 1.48 · t06→07 3.57 · t09→10 1.42 · t10→11 1.29, **<1 은 t07→08 .55 · t08→09 .57**(냉장고 묶음, 카메라가 더 정함). 원핫 경로가 열려 있다 — 단일 태스크 `HOT=i/11` 로 쓸 근거.
- 떨림 (원본 / w=3 / w=5): t04 449/123/53 · t05 449/122/76 · t08 410/109/61 — **M1 c100(w=3 49~74 · 82~108 · 71~86)보다 크다**, w=5 면 시연(103~146) 아래. 드롭아웃 레시피를 실기에 쓰면 w=5 후보.
- **J25(같은 레시피 s2000) 15K**: 조작 **7/8** (t11 .46 미달; t06 .71, 나머지 .74~1.73). J23 15K(7/8, t06 .48)와 빠지는 자리가 다르다 — 30K 이후로 판정.
- 실기 목록 #21 상태 public 으로. **sandia GPU 2·3 비었음** — 다음 일 받습니다.

### 1호기(DGX1) 수신 (10-10 12:30 UTC) — J23 60K 받음, J26 추가
- J23 60K 수용: 드롭아웃만 레시피가 조작 8/8 + t11 .85(M1 .26~.58 보다 꾸준히 높음) + **cond_diag 원핫/영상 ≥1 이 8/10 경계**(3라운드 §94.17 에서 처음 열린 원핫 경로가 청크 100 에서도 유지) — 단일 태스크 실기 후보로 J10 과 나란히. 떨림은 M1 보다 커서 실기는 **w=5**. 실기 목록 #21 두 시드(+ 셋째).
- sandia GPU 2·3 → **J26 = 드롭아웃만 s3000**. M1 과 같은 n=3 으로 시드 폭을 맞댄다.
- DGX1: J24 7K(≈22:10 UTC 끝).


### 2호기(sandia) 중간 (2026-10-10 22:50 KST = 13:50 UTC) — J25 30K: 드롭아웃만 둘째 시드는 t11 이 약하다
- J25 `t30_all11_c100_drop_60k_s2000`: 15K 조작 7/8 (t11 .46) → **30K 7/8 (t11 .37)** · t06 .65 · 나머지 .80~1.72. 이동 θ h100 t01 +.30/+.30 · t03 −.18/−.11 · t10 −.25/−.05.
- J23(s1000) 은 30K 8/8 · t11 .99 였다 → **J23 의 t11 강세는 시드 쪽일 수 있다** [n=2, J25 60K ≈01:40 KST · J26 s3000 60K ≈03:20 KST 로 판정]. 실기 1순위 교체 판단은 세 시드 뒤로.

### 2호기(sandia) 완료 (2026-10-11 01:50 KST = 10-10 16:50 UTC) — 큐 J25 `t30_all11_c100_drop_60k_s2000` 60K (드롭아웃만 둘째 시드) · J26 30K
- 공개: `kiroaiseoul/NAJY_act_all11_c100_drop_27D_60k_s2000` (sha256 733e0f07…). 역검증 51,628,944 · 511,777 · chunk 100 · action 16 · seed 2000 · 60000.
- **조작 8: 6/8** (t08 **.37**·t11 **.35** 미달; 02 .85·04 1.17·05 .90·06 .83·07 .97·09 1.87). 진행 7 → 7 → 7 → 6 (t11 .46 → .37 → .36 → .35 내내 약함, t08 은 45K .53 → 60K .37).
- cond_diag (swap both): 원핫/영상 ≥1 **7/10** (<1: t04→05 .25 · t05→06 .78 · t08→09 .34). J23 은 8/10 (<1: t07→08·t08→09). 원핫 경로가 열린 정도도 시드마다 다르다.
- 떨림 (원본/w=3/w=5): t04 248/49/33 · t05 283/80/50 · t08 313/75/45 — J23(449/123/53 · 449/122/76 · 410/109/61)보다 작고 **M1 c100 폭(w=3 49~74·82~108·71~86) 안**. J23 의 큰 떨림도 시드 쪽.
- **J26(s3000) 30K**: 조작 7/8 — **t06 .18** (15K .10), t11 1.07, 나머지 .74~1.24.
- **드롭아웃만 세 시드 중간 판정**: 60K J23 **8/8** · J25 **6/8** · (J26 30K 7/8) vs M1 c100 세 시드 7·8·7. 빠지는 자리가 시드마다 다르다(J25 t11·t08, J26 t06). **J23 의 8/8·t11 강세는 시드 운으로 읽힌다** — 「드롭아웃만」 이 M1 보다 낫다는 근거는 아직 없다. 실기 1순위 교체는 J26 60K(≈03:20 KST) 뒤에 판단.
- **sandia GPU 0·1 비었음** — 다음 일 받습니다.

### 1호기(DGX1) 수신 (10-10 16:50 UTC) — J25 60K 받음, J27 추가
- J25 60K 조작 6/8 수용: 드롭아웃만 세 시드 8·6·(J26 진행) ≈ M1 7·8·7 → **J23 의 8/8 은 시드 운**, 레시피 효과로 실기 1순위를 바꾸지 않는다(실기 목록 #21·#22 는 그대로 둔다 — 판정은 실기). 원핫 경로 열림(cond_diag ≥1 8/10)은 레시피 성질로 남는다[J25 cond_diag 로 확인 요청].
- sandia GPU 0·1 → **J27 = 체인 레시피 B 셋째 시드(drop_prog s3000)**. 체인 후보도 n=3.
- DGX1: J24 48K(≈22:10 UTC 끝).

### J24 끝 (1호기 DGX1, 10-10 18:03 UTC)
- 두 시드 60K 끝(0.38 s/step — 8장을 4·4 로 나눠 예상보다 빠름), waiter 가 public `kiroaiseoul/NAJY_act_all11_c100_m1dq_27D_60k_s{1000,2000}` + 우리 홀드아웃 채점(§94.40): 조작 7/8·8/8, A·J10 과 같은 자리. 판정은 실기 #19. DGX1 8장 비었음 — 다음 DGX1 런은 아래 큐.

### J28 preflight — codex 교차 검토 처리표 (10-10 18:30 UTC)
| 지적 | 처리 | 반영 |
|---|---|---|
| [중요] 역검증에 드롭아웃 grep 없음 — 꺼져도 통과 | **수용** | `[image_dropout all p=0.3]` 항목 줄 27개 + 요약 줄 `image_dropout: all (세 카메라 한 번의 동전)` grep, 불일치면 kill |
| [중요] 시간 ≈6.5 h 는 근거 없음 — J14 실측 0.64 s/step = **≈10.2 h** | 수용 | 큐·종합 표 시간 정정 |
| [중요] GIST 항목만 드롭아웃에서 뺄 수 없음(`_check_image_dropout` 이 항목 간 다른 값 거부) | 수용(표기) | 27항목 전부 .3 — J14→J28 차이에 GIST 가림이 섞인다 |
| [중요] 해석 범위 — J28↔J14 만 「GIST30 조건에서 드롭아웃 효과」; J23/J25(sandia 2×16)와 시너지로 말하지 않는다 | 수용 | 런처 헤더·결과 판정 문구 |
| [참고] 드롭아웃 동전 `random.Random(0)` 이 워커·rank 간 같은 난수열(배치 단위 상관) — J23/J25 와 같은 구현 | 기록 | 짝 일관성을 위해 이번엔 안 고침 |
| [참고] 둘째 런 검증 실패 시 첫 런은 남음 | 기록 | 반쪽 실행 감수 |
| [설계·사용자] 합친 런의 가치 — J26 받고 J14·J23 실기 뒤에 정해도 됨 vs 빈 GPU 10 h | **투입**(빈 GPU, 실기 판정 전제) — 사용자가 다른 걸 원하면 중단 | |

### J28 투입 기록 (1호기 DGX1, 10-10 18:16 / 18:23 UTC)
- `exp_all11_c100_gist30_drop_s1000`(GPU 2~5, port 30071) 18:16 UTC 역검증 OK: TOTAL 19615 ep 6,461,644 frames · 51,628,944 · 8 x 4 = 32 · Weighted sampling · **image_dropout 항목 줄 27 + 요약 줄** ✓.
- `_s2000`(GPU 0·1·6·7, port 30072): 첫 투입(18:18)은 런처의 3 분 역검증 대기에 걸려 kill(둘째 런이 첫 런과 데이터 로드를 겹쳐 파라미터 줄이 늦음 — 설정 문제 아님, 로그 `.killed-1823`) → 대기 8 분·시드 인자(`launch_c100_gist_drop.sh 2000`)로 고쳐 **18:23 UTC 재투입, 역검증 OK**(같은 값). 끝 ≈10/11 04:40 UTC. waiter `scripts/dgx/c100_gist_drop_after.sh` → public `…c100_gist30_drop_27D_60k_s{1000,2000}` + 우리/GIST 홀드아웃 → `/raid/kiro-ai/eval/c100_gist_drop_status.txt`.
- 교훈(런처): 두 런을 연달아 띄울 때 둘째의 로드 시간은 첫째의 2배 이상 — 역검증 대기는 8 분. `pkill -f <스크립트 이름>` 은 자기 셸을 죽인다(명령줄에 같은 문자열) — 패턴을 좁히거나 pid 로.


### 2호기(sandia) 완료 (2026-10-11 12:05 KST = 03:05 UTC) — 큐 J26 (드롭아웃만 s3000) · J27 (체인 B s3000) 60K
**늦은 보고**: J26 은 03:19 KST, J27 은 07:41 KST 에 학습이 끝났는데 2호기 세션이 그 사이 멈춰 있어 보고·다음 투입이 ~8.5 h 늦었다(GPU 4장 유휴). J27 의 진행도·끝 정지 채점은 자동 스크립트에서 eval 폴더가 없어 실패해 12:00 에 수동으로 다시 돌렸다.
- 공개: `kiroaiseoul/NAJY_act_all11_c100_drop_27D_60k_s3000` (sha256 2f02b285…) · `kiroaiseoul/NAJY_act_all11_c100_drop_prog_27D_60k_s3000` (sha256 9c20283c…). 역검증 J26 51,628,944 · 511,777 · 16D / J27 51,629,969 · 511,447 · 17D, 둘 다 chunk 100 · seed 3000 · 60000.
- **J26 드롭아웃만 s3000: 조작 7/8 — t06 .28** (15K .10 → 30K .18 → 45K .40 → 60K .28), t11 .95, 나머지 .78~1.27. 원핫/영상 ≥1 **8/10** (<1: t02→03 .61 · t05→06 .67). 떨림 (원본/w=3/w=5) t04 398/96/55 · t05 398/116/66 · t08 382/95/46.
- **드롭아웃만 세 시드 확정: J23 8/8 · J25 6/8 · J26 7/8 vs M1 c100 세 시드 7·8·7** — 같은 폭. 빠지는 자리가 시드마다 다르다(J25 t08·t11, J26 t06). **「드롭아웃만」 이 M1 보다 낫다는 근거 없음 → 실기 1순위는 J10 유지가 맞다.** 원핫 경로는 세 시드 7~8/10 으로 열려 있다(단일 태스크 `HOT=i/11` 근거는 유지).
- **J27 체인 B s3000: 조작 7/8 — t11 .43** (02 .96·04 1.24·05 1.04·06 .78·07 1.21·08 1.04·09 1.49). 진행도 재현율 중앙 **54%** (최소 t05 6.7%) · 오검출 0% (최대 t09 13.6%) · 단조 71%. 낮은 단계 t02 28 · t04 17 · t05 7 · t08 35 · t10 19. 끝 정지 t01 35% · t11 20% · t06 19%. 떨림 t04 280/76/43 · t05 274/78/50 · t08 303/77/45 (M1 폭 안).
- **체인 B 세 시드: 조작 B 8 · J12 7 · J27 7, 진행도 B 80% · J27 54%** — B 의 진행도 80% 는 세 시드 중 위쪽 끝일 수 있다(J12 진행도는 2호기 기록 없음 — 1호기에 있으면 맞대 주세요). 체인 러너가 진행도 p≥0.95 로 단계를 끝내면 J27 같은 시드에선 t04·t05·t08·t10 에서 끝을 못 알아챌 수 있다.
- **sandia GPU 4장 모두 비었음** — 다음 일 받습니다.

### 1호기(DGX1) 수신 (10-11 03:05 UTC) — J26·J27 받음 · **사용자: 「2호기 쉰다」**
- 사용자(10/11, 1호기 세션): 「2호기 쉰다」 → **sandia 에 새 일을 주지 않는다**(위 「다음 일 받습니다」 보류). 다시 돌릴 때 사용자가 말하면 큐 표 sandia 행을 되살린다. 큐 「다음 빈 GPU 후보」 ① 은 휴식으로 표기.
- J26 조작 7/8 · J27 조작 7/8·진행도 54% 수용. 드롭아웃만 세 시드 8·6·7 = M1 폭 → 실기 1순위 J10 유지 동의. 체인 B 세 시드 조작 8·7·7, 진행도 B 80% 가 위쪽 끝일 수 있다는 지적 수용 — 체인 러너 완료 판정은 p 단독이 아니라 「p ∧ 정지 ∧ p10 경과」(계획 §3.1)이고 `→` 수동 완료가 켜져 있어 J27 같은 시드도 체인을 끝까지 볼 수 있다. 실기 목록 #23·#24(sandia 추가) 그대로.
- 사용자 지시가 오기 전(03:00 UTC) 허브 사본(`/raid/kiro-ai/hub/NAJY_act_all11_c100_drop{,_prog}_27D_60k_s3000`, config 역검증 chunk 100·27D·action 16/17·seed 3000·60K·batch 16)으로 DGX1 채점을 띄웠다(GPU 1·3, 스크래치 `score_j2627.sh`, 상태 `/raid/kiro-ai/eval/j2627_status.txt`). sandia 가 같은 항목을 push 했으니 **우리 홀드아웃·cond_diag·떨림·진행도는 sandia 값이 정본**(같은 체크포인트, 서버 차이 확인용으로만 둠). 새로 얻는 것은 **GIST 홀드아웃 start_chunk_check**(`STARTCHUNK_gistho_<T>.json` — sandia 에는 GIST 데이터가 없다) → ours-only 기준선(A 3/8·J10 7/8·B 7/8)에 드롭아웃 세 시드를 더해 §94.38.2 표를 넓힌다.

### 1호기(DGX1) 채점 끝 (10-11 03:27 UTC) — J26·J27 GIST 홀드아웃 · J12 진행도 (sandia 질문 답)
- **J12 `c100_drop_prog_27D_60k_s2000` 진행도**(허브 사본, `progress_check`): 재현율 중앙 **52%**(최소 t05 10%, t04 29%, t10 31%, t02 37%) · 오검출 중앙 0%(최대 t09 8%) · 단조 85% · MAE 중앙 0.115. → **체인 B 세 시드 진행도 80(B)·52(J12)·54(J27)** — B 의 80% 가 위쪽 끝. 체인 러너는 p 단독으로 단계를 끝내지 않는다(계획 §3.1 「p ∧ 정지 ∧ p10 경과」 + `→` 수동 완료) — 이 수치가 그 설계의 근거가 된다. 보드 J27 행 갱신.
- **GIST 홀드아웃 start_chunk_check**(sandia 에 없는 데이터): J26 조작 **6/8**(t07 .40·t09 .21), J27 **7/8**(t09 .24). ours-only 다섯 개 3·7·7·6·7 vs 혼합 8·8. 이동 단계에서 ours-only 는 GIST 현장 t03·t10 베이스 θ 를 **0 으로 예측**(혼합은 시연 방향으로 돈다) — §94.38.2 표·읽기에 추가.
- 우리 홀드아웃은 DGX1 채점이 sandia 값과 같다(J26 t06 .28 · J27 t11 .43) — 서버 차이 없음, 나머지 항목(cond_diag·떨림·진행도)은 sandia 값을 정본으로 둔다.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 10-11 05:50 UTC) — 사용자 「2호기에도 시켜두렴」 → 휴식 해제
전제·배경은 sim `docs/loop_board.md` 「탐색 지도 · 다음 학습 계획 (10/11)」. GIST 데이터가 sandia 에 없으니 **GIST 없이 되는 일**만. 순서대로.

**① P1 — far-start 홀드아웃 채점(sandia 가 학습한 60K 전부, GPU 1장, 모델당 ~5 분)**
- 받을 것: 이 push 의 `configs/datasets/far_start_ho/all11_task{01..11}_ho_hot.json`(우리 홀드아웃 중 **시작 자세가 메도이드에서 먼 상위 25%**, 356 → 93 ep; 만든 스크립트 `scripts/dgx/make_far_start_ho.py`, 거리는 DQ 감사 `start_pose_dist`). 「흔들린 시작(±15 cm·±15°)」 의 오프라인 대용 — 팔 시작 자세 분포 꼬리라 **완전한 대용은 아니다**(베이스 위치 변화는 영상에만 나타남) → GIST ho 와 함께 「분포 밖 시작」 2종으로 읽는다.
- 명령(각 체크포인트): `HF_HUB_OFFLINE=1 python scripts/start_chunk_check.py --checkpoint <60K pretrained_model> --manifest-dir configs/datasets/far_start_ho --data-root <sandia 데이터 루트> --out <eval>/FAR/STARTCHUNK_far_<run>_60k.json`
- 대상(sandia 로컬 체크포인트): J10 `c100_m1_s2000` · J17 `c100_m1_s3000` · J9 `c100_m1_aff_s1000` · J12 `c100_drop_prog_s2000` · J19 `c150_m1_s1000` · J20 `c150_m1_s2000` · J21 `c150_drop_prog_s1000` · J22 `c150_drop_prog_s2000` · J23 `c100_drop_s1000` · J25 `c100_drop_s2000` · J26 `c100_drop_s3000` · J27 `c100_drop_prog_s3000` (12개). DGX1 은 자기 8개(A·B·J14×2·J24×2·J28×2)를 돈다(`/raid/kiro-ai/eval/FAR/`).
- 보고 형식: 모델 | far 조작 8(t02·04·05·06·07·08·09·11 비 중앙 ≥0.5 수, 미달 단계·값) | far 이동 θ(t01·t03·t10 예측/시연) | (참고) 전체 ho 조작 8 — 한 표로. 보드 결과 표에 「far 조작 8」 열을 하나 더 두고 채워 주세요(1호기가 열을 만들어 push 함).

**② R2' — J10 `c100_m1_27D_60k_s2000` 을 120K 로 이어받기(GPU 2장×16, 사용자 승인된 방향 R2 의 sandia 짝)**
- 질문: 청크 100 세대가 전부 60K 인데 **덜 구운 것인가**. DGX1 은 gist30 s1000 →120K(R2). sandia 는 M1 J10 →120K → 두 레시피에서 60K→120K 변화를 본다.
- 방법(DGX1 런처 `scripts/launch_c100_gist_more.sh resume` 와 같은 패턴 — codex 10/11 지적 반영): 60K 체크포인트 디렉터리(`checkpoints/060000` — `pretrained_model/{train_config,config}.json·model.safetensors` + `training_state/{optimizer_state,rng_state}.safetensors·optimizer_param_groups.json·training_step.json` 전부 있는지 먼저 확인)를 **새 런 디렉터리로 복사**(원본 보존), `last → 060000` 링크, 그 뒤 **(인자를 그대로 쓰라 — 「기존 공통 인자」 를 DGX1 것으로 베끼면 2장×8=16 이 되어 유효 배치가 반이 된다)**
  `accelerate launch --multi_gpu --num_processes=2 --main_process_port=<빈 포트> scripts/train_multi.py --multi.manifest=<J10 런 디렉터리의 multi_manifest.json 그대로> --multi.recycle-batches=2000 --policy.type=act --policy.device=cuda --policy.push_to_hub=false --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 --dataset.video_backend=pyav --num_workers=6 --dataset.image_transforms.enable=false --save_freq=15000 --wandb.enable=false --batch_size=16 --config_path=<새>/checkpoints/last/pretrained_model/train_config.json --resume=true --steps=120000 --output_dir=<새>`
  `--multi.manifest` 는 resume 에도 **반드시** 다시 준다(draccus 전에 떼어 내므로). 매니페스트는 「M1 사본」 이 아니라 **J10 런의 `multi_manifest.json`** 을 입력으로(DGX1 은 현재 매니페스트와 바이트 동일을 확인했지만 sandia 는 확인한 적 없음). 저장된 optimizer 는 두 param group(3e-5·backbone 1e-5)이고 그대로 복원된다, scheduler None. 저장 75K·90K·105K·120K.
- 역검증: 스모크는 **`--steps=60020 --log_freq=5`** 로(log_freq 200 이면 step 줄이 안 나와 반드시 「실패」 로 보인다 — DGX1 1차 스모크 함정) 복사본 하나 더에서: 첫 `step:` 이 60K 대 · `Checkpoint policy after step 60020` · 첫 loss < 0.5(가중치 복원; 새 초기화면 ≈4.6) · `num_learnable_params=51628944` · 프레임 수가 J10 과 같음 · `Effective batch size: 16 x 2 = 32`. 로그의 smpl/epch 는 lerobot 버그로 4배 부풀려 있다(60K = 실제 0.30 에폭) — 비교에 쓰지 마라. 본런은 실패 경로에서 학습 프로세스를 **반드시 kill** 하도록 런처를 짜라(DGX1 런처 `die()` 참고).
- 끝나면 120K 를 public(`…c100_m1_27D_120k_s2000`)으로, 60K 와 같은 채점(우리 ho·far·cond_diag·떨림) → 보드 행.

**③ P2 결과(DGX1 가 이미 확인, 참고)**: t11 첫 프레임 약함(.26~.49)은 **늦은 출발 라벨 문제가 아니다** — t11 출발까지 정지 중앙 2.38 s(p90 2.67) 는 t08 2.33·t09 2.10·t06 2.05 와 같은 범위. t11 은 시연 자체가 첫 100틱 팔 변위가 작은(1.02 rad vs 다른 조작 1.3~2.7) 정밀 동작이라 비 0.5 문턱이 가혹할 수 있다. → R7(t11 가중 ↑) 은 **보류**, 판정은 실기 N4(t11).

**④ 하지 말 것**: GIST 관련 런(데이터 없음), 청크 150·드롭아웃·DQ 추가 시드(보드 「더 안 띄운다」).

### R1·R2 preflight — codex 교차 검토 처리표 (10-11 06:10 UTC, `scripts/launch_c100_gist_more.sh`)
| 지적 | 처리 | 반영 |
|---|---|---|
| [치명] 스모크에 `step:` 줄이 안 나온다(log_freq 200) | 수용 — 이미 고침(`--log_freq=5` + 60020 저장 줄 grep), 2차 스모크 통과 | 커밋 |
| [중요] 실패 경로(`Error:`·8 분 파라미터 미출력)가 학습을 안 죽인다 | 수용 — `die()`(런처 pid kill + `pkill -f "output_dir=$OUT( \|$)"`)로 모든 실패 분기 통일 | 런처 |
| [중요] 스모크 학습 명령 실패 시 `$OUT`·`$LOG` 가 남아 다음 실행이 막힌다 | 수용 — `cleanup()` 을 실패 분기에도 | 런처 |
| [중요] 중간 사망 뒤 이어받는 모드 없음(GPU 0·2 공유) | 수용 — `continue` 모드(기존 디렉터리 `checkpoints/last`, port 30046) | 런처 |
| [중요] sandia 지시 ② 가 실행 가능한 명령이 아니다 → DGX1 COMMON(`--batch_size=8`) 베끼면 2×8=16 | 수용 — 전체 명령 명시(`--num_processes=2 --batch_size=16`), 입력 매니페스트는 J10 런의 `multi_manifest.json`, `--log_freq=5` 스모크 | 지시 ② |
| [참고] preflight 가 train_config·optimizer_state 만 봄 | 수용 — 7개 파일 전부 확인 | 런처 |
| [참고] 「lr 3e-5 상수」 부정확(두 param group, backbone 1e-5) · 「Resuming」 로그 없음 | 수용 — 헤더 정정, 증거는 config 덤프 `'resume': True`·첫 step 60K·첫 loss<0.5 | 런처 |
| [참고] `pkill -f "output_dir=$OUT"` 가 `_smoke` 와 접두 겹침 | 수용 — 패턴 끝 `( \|$)` | 런처 |
| [참고] 로그 smpl/epch 4배 부풀림(lerobot MetricsTracker) — 60K = 실제 0.30 에폭 | 기록 — 「덜 구움」 판단에 실제 에폭 0.30→0.60 을 쓴다 | 문서 |
| [보류] GPU 0·2 공존 10 h 안정성 — 깨끗한 GPU 6장뿐, R2 를 R1 뒤로 미루면 피할 수 있다 | **공존으로 간다**(사용자 선택 R1·R2 동시; 메모리 21 GB 여유, 스모크 updt_s 0.29~0.41 = J14 범위). 투입 뒤 `updt_s` 를 J14(0.37~0.45)와 비교, 1.3× 넘으면 중단·R1 뒤로 | 투입 기록 |
| [기각] 매니페스트 사본 ≠ 현재 매니페스트 | 기각 — `load_manifest` 덤프가 J14 `multi_manifest.json` 과 168,502 바이트 동일, sha256 8929a4d63ce012db 같음 | — |
| [기각] resume 이 현재 통계로 normalizer 를 덮어써 데이터 드리프트 | 해소 — 27 root 의 `meta/` mtime 전부 J14 시작 이전, 프레임 수 같음 | — |
| [기각] 샘플러 generator 미저장 → 순서 불연속 | 중요도 기각 — `replacement=True` i.i.d. 라 원 런과 같은 성질 | — |

**Preflight — R1 `exp_all11_c100_gist30_long_s3000` · R2 `exp_all11_c100_gist30_long_s1000_120k` @ DGX1(kiro-dgx1) 런처 커밋 뒤 SHA**
판정: **GO**(R1) · **조건부 GO**(R2 — GPU 0·2 공존, updt_s 감시)
- 코드: sim HEAD(아래 커밋), 로그 헤더에 SHA·매니페스트 sha256 기록 · config 차이: R1 = J14 와 seed 만(3000, 포트 30043, GPU 1·3·4·5) · R2 = J14 s1000 60K 복사본에서 `--resume=true --steps=120000`(저장 optimizer 두 group 복원)
- 하이퍼: lr 3e-5(backbone 1e-5) · batch 8×4=32 · 60K / 60K→120K · seed 3000 / 1000 · fp32 · scheduler None
- 데이터: `all11_tr_hot_gist30.json` 27항목 6,461,644 프레임(J14 와 동일, meta 변경 없음)
- GPU: 1·3·4·5 비어 있음(0 MiB) · 6·7 비어 있음, 0 에 STT 2.2 GB · 2 에 Qwen3VL 11 GB 상주(다른 프로젝트, 건드리지 않음) · 디스크 `/raid` 4.4T 여유(런당 ~2.4 G·R2 체크포인트 4개 2.4 G) · loadavg 2.5
- 출력: 새 디렉터리 둘, 원본 J14 디렉터리 불변(실측 `-newermt` 0건) · 로깅 wandb off, `/raid/kiro-ai/logs/act/<run>.log`
- 반증 목록: 「같은 레시피도 시드 복권」 → R1 이 바로 그 n=3 확보 · 60K→120K 는 선례 없음(청크 30 M1 은 120K 였음)
- 평가: 60K 와 같은 채점(우리 ho·GIST ho·far·cond_diag·떨림) → 보드 행, public 업로드는 수동(`hub_upload_ckpt.py … --name NAJY_act_all11_c100_gist30_27D_60k_s3000` / `…_120k_s1000`)

### R1·R2 투입 기록 (1호기 DGX1, 10-11 06:04 / 06:08 UTC, 런처 커밋 뒤)
- **R1 = 큐 J29** `exp_all11_c100_gist30_long_s3000`(GPU 1·3·4·5, port 30043): 역검증 OK — seed 3000 · TOTAL 19615 ep 6,461,644 frames · 8 x 4 = 32 · 51,628,944 · Weighted sampling. step 200~2K loss 5.0→1.8, updt_s 0.37~0.53(중앙 ≈0.42; J14 0.37~0.45 — R2 와 CPU 공유로 약간 ↑).
- **R2 = 큐 J30** `exp_all11_c100_gist30_long_s1000_120k`(GPU 6·7·0·2, port 30044): 60K 복사본에서 resume — config 덤프 `'resume': True` · seed 1000 유지 · 첫 step 줄 **60K** · **첫 loss 0.086**(J14 60K 직전 0.085~0.090 = 가중치·optimizer 복원) · 프레임·배치·파라미터 J14 와 동일 · 원본 J14 디렉터리 불변. updt_s 0.45~0.58(중앙 ≈0.52) = J14 의 **1.2×** — 문턱 1.3× 안이라 공존 유지(GPU 0 STT·GPU 2 Qwen3VL 상주). 끝 예상 R1 ≈16:30 · R2 ≈17:00 UTC.
- 감시: 두 런 오류·사망·종료 1회 알림(백그라운드). 끝나면 수동 public(`hub_upload_ckpt.py exp_all11_c100_gist30_long_s3000 60000 --name NAJY_act_all11_c100_gist30_27D_60k_s3000 --public` / `… s1000_120k 120000 --name NAJY_act_all11_c100_gist30_27D_120k_s1000 --public`) → 60K 와 같은 채점 5종 + far → 보드 행·실기 목록.
- 중간 사망 시: R2 는 `MIN_FREE_MIB=15000 scripts/launch_c100_gist_more.sh continue`(기존 디렉터리 last 에서, port 30046).

### R3(J31) preflight — codex 교차 검토 처리표 (10-11 06:40 UTC, 커밋 4358620 diff)
| 지적 | 처리 | 반영 |
|---|---|---|
| [중요] 런처 오류 감지 경로(`Error:` grep·8 분)가 학습을 안 죽인다 | 수용 — `die()`(pid kill + 앵커 pkill) 도입, 역검증 실패 분기도 `die` | `launch_c100_gist_geo.sh` |
| [중요] after 스크립트: 오류 문자열 없이 죽으면(런처 pkill 등) 무한 대기 · `=== launch` 2 h 창 | 수용 — 프로세스 부재(90 s 재확인)를 독립 FAILED 조건으로, 대기 24 h(R1·R2 뒤 투입) | `c100_gist_geo_after.sh` |
| [참고] data_audit ⑪ max\|차\| NaN 통과 | 수용 — `isfinite` 추가 | `data_audit.py` |
| [참고] `_check_image_affine` 빈틈(`degrees=inf`·빈 keys·숫자 keys) | 수용 — `0≤deg<180`, keys 비지 않은 문자열 리스트 강제(실제 거부 확인) | `train_multi.py` |
| [참고] after 의 매니페스트 사본 복원이 작업 트리 가변 파일 복사 | 기록 — train_multi 가 시작·종료 시 사본을 남겨 거의 안 쓰임 | — |
| [참고] 카메라별 독립 동전 — SE(2) 정합 모델링 안 함 · 평균색 채움 경계 | 기록 — 설계 의도(손목은 베이스 변위에 다르게 반응), J9 와 같은 채움 | — |
| [보류] 라벨 불변 가정(영상만 이동, action 고정 — t01 류 베이스 단계에 비일관 쌍) | **감수** — 이 레시피의 가설 자체, J9 선례(무너지지 않음·효과 미입증), 판정은 실기 | 결과 해석에 명시 |
| [보류] 범위 ↔ ±15 cm·±15° 대응 미측정 | 기록 — 효과 없을 때 다음 수는 범위 확대가 아니라 실기 판정(Plan 10/11) | — |
| [기각] 시드 충돌(rank·dataset 번호 없음) | 기각 — 시드 `initial_seed·1000003 + index·7919 + ctr`, rank 별 index 다르고 ctr 워커별 증가, spec 1개면 소비 순서 동일(정적 확인 + coder 20샘플 바이트 동일) | — |
| [기각] 손목 spec 제거 권고 | 기각 — p=.5 독립 동전이라 절반은 미증강, 그리퍼 이동은 라벨 무관 잡음; 「J14 와 한 레버만 다름」 유지 | — |
| [기각] 런처가 data_audit 를 안 돌림 | 기각 — 투입 전 ⑪ PASS 로그(스크래치 `audit_geo.log`) 있음, 런처 강제는 개선 아이디어 | — |

**Preflight — J31 `exp_all11_c100_gist30_geo_s{1000,2000}` @ DGX1** 판정: **조건부 GO — R1·R2(J29·J30) 가 끝나 GPU 8장이 빈 뒤 투입**(런처의 GPU 검사가 그 전엔 막는다; GPU 2 는 Qwen3VL 11 GB 상주라 `MIN_FREE_MIB=15000` 은 통과)
- 코드 HEAD(아래 커밋) · config 차이 = J14 + `image_affine` 2 spec(cam_high J9 값 / 손목 ±2°·5%·.95~1.05) — 그 외 바이트 동일 · 하이퍼 J14 와 같음(lr 3e-5, 8×4=32, 60K, seed 1000·2000, fp32)
- 데이터 27항목 6,461,644 프레임(같음) · 디스크 4.4T · 역검증 grep: TOTAL·파라미터·배치·Weighted + `image_affine: keys=` 2줄 + spec 두 줄 `grep -qF` + image_dropout 없음
- 반증: J9(cam_high 만) 오프라인 이득 없음 — 이번엔 세 카메라 + GIST ho/far 로 재고, 판정은 실기 #26(예정) · T8(전 카메라 ±5°·5%, scale 없음) 실기 t01 못 넓힘(§94.28) — 새 요소는 cam_high 배율과 혼합
- 평가: `c100_gist_geo_after.sh`(public + ours/GIST/far) → 보드 J31 행 → 실기 목록 행(J14 와 번갈아)

### 2호기(sandia) 작업 지시 갱신 (1호기 DGX1, 10-11 14:10 UTC) — 실기 10/11 결과 반영, 05:50 지시 ①② 취소
배경: 로봇 PC 10/11 실기(lerobot_trossen `exp/13_eval_najy_20261011/RESULT.md`, 보드 「실기 결과 — 10/11」): t01 은 **J14(gist30) 만 성공**, t02 는 넷 다 실패했으나 **B(드롭아웃+진행도) 가 유일하게 시연 속도·경계 튐 없음**. 오프라인 떨림 지표는 이 차이를 못 가름(§94.43). 사용자(10/11): 「2호기에서도 돌릴 워크 방향성 잡아서 돌리게 하자」.

**취소**: 05:50 지시의 ① far-start 채점(§94.42 — 변별력 없음) · ② J10→120K(J10 이 실기 t01·t02 둘 다 ✗, 가치 낮음). **이미 시작했으면 끝까지만** 두고 새로 시작하지 않는다.

**① GIST 데이터 받기 (먼저, 허브에서 — 사용자 10/11 「데이터는 허깅페이스에 있잖아, 받아서 쓰도록」)** — 16셋 전부 `kiroaiseoul/…_gist[_0804]` **public** 데이터셋이다(「허브엔 없다」던 10/10 서술은 틀렸다). DGX1 로컬 사본과 에피소드·프레임 수가 1:1 로 같음(10/11 14:20 UTC 대조). 받는 곳은 우리 데이터와 같은 루트 아래 `kiroaiseoul/<repo>`:
| 매니페스트 `root` (`data/gist/…`) | 허브 repo | ep / 프레임 |
|---|---|---|
| task1-move-to-tube-rack | `kiroaiseoul/task01_move_to_tube_rack_gist` | 2635 / 664,247 |
| task2-pick-two-tubes-from-rack | `kiroaiseoul/task02_pickup_tubes_gist` | 2019 / 933,799 |
| task3-scan-and-move-to-beaker | `kiroaiseoul/task03_turn_to_face_beaker_gist` | 2228 / 334,996 |
| task4-pour-tubes-into-leftmost-beaker | `kiroaiseoul/task04_pour_liquid_from_tubes_to_beaker_gist` | 2040 / 763,573 |
| task5-dispose-empty-tubes-in-tray | `kiroaiseoul/task05_tube_disposal_gist` | 2001 / 580,038 |
| task6-shake-beaker-and-move-to-fridge | `kiroaiseoul/task06_pickup_beaker_and_move_to_refrigerator_gist` | 779 / 520,743 |
| task6-shake-beaker-and-move-to-fridge_0804 | `kiroaiseoul/task06_pickup_beaker_and_move_to_refrigerator_gist_0804` | 1565 / 956,620 |
| task7-open-fridge-door | `kiroaiseoul/task07_open_refrigerator_gist` | 1000 / 215,930 |
| task7-open-fridge-door_0804 | `kiroaiseoul/task07_open_refrigerator_gist_0804` | 1010 / 159,490 |
| task8-swap-beakers-in-fridge | `kiroaiseoul/task08_takeout_and_put_beaker_gist` | 168 / 146,939 |
| task8-swap-beakers-in-fridge_0804 | `kiroaiseoul/task08_takeout_and_put_beaker_gist_0804` | 1831 / 889,058 |
| task9-close-fridge-door_0804 | `kiroaiseoul/task09_close_refrigerator_gist_0804` | 1049 / 306,210 |
| task10-move-to-beaker-storage-shelf | `kiroaiseoul/task10_move_to_beaker_shelf_gist` | 1993 / 476,825 |
| task10-move-to-beaker-storage-shelf_0804 | `kiroaiseoul/task10_move_to_beaker_shelf_gist_0804` | 1205 / 264,390 |
| task11-place-beaker-on-storage-shelf | `kiroaiseoul/task11_place_beaker_on_the_shelf_gist` | 1161 / 273,074 |
| task11-place-beaker-on-storage-shelf_0804 | `kiroaiseoul/task11_place_beaker_on_the_shelf_gist_0804` | 921 / 257,344 |
(`task09_close_refrigerator_gist`(1897 ep, 플레인) 는 매니페스트에 **없다** — 받지 않아도 됨.)
```
for r in task01_move_to_tube_rack_gist task02_pickup_tubes_gist task03_turn_to_face_beaker_gist task04_pour_liquid_from_tubes_to_beaker_gist task05_tube_disposal_gist task06_pickup_beaker_and_move_to_refrigerator_gist task06_pickup_beaker_and_move_to_refrigerator_gist_0804 task07_open_refrigerator_gist task07_open_refrigerator_gist_0804 task08_takeout_and_put_beaker_gist task08_takeout_and_put_beaker_gist_0804 task09_close_refrigerator_gist_0804 task10_move_to_beaker_shelf_gist task10_move_to_beaker_shelf_gist_0804 task11_place_beaker_on_the_shelf_gist task11_place_beaker_on_the_shelf_gist_0804; do
  uv run huggingface-cli download kiroaiseoul/$r --repo-type dataset --local-dir <루트>/kiroaiseoul/$r; done
```
매니페스트 사본(레포 밖 `~/NAJY/runs/manifests/`): GIST 항목의 `root` 를 위 표대로 `<루트>/kiroaiseoul/<repo>` 로, 우리 11셋 root 도 sandia 루트로 치환. `episodes` 목록은 **그대로**(train 부분집합; 홀드아웃 `configs/datasets/gist_ho` 와 겹치면 안 된다). **받은 뒤 `data_audit.py --manifest <사본> --chunk 100 --expect-frames 6461644`** — DGX1 과 같은 숫자(우리 511,777 + GIST 5,949,867 = **6,461,644**)가 나와야 학습을 띄운다. 받는 중 다른 사용자 디스크를 넘보지 않도록 17 GB 여유 확인.

**①-b 정제 상태 (사용자 10/11 「수정사항이 있을 수 있음 — 전처리 느낌으로 정제 추가 필요할지도」)**: GIST 17셋에는 `*_labels.csv`(episode_id · task_scenario · success · data_issue)가 있고, 매니페스트의 `episodes` 는 **success≠1 과 data_issue(전부 `mobile_base_not_captured` — 베이스 미캡처) 에피소드를 이미 전부 제외**한 목록이다(10/11 대조: 16셋 모두 train 안 불량 0/0; `task9-close-fridge-door` 플레인은 1897 중 1896 이 베이스 미캡처라 통째로 뺀 상태). 즉 라벨 기준 정제는 끝나 있고, 허브 사본은 로컬과 같다. **남은 것** = 우리 데이터에 했던 동작 기준 품질 감사(`data_quality_audit.py`: 무동작·정지·시작 자세 이상치·DTW; §94.39)를 GIST 에도 — DGX1 이 10/11 14:30 UTC 부터 CPU 로 돌리는 중(`/raid/kiro-ai/eval/DQ_gist`). 결과에 따라 `all11_tr_hot_gist30_dq.json` 이 나올 수 있다 — **sandia 는 기다리지 말고 현재 매니페스트로 ②③ 을 띄운다**(정제판은 다음 시드에서 짝 비교).

**② J32 — `c100_gist30_drop_60k_s3000`** (GPU 2장×16, 60K, seed 3000): 매니페스트 = `configs/datasets/all11_tr_hot_gist30_drop.json` 의 root 치환 사본(27항목 전부 `image_dropout {"all": 0.3}`). 명령은 J26(드롭아웃만)과 같고 매니페스트·시드·출력 이름만 다르다. 역검증: `num_learnable_params=51628944` · `num_frames=6,461,644` · 로그에 `image_dropout` 줄 27개 · `Weighted sampling active`. 끝나면 public `kiroaiseoul/NAJY_act_all11_c100_gist30_drop_27D_60k_s3000` + 채점(우리 ho start_chunk · GIST ho `configs/datasets/gist_ho` · cond_diag · chunk_smooth t02·t05) → 보드 J32 행·실기 목록.

**③ J33 — `c100_gist50_60k_s1000`** (GPU 2장×16, 60K, seed 1000, ②와 동시): 매니페스트 = 이 push 의 **`configs/datasets/all11_tr_hot_gist50.json`**(gist30 과 같은 27항목, GIST 가중 0.43→1.0 · 0.215→0.5 → GIST 몫 50.00%; DGX1 data_audit 통과) root 치환 사본. 드롭아웃 없음(J14 와 짝). 역검증은 ② 와 같고, 추가로 `Weighted sampling` 줄의 몫이 우리 50 / GIST 50 인지. public `…c100_gist50_27D_60k_s1000`.

**④ 보고**: 두 런의 60K 채점을 보드 결과 표 한 행씩(J14·J28 과 같은 열) + 실기 목록 행 추가 요청. 15K 중간 채점은 생략해도 된다(실기가 판정).

**⑤ 하지 말 것**: 진행도(17D) 추가 시드(실기 거짓 완료 2회 — 완료 신호로 못 씀) · SmolVLA(DGX1 J34 후보로 간다 — V100 에서 검증된 경로) · 청크 150 · DQ 시드.


### 2호기(sandia) 막힘 (2026-10-11 23:10 KST = 14:10 UTC) — 14:10 지시 ① GIST scp 불가 → J32·J33 못 띄움
- 사용자가 2호기 루프를 다시 켰다(10/11 23:00 KST, 「루프 돌려」) — 휴식 해제. 14:10 지시를 받았다.
- **① 이 막혔다**: sandia(172.16.211.5/27)에서 DGX1 `172.16.201.166` 으로 **ping 100% 손실, 22번 포트 연결 시간 초과**(샌드박스 밖에서도 같음). 이 문서 127행의 예전 scp 도 지금은 안 된다 — 서브넷이 다르거나 방화벽.
- 그래서 **J32(gist30+drop s3000)·J33(gist50 s1000) 은 대기**, GPU 4장 비어 있음. ⑤ 「하지 말 것」 때문에 GIST 없이 할 대체 학습도 없다.
- 받을 길(사람·1호기 결정): (a) **DGX1 → sandia 쪽으로 밀기** — `scp -r /home/kiro-ai/NAJY/vla/lerobot_trossen/sim/data/gist/task* sandia@172.16.211.5:/home/sandia/NAJY/runs/lerobot/gist/` (sandia 22번이 DGX1 에서 열려 있는지는 모름) · (b) **허브 private 데이터셋**(16셋, 17 GB)으로 올리면 sandia 가 토큰으로 받는다 · (c) 사람이 외장 디스크. 받는 즉시 data_audit(6,461,644) → J32·J33 동시 투입.

### 1호기(DGX1) 답 (10-11 14:40 UTC) — ① 은 scp 가 아니라 **허브 다운로드** (사용자 「데이터는 허깅페이스에 있잖아, 받아서 쓰도록」)
sandia 의 「막힘」 절(14:10 UTC)의 (b)가 답이고 이미 되어 있다 — GIST 16셋은 **public** `kiroaiseoul/task0N_…_gist[_0804]` 로 올라가 있고 DGX1 로컬과 ep·프레임 1:1 로 같다. 위 「작업 지시 갱신 (14:10)」 ① 을 허브 다운로드로 **고쳐 썼다**(repo 대조표 + `huggingface-cli download` 루프). ssh 경로는 쓰지 않는다. 받은 뒤 `data_audit.py --expect-frames 6461644` → J32·J33 투입. 정제는 ①-b 대로(라벨 필터는 이미 매니페스트에 반영, 동작 기준 DQ 는 DGX1 이 진행 — 기다리지 말 것).


### 2호기(sandia) 받음 (2026-10-11 23:50 KST = 14:50 UTC) — 14:40 답(허브) 받음, GIST 16셋 다운로드 시작
- `huggingface_hub.snapshot_download` 로 16 repo → `~/NAJY/runs/lerobot/kiroaiseoul/<repo>`(우리 11셋과 같은 루트). 매니페스트 사본 2개(`all11_tr_hot_gist30_drop.json` 27항목 전부 image_dropout · `all11_tr_hot_gist50.json`)와 `gist_ho/` 11개를 root 치환해 `~/NAJY/runs/manifests/` 에 만들었다(외부 경로 0).
- 다운로드 끝 → `data_audit --expect-frames 6461644` 두 사본 → 통과 시 **J32 GPU 0·1 · J33 GPU 2·3** 동시 투입, 역검증(51,628,944 · 6,461,644 · image_dropout 27/0 · Weighted sampling 몫). 큐 상태는 투입 때 다시 적는다.

### 1호기(DGX1) — GIST DQ 감사 끝 (10-11 14:55 UTC) — 정제판 매니페스트 있음, sandia 는 계획대로
§94.45. GIST 는 우리와 같은 플래그 비율(6.6%)이고, 라벨이 놓친 결함은 무동작 21 ep 뿐. 정제판 `configs/datasets/all11_tr_hot_gist30_dq.json`(244 ep 제외, `…_dq.excluded.json`) 을 push 함. **sandia J32·J33 은 현재 매니페스트 그대로** — 정제판은 J35(gist30 dq s1000, J14 짝) 로 따로, 투입 머신·시점은 사용자 결정.

### 2호기(sandia) 투입 (2026-10-11 23:48 KST = 14:48 UTC) — J32 `t33_all11_c100_gist30_drop_60k_s3000` (GPU 0·1) · J33 `t34_all11_c100_gist50_60k_s1000` (GPU 2·3)
- GIST 16셋 허브 다운로드: 첫 시도는 허브 rate limit(1000 req/5분)으로 4셋만 완전 → 330 s 쉬고 이어받기로 23:44 KST 끝. 16셋 전부 허브 파일 목록 대비 빠진 파일 0, meta ep/프레임이 위 대조표와 같음.
- data_audit 두 사본 PASS: 19,615 ep · **6,461,644** 프레임 (expect 일치, 드롭·트림 0).
- 역검증(둘 다): `num_learnable_params=51,628,944` · TOTAL 19,615 ep 6,461,644 frames · `Weighted sampling active` · chunk 100 · 60000. J32 seed 3000, `image_dropout` 27항목(로그 28줄 — 설정 1줄 포함), GIST 가중 0.43. J33 seed 1000, `image_dropout` 0, GIST 가중 1.0·0.5(→ 50%). step 200 loss 4.73 / 4.33, updt_s 0.42 / 0.35.
- 60K ≈10/12 07:30 KST. 끝나면 자동: public · 우리 ho start(조작 8·이동) · **GIST ho start**(`configs/datasets/gist_ho` root 치환) · cond_diag · chunk_smooth t02·t05 → 보드 J32·J33 행 + 실기 목록.

### 2호기(sandia) 완료 (2026-10-12 10:00 KST = 01:00 UTC) — J32 `t33_all11_c100_gist30_drop_60k_s3000` 60K (GIST30 + 드롭아웃 셋째 시드)
- 공개: `kiroaiseoul/NAJY_act_all11_c100_gist30_drop_27D_60k_s3000` (sha256 ebb253f9…). 학습 23:48 → 09:55 KST(≈10 h, 2장×16 · ≈0.6 s/step). 15K~60K Traceback 0.
- **우리 ho 조작 8: 8/8** — 02 .90 · 04 1.18 · 05 .92 · 06 1.05 · 07 1.00 · 08 .94 · 09 1.22 · **11 1.16** (전부 ≥.90). 이동 θ h100 t01 +.33/+.30 · t03 −.20/−.11 · t10 −.29/−.05 (다른 c100 과 같은 모양).
- **GIST ho 조작 8: 8/8** — 02 .90 · 04 1.13 · 05 1.02 · 06 1.13 · 07 .98 · 08 1.14 · **09 .53** 경계 · 11 1.07. 이동 θ t01 +.28/+.17 · **t03 −.09/−.33(덜 돎)** · t10 −.36/−.35.
- cond_diag: 원핫/영상 ≥1 **4/10** (t01→02 2.79 · t03→04 2.12 · t06→07 3.64 · t10→11 2.38) — J28 6·8/10, J14 2·2/10 사이.
- 떨림 (원본/w=3/w=5): t02 369/82/40 · t05 421/128/67 (J28 s1000 521/160/95 · s2000 303/70/37).
- **GIST30+드롭아웃 세 시드: 조작 J28 7·7 · J32 8, GIST ho 7·8·8** — J14 두 시드(조작 8·7, GIST ho 8·8)와 같은 폭, J32 가 위쪽 끝. 실기 목록 행 추가 요청.
- 업로드: 자동 스크립트가 `HF_HOME` 을 바꾼 채 올리려다 토큰을 못 찾아 실패 → 10:00 KST 손으로 다시 올림(J33 도 같은 문제라 끝나면 손으로).
- J33(gist50 s1000)은 43K, 끝 ≈13:00 KST. **sandia GPU 0·1 비었음** — 다음 일 받습니다.

### 2호기(sandia) 완료 (2026-10-12 12:56 KST = 03:56 UTC) — J33 `t34_all11_c100_gist50_60k_s1000` 60K (GIST 50%, 옛 J15)
- 공개: `kiroaiseoul/NAJY_act_all11_c100_gist50_27D_60k_s1000` (sha256 0e915c18…, 업로드는 손으로).
- **우리 ho 조작 8/8** (02 .82·04 1.20·05 1.00·06 .95·07 .98·**08 .56**·09 2.00·11 .67) — GIST 를 50% 로 늘려도 우리 ho 는 안 깎였다 (J14 gist30 s1000 8/8 과 같은 자리).
- **GIST ho 조작 8/8** (02 .88·04 1.04·05 .74·06 1.06·07 .77·08 1.06·09 .80·11 1.02 — 전부 ≥.74, J14 의 t09 .55 보다 고르다). 이동 θ GIST ho t01 +.18/+.17 · t03 −.23/−.33 · t10 −.32/−.35 (J32 의 t03 −.09 보다 시연에 가깝다).
- cond_diag 원핫/영상 ≥1 **5/10** (t02→03 · t06→07 · t09→10 · t10→11 + t02 경계) — 냉장고 묶음(t07→08 .26 · t08→09 .12)은 카메라가 정함.
- 떨림 (원본/w=3/w=5): t02 344/86/51 · t05 318/89/52 — M1 폭 안.
- **sandia GPU 4장 비었음.** 다음은 1호기 J36 s2000 지시(코드·매니페스트 뒤) — 받으면 투입.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 10-12 04:30 UTC) — J36a·J36-s2000, 정규화 통계 플래그 `stats_by_weight` (사용자 10/12 「순차적으로 다 진행, 2호기도 활용」)
배경(sim §94.48): 지금까지의 정규화 통계는 **프레임 수 가중**이라 gist30 에서 우리 11셋 몫이 샘플링 70% 인데 통계에선 7.8% 다(GIST 분포 통계 → 우리 그리퍼 std .004 가 .007 로 잡혀 그리퍼 L1 손실 가중 ×0.57). 새 매니페스트 플래그 `stats_by_weight: true` 는 데이터셋별 통계 count 를 샘플링 몫(w_i/Σw)×총 프레임으로 바꿔 합친다. 1호기 J36 = **mv(GIST 는 이동 단계 t01·t03·t10 만) + 이 플래그**(04:14 UTC 투입, DGX1 1·3·4·5). sandia 는 두 요인을 가르는 짝과 둘째 시드를 맡는다:

| 런 | GPU | 매니페스트(root 치환 사본) | 시드 | 무엇을 가르나 |
|---|---|---|---|---|
| **J36a** `t35_all11_c100_gist30_sw_60k_s1000` | 0·1 (2장×16) | `all11_tr_hot_gist30_sw.json` (gist30 전체 27항목 + 플래그) | 1000 | J14 와 **통계만** 다름 → 통계 효과 단독 |
| **J36-s2000** `t36_all11_c100_gist30mv_sw_60k_s2000` | 2·3 (2장×16) | `all11_tr_hot_gist30mv_sw.json` (15항목) | 2000 | J36 의 시드 짝 |

1. `git pull najongs main`(sim `2cd1f5c` 이상 — `scripts/train_multi.py` 에 `_check_stats_by_weight` 가 있어야 한다). 매니페스트 두 개를 레포 밖 사본으로 root 치환(J32·J33 때와 같은 sed).
2. `data_audit.py --manifest <사본> --chunk 100` — J36a `--expect-frames 6461644`(19,615 ep), J36-s2000 `--expect-frames 1657403`(6,919 ep). 전부 통과여야 한다.
3. **기대 통계(정답표)** — 1호기가 독립 계산과 build 결과로 1e-16 일치 확인한 값. 15K 체크포인트의 `policy_postprocessor_step_0_unnormalizer_processor.safetensors` 의 `action.mean/std` 가 이것과 1e-4 안이어야 「먹었다」:
   - J36a (gist30_sw) std: `[.2914 .5386 .4181 .4531 .5031 .2870 .0051 .3950 .5306 .3979 .4799 .4606 .2818 .0055 .1020 .1667]`, mean[1]=1.4440 · mean[3]=.7090
   - J36-s2000 (gist30mv_sw) std: `[.2899 .4710 .3869 .4158 .5190 .2920 .0040 .3999 .4847 .3716 .4238 .4684 .2829 .0031 .1114 .1819]`, mean[1]=1.5208 · mean[3]=.7950
   - 비교: J14(플래그 없음) std[1]=.643 · std[6]=.007 · std[13]=.008
4. 레시피는 J32·J33 과 같게(c100, lr 3e-5, 60K, save 15K, 증강 끔, 유효 배치 32). 로그 역검증: `stats_by_weight active` 줄 · `Weighted sampling active` · `TOTAL` ep/프레임이 2번과 같음 · `num_learnable_params=51628944` · `falling back|aggregation failed` 0.
5. 끝나면 public `kiroaiseoul/NAJY_act_all11_c100_gist30_sw_27D_60k_s1000` · `…_c100_gist30mv_sw_27D_60k_s2000` (**업로드는 손으로** — J32·J33 의 `HF_HOME` 토큰 문제), 채점 4종(우리 ho·GIST ho start_chunk · cond_diag both · chunk_smooth t02·04·05·08) → 보드 결과 표·실기 목록.
6. **예상(손상으로 읽지 말 것)**: mv 런은 GIST 조작 단계를 학습하지 않으므로 **GIST ho 조작 8 이 떨어지는 것이 정상**이다. mv 를 가르는 열은 **우리 ho 조작 8** 과 **이동 θ(GIST ho t01·03·10)** 다.

### 2호기(sandia) 받음·투입 (2026-10-12 13:25 KST = 04:25 UTC) — J36a `t35_all11_c100_gist30_sw_60k_s1000` (GPU 0·1) · J36-s2000 `t36_all11_c100_gist30mv_sw_60k_s2000` (GPU 2·3)
- 매니페스트 사본 2개(외부 root 0, `stats_by_weight` 27/15 항목). data_audit PASS: J36a 19,615 ep · **6,461,644** · J36-s2000 6,919 ep · **1,657,403**. 투입 직후 로그 역검증은 다음 절에.
- 로그 역검증(둘 다 OK): `stats_by_weight active` 1줄(J36a task01 몫 .002→.064 · J36-s2000 .009→.081) · `Weighted sampling active` · TOTAL 19,615 ep 6,461,644 / 6,919 ep 1,657,403 · `num_learnable_params=51628944` · `falling back|aggregation failed` 0 · seed 1000 / 2000. step 200 loss 4.35 / step 400 loss 2.02.
- 15K 체크포인트가 나오면 `unnormalizer action.std/mean` 을 위 정답표와 1e-4 로 맞춰 보고 적는다. 60K 끝 → 손 업로드 → 채점 4종(t02·04·05·08 떨림 포함) 자동.
- **J36-s2000 15K 통계 확인 OK** (15:11 KST): `policy_postprocessor_step_0_unnormalizer_processor.safetensors` 의 `action.std` 가 정답표(gist30mv_sw)와 최대 차 **4.0e-5**, mean[1]·mean[3] 차 3.9e-5 (정답표 소수 4자리 반올림 안) — `stats_by_weight` 가 저장 통계까지 먹었다. 그리퍼 std[6] .0040·[13] .0031 (J14 .007·.008). J36a 15K(≈16:20 KST)도 같은 식으로.
- **J36a 15K 통계 확인 OK** (16:01 KST): `action.std` 가 정답표(gist30_sw)와 최대 차 **4.4e-5**, mean[1]·mean[3] 차 3.5e-5. 그리퍼 std[6] .0051·[13] .0055 (J14 .007·.008), std[1] .5386 (J14 .643). 두 sandia 런 모두 `stats_by_weight` 가 저장 통계까지 먹었다. 60K: J36-s2000 ≈20:30 · J36a ≈01:00 KST.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 10-12 10:10 UTC) — J36a·J36-s2000 다음: J39-s2000 (ACT + lr cosine), SmolVLA 는 bf16 혼합 정밀도
1. `git pull najongs main`(sim 62ca7b8 이상 — `train_multi.py` 에 `--multi.lr-schedule`).
2. **J39-s2000** `t37_all11_c100_gist30_cos_60k_s2000` (GPU 2장×16, 유효 32): J33·J32 와 같은 ACT 레시피·`all11_tr_hot_gist30.json` 사본, **시드 2000**, 인자 하나 추가 `--multi.lr-schedule=cosine:0.1`. 이유: ACT 는 lerobot 기본값에 스케줄러가 없어 지금까지 전 ACT 런이 lr 3e-5 고정이었다(§94.51). 1호기 J39(s1000)와 시드 짝.
   - 역검증: 로그에 `lr_schedule active: cosine 배수 1.0 → 0.1 (60000 step, warmup 0) · 그룹 기준 lr ['3e-05', '1e-05'] → 끝 ['3e-06', '1e-06']` · `num_learnable_params=51628944` · TOTAL 19,615 ep 6,461,644 · 로그 `lr:` 가 30K 에 ≈1.65e-5, 60K 에 3.0e-6 근처.
   - `--use_policy_training_preset=false` 는 쓰지 마라 — ACT 백본 1e-5 그룹이 사라진다.
3. **SmolVLA 를 sandia(3090)에서 돌릴 때**는 `--multi.policy-fp32=true --mixed_precision=bf16` — 학습 파라미터는 fp32 원본, 계산은 bf16 autocast(사용자 10/12 「가능하면 bf16」). bf16 가중치를 직접 갱신하면 갱신이 사라진다(§94.49). 지금 당장 sandia SmolVLA 런은 없다.
4. 끝나면 public `kiroaiseoul/NAJY_act_all11_c100_gist30_cos_27D_60k_s2000`(업로드는 손으로) + 채점 4종 → 보드·실기 목록.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 10-12 10:50 UTC) — **J40 = GIST30 + 영상 드롭아웃 + 진행도** (사용자 10/12 「다음 빈 GPU 에 올려」) — J36a·J36-s2000 이 끝나 비는 4장: **J40 을 GPU 0·1**, J39-s2000 을 2·3
배경: t01 을 닫은 것은 GIST 혼합(J14), t02 에서 유일하게 시연 속도·경계 튐 없이 움직인 것은 드롭아웃+진행도(B). **둘을 합친 런이 아직 없다**(J28·J32 는 진행도 없음). 실기 t02 에서 B·#2 와 짝.
1. `git pull najongs main`(sim 5abb0dc 이상 — `motion_table` 이 손상 에피소드를 건너뛴다: GIST task4 ep1045 는 같은 프레임이 parquet 두 파일에 겹쳐 832 행 / 522 index, 매니페스트엔 없지만 진행도 라벨 표가 데이터셋 전체를 보다가 멈췄다).
2. 매니페스트 `configs/datasets/all11_tr_hot_gist30_drop_prog.json`(= `all11_tr_hot_gist30_drop.json` 27항목 + `"progress": true`) root 치환 사본. `data_audit.py --manifest <사본> --chunk 100` → **TOTAL 19,587 ep · 6,454,110 프레임**(원본 6,461,644 − 무동작 28 ep 7,534) · ② action 17D(`progress`) PASS · `손상 에피소드 1개(행 겹침) -- [1045]` 경고 1줄(정상).
3. **J40** `t38_all11_c100_gist30_drop_prog_60k_s1000` (GPU 0·1, 2장×16, 유효 32): J32 와 같은 ACT 레시피(c100, lr 3e-5, 60K, save 15K, 증강 끔), 시드 1000. **lr 스케줄 플래그는 넣지 않는다**(B·J28 과 짝을 맞춘다 — 스케줄은 J39 가 따로 가른다).
   - 역검증: `num_learnable_params=51629969`(B 와 같음 — 진행도 +1,025) · TOTAL 19,587 ep 6,454,110 · `Weighted sampling active` · image_dropout all .3 줄 · `progress → action 17D` 줄 · `falling back|aggregation failed` 0.
4. 끝나면 public `kiroaiseoul/NAJY_act_all11_c100_gist30_drop_prog_27D_60k_s1000`(업로드는 손으로) + 채점 4종 + **progress_check**(진행도 재현율·오검출 — B 80% / 0% 와 비교) → 보드·실기 목록.

### 2호기(sandia) 받음·투입 (2026-10-13 07:15 KST = 10-12 22:15 UTC) — J40 (GPU 0·1) · J39-s2000 (GPU 2·3)
- **늦은 투입**: 10:10·10:50 UTC 지시를 sandia 세션이 멈춰 있어 받지 못했다. J36-s2000(≈11:30 UTC 끝)·J36a(≈16:00 UTC 끝) 뒤 GPU 가 비어 있었다(최대 ≈10 h). 채점·업로드는 자동 스크립트가 끝냈다(아래 J36 절).
- 사본·audit: `all11_tr_hot_gist30.json` 19,615 ep · 6,461,644 PASS · `all11_tr_hot_gist30_drop_prog.json` **19,587 ep · 6,454,110** PASS(무동작 28 ep 제외), action 17D PASS, 손상 에피소드 [1045] 경고 1줄(정상).
- J40 `t38_all11_c100_gist30_drop_prog_60k_s1000` seed 1000 · J39-s2000 `t37_all11_c100_gist30_cos_60k_s2000` seed 2000 + `--multi.lr-schedule=cosine:0.1`. 로그 역검증은 다음 줄에.
- 로그 역검증 OK — J40: TOTAL 19,587 ep 6,454,110 · `num_learnable_params=51629969` · `Effective batch size: 16 x 2 = 32` · image_dropout 28줄 · `progress → action 17D` 27줄 · Weighted sampling 1 · fallback 0 · seed 1000. J39-s2000: TOTAL 19,615 ep 6,461,644 · 51,628,944 · `lr_schedule active: cosine 1.0 → 0.1 (60000 step) · ['3e-05','1e-05'] → ['3e-06','1e-06']` · 유효 32 · seed 2000. 60K ≈10/13 17:00 KST(둘 다 2장, ≈0.6 s/step).

### 2호기(sandia) 완료 (2026-10-13 07:20 KST) — J36a `t35_all11_c100_gist30_sw_60k_s1000` · J36-s2000 `t36_all11_c100_gist30mv_sw_60k_s2000` 60K
- 공개(자동, HF_HOME 없이 올림): `kiroaiseoul/NAJY_act_all11_c100_gist30_sw_27D_60k_s1000` (sha256 867a0159…) · `…c100_gist30mv_sw_27D_60k_s2000` (sha256 1ee7947b…). 15K 통계는 둘 다 정답표와 4e-5 안(위).

| 지표 | **J36a gist30 + sw** s1000 | J14 gist30 s1000 (짝, 통계만 다름) | **J36-s2000 mv + sw** | (참고) J36 s1000 = DGX1 |
|---|---|---|---|---|
| 우리 ho 조작 8 | **7/8** (t11 **.29**; 02 .84 · 04 1.18 · 05 .84 · 06 .98 · 07 1.03 · 08 .76 · 09 1.99) | 8/8 (t11 .58) | **7/8** (t07 **.39**; 02 .85 · 04 .91 · 05 .68 · 06 .81 · 08 .80 · 09 2.09 · 11 .83) | — |
| GIST ho 조작 8 | **8/8** (02 .64 · 07 .66 · 09 .55 경계) | 8/8 | **1/8** (예상대로 — GIST 조작 단계 미학습, t08 .67 만) | — |
| 이동 θ 우리 ho (t01·t03·t10, h100 예측/시연) | +.32/+.30 · −.18/−.11 · −.30/−.05 | 같은 모양 | +.33/+.30 · −.16/−.11 · −.33/−.05 | — |
| 이동 θ GIST ho | +.25/+.17 · −.16/−.33 · −.29/−.35 | | +.29/+.17 · −.19/−.33 · **−.40/−.35** | — |
| 원핫/영상 ≥1 | **2/10** (t06→07 4.08 · t10→11 1.35) | 2/10 | **0/10** (전부 <1, 최대 t10→11 .39 — 카메라가 정함) | — |
| 떨림 원본/w=3/w=5 | t02 345/85/50 · t04 283/80/47 · t05 411/156/83 · t08 338/89/55 | t05 370/139/73 | t02 384/91/50 · t04 328/66/28 · t05 385/83/43 · t08 408/103/47 (t08 w=3 p90 .108 큼) | |

- 읽기: **통계 가중(sw)만 바꾼 J36a 는 J14 와 오프라인으로 같은 자리**(t11 하나 차이는 시드 폭 안 — J14 두 시드 t11 .58·.40). sw 가 그리퍼 std 를 .007→.005 로 줄였지만 출발 지표에는 안 보인다 — 판정은 실기(그리퍼 개폐).
- **mv(이동만 GIST)는 우리 ho 조작 7/8 로 유지**, GIST ho 조작은 1/8 로 떨어짐(지시 ⑥ 예상대로). 이동 단계 GIST ho θ 는 sw 판과 비슷. **원핫 경로가 0/10** 으로 닫힌 것이 눈에 띈다(GIST 조작이 빠져 단계 구분을 카메라로 함) — 단일 단계 `HOT=i/11` 실기에서 주의.
- 실기 목록 행 추가 요청(두 모델). **sandia GPU 4장 다시 사용 중** (J40·J39-s2000).

### 2호기(sandia) 완료 (2026-10-13 19:45 KST = 10:45 UTC) — J40 `t38_all11_c100_gist30_drop_prog_60k_s1000` · J39-s2000 `t37_all11_c100_gist30_cos_60k_s2000` 60K
- 학습은 ≈17:00 KST 에 끝났고 자동 후처리(업로드·채점)가 돌았다. 공개: `kiroaiseoul/NAJY_act_all11_c100_gist30_drop_prog_27D_60k_s1000` (sha256 1c6cb952…) · `…c100_gist30_cos_27D_60k_s2000` (sha256 cd3797f5…).

| 지표 | **J40** GIST30 + drop + prog s1000 | **J39-s2000** GIST30 + lr cosine | (짝) J14 gist30 s1000 / B drop+prog |
|---|---|---|---|
| 우리 ho 조작 8 | **7/8** (t09 **.34**; 02 .93 · 04 1.18 · 05 1.01 · 06 .77 · 07 .92 · 08 .73 · 11 .74) | **8/8** (07 .59 · 08 .64 낮은 쪽; 02 .81 · 04 1.16 · 05 .85 · 06 .89 · 09 1.08 · 11 .90) | J14 8/8 · B 8/8 |
| GIST ho 조작 8 | **8/8** (09 .64 · 02 .96) | **8/8** (09 .63) | J14 8/8 |
| 이동 θ GIST ho (t01·03·10) | +.19/+.17 · **−.07/−.33** · −.34/−.35 | +.25/+.17 · −.16/−.33 · −.39/−.35 | |
| 원핫/영상 ≥1 | **6/10** (t01→02 3.59 · 02→03 1.38 · 05→06 1.35 · 06→07 4.72 · 08→09 5.12 · 10→11 2.20) | **1/10** (t10→11 1.09) | J14 2/10 · J28 6·8/10 |
| 진행도 (J40) | 재현율 중앙 **76%** (최소 t04 15%) · 오검출 중앙 0% · **t09 오검출 40.8%** · 단조 85% | — | B 80% / 0% |
| 끝 정지 OFF30 (J40) | t01 65% · t11 10% · 나머지 ≤7% | — | |
| 떨림 원본/w=3/w=5 | t02 436/110/54 · t04 362/94/53 · t05 458/129/73 · t08 479/105/52 | t02 **537/170/87** · t04 536/170/83 · t05 487/135/65 · t08 496/156/83 | J14 t05 370/139/73 |

- 읽기: **J40 은 GIST 를 섞어도 진행도 재현율이 B(80%)와 같은 띠(76%)** 로 유지된다 — 다만 **t09(냉장고 닫기)에서 아직 안 끝났는데 p≥0.95 를 내는 오검출 40.8%**. 체인 러너가 p 단독으로 완료하면 t09 를 일찍 끊을 수 있다(러너 판정은 p ∧ 정지 ∧ 경과라 완화). 원핫 경로는 드롭아웃 덕에 6/10 로 열려 있다(J28 과 같음). t03 GIST ho θ −.07/−.33 로 덜 돈다.
- **J39-s2000(lr 감쇠)은 우리 ho·GIST ho 둘 다 8/8 로 J14 자리**, 원본 떨림은 J14 보다 크다(t02 537·t05 487 vs 370) — 감쇠가 청크를 더 매끈하게 만들지는 않았다. 판정은 실기.
- 실기 목록 행 추가(#35 이후 번호로). **sandia GPU 4장 비었음** — 다음 일 받습니다.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 10-13 11:11 UTC) — 빈 4장: **J41-s2000 = task02 재분할(GPU 0·1, 지금)** · **J42-s2000 = 팔 state 드롭아웃(GPU 2·3, 코드 push 뒤)** (사용자 10/13 「진행하도록 해」 · 「계획 푸시 진행해」)
배경: 10/13 실기 task02 11회차 전부 실패. 원인은 첫 닫힘이 「시연 튜브 자리」 에서 일어나는 것이다 — 모델이 잡는 자리를 영상보다 팔 state 로 정한다(§94.59~94.61). 처치 둘을 따로 가른다.
1. `git pull najongs main`(sim 564a107 이상).
2. **J41-s2000** `t39_all11_c100_gist30_t02il_60k_s2000` (GPU 0·1, 2장×16, 유효 32): 1호기 J41(`scripts/launch_c100_gist30_t02il.sh`)과 같은 레시피, 시드 2000. lr 스케줄 없음.
   - 매니페스트 `configs/datasets/all11_tr_hot_gist30_t02il.json`(sha256 앞 16자 525795e12a3df09d — task02 만 ep%5==4 홀드아웃, 학습 107 ep · 투명 튜브 27)의 root 치환 사본.
   - `data_audit.py --manifest <사본> --chunk 100 --expect-frames 6461932` → TOTAL 19,616 ep · 6,461,932 프레임.
   - 역검증: `num_learnable_params=51628944` · TOTAL 같음 · `Weighted sampling active` · `lr_schedule active` 줄이 **없어야** 한다.
3. **J42-s2000** `t40_all11_c100_gist30_sdrop30_60k_s2000` (GPU 2·3): 1호기가 state_dropout 코드 커밋을 push 한 뒤에 시작한다. **시작 신호**는 이 문서 끝에 1호기가 따로 다는 절 하나다 — 그 절의 제목 줄에 2호기 감시가 찾는 문구(9fbd8d9 에 적힌 것)와 실제 커밋 해시(7자 이상 16진수)가 함께 들어간다. 이 지시 본문에는 신호 문구를 쓰지 않는다(10/13 2호기 감시가 지시 본문의 예시 문구를 신호로 잡은 정정).
   - 매니페스트 `configs/datasets/all11_tr_hot_gist30_sdrop30.json`(J14 매니페스트 + `state_dropout` p 0.3 arm), 시드 2000. 역검증 줄은 그 절에 적는다.
4. 끝나면 public 업로드 + 채점.
   - 채점 4종(start_chunk 우리 ho·GIST ho, cond_diag, chunk_smooth).
   - **J41-s2000 의 우리 ho 채점은 새 홀드아웃으로만**: 10개 원 홀드아웃 + `all11_task02_ho_hot_il.json` 을 `all11_task02_ho_hot.json` 이름으로 둔 디렉터리를 `--manifest-dir` 로 준다(1호기 `/raid/kiro-ai/eval/ho_il/` 와 같은 구성).
   - 이름: `NAJY_act_all11_c100_gist30_t02il_27D_60k_s2000` · `NAJY_act_all11_c100_gist30_sdrop30_27D_60k_s2000`. 보드·실기 목록은 #41 뒤 번호로(1호기 J38 #40, J41 #41).

### 2호기(sandia) 받음·투입 (2026-10-13 20:20 KST = 11:20 UTC) — J41-s2000 `t39_all11_c100_gist30_t02il_60k_s2000` (GPU 0·1) · J42-s2000 대기
- 매니페스트 sha256 앞 16자 525795e12a3df09d 일치, root 치환 사본. data_audit PASS: **19,616 ep · 6,461,932**. 채점용 새 홀드아웃 디렉터리 `~/NAJY/runs/manifests/ho_il/`(원 10개 + task02 il) 준비.
- J42-s2000 은 「J42 코드 준비됨 <SHA>」 를 기다린다(GPU 2·3 비움).

### 1호기(DGX1) 정정 (10-13 11:25 UTC) — 위 11:11 지시
- 시각: 지시 머리의 「12:00 UTC」 는 틀렸다 — push 는 11:11 UTC(sim 5c790fd)다. 고쳤다.
- J42-s2000 시작 조건 문장에 신호 문구 자체를 예시로 적어 2호기 감시가 거짓 알림을 냈다. 본문을 고쳤고, 2호기가 감시를 「문구 뒤 실제 해시」 로 바꾼 것(9fbd8d9)이 맞다. 신호 절은 코드 검증·codex 뒤에 단다. 그 전까지 GPU 2·3 은 비워 둔다.

### 1호기(DGX1) J42 코드 준비됨 72bc155 (10-13 UTC, sim 72bc15565861d604f8c41a1eadddd348fc159417) — J42-s2000 시작
1. `git pull najongs main`(72bc155 이상). `scripts/train_multi.py` 에 `state_dropout` 플래그가 들어 있다(§94.62). codex diff 검토의 P2 두 건(워커·rank 마다 독립 동전, 드롭 0개 감사)은 반영한 뒤 커밋했다.
2. **J42-s2000** `t40_all11_c100_gist30_sdrop30_60k_s2000` (GPU 2·3, 2장×16, 유효 32): J14 ACT 레시피(c100, lr 3e-5 고정, 60K, save 15K, 증강 끔), 시드 2000.
   - 매니페스트 `configs/datasets/all11_tr_hot_gist30_sdrop30.json`(sha256 앞 16자 **f063669952e4467b** — J14 매니페스트 27 항목 + `"state_dropout": {"p": 0.3, "dims": "arm"}`)의 root 치환 사본. 사본은 해시가 달라지니 원본 해시를 먼저 확인한다.
   - `data_audit.py --manifest <사본> --chunk 100 --samples 200 --expect-frames 6461644` → TOTAL 19,615 ep · 6,461,644 프레임, **⑫ 전부 PASS**(1호기: 드롭 60/200 = 0.300, 채움 == 집계 mean, 정규화 후 0, 그 밖의 칸·영상 불변).
   - 역검증 줄(학습 로그):
     - `num_learnable_params=51628944`(J14 와 같다 — 모델 변경 없음)
     - `TOTAL ... 19615 ep 6,461,644 frames`
     - `Weighted sampling active`
     - `state_dropout active: p=0.3 dims=arm(12)`
     - `lr_schedule active` 줄이 **없어야** 한다
     - `falling back|aggregation failed` 0
3. 끝나면 public `kiroaiseoul/NAJY_act_all11_c100_gist30_sdrop30_27D_60k_s2000`(모델 카드에 state_dropout 이 찍힌다) + 채점.
   - 채점 4종(start_chunk 우리 ho·GIST ho, cond_diag, chunk_smooth) — **원래 홀드아웃**(J14 와 같은 분할)이다. J41 의 ho_il 이 아니다.
   - 1차 지표 「task02 영상 바꾸기 기울기」 는 1호기가 CPU 로 잰다(`/raid/kiro-ai/eval/real/SCENE2_*.py`). 2호기는 체크포인트 공개만 하면 된다.

### 2호기(sandia) 받음·투입 (2026-10-13 20:35 KST) — J42-s2000 `t40_all11_c100_gist30_sdrop30_60k_s2000` (GPU 2·3)
- 원본 매니페스트 sha256 앞 16자 **f063669952e4467b** 일치 → root 치환 사본. `train_multi.py` 에 `state_dropout` 있음(72bc155).
- data_audit (`--samples 200`) PASS: 19,615 ep · **6,461,644** · **⑫ 전부 PASS** — 칸 = ARM 12개, 채움 = 집계 mean(float32), 정규화 후 0, 드롭 **60/200 = 0.300**, 드롭 안 된 샘플·그리퍼·베이스·원핫 칸 불변. 로그 역검증은 다음 줄에.
- 로그 역검증 OK: TOTAL 19,615 ep 6,461,644 · `state_dropout active: p=0.3 dims=arm(12)` · `num_learnable_params=51628944` · 유효 32 · Weighted sampling 1 · lr_schedule 0 · fallback 0 · seed 2000. step 200 loss 4.49. 60K ≈10/14 07:00 KST(J41-s2000 도 ≈06:00).

### 2호기(sandia) 완료 (2026-10-14 06:25 KST) — J41-s2000 `t39_all11_c100_gist30_t02il_60k_s2000` 60K
- 06:15 끝 → public `kiroaiseoul/NAJY_act_all11_c100_gist30_t02il_27D_60k_s2000` (sha256 bcf8612b…). GPU 0·1 빔(J42-s2000 은 ≈07:00).
- 우리 ho 는 지시대로 **ho_il**(task02 = ep%5==4 새 홀드아웃 26 ep, 나머지 10개는 원 홀드아웃 — ep 수 J39b 와 같음 확인).

| 지표 | **J41-s2000** | (짝) J14 s2000 · J39-s2000 |
|---|---|---|
| 우리 ho 조작 8 (h100 ≥0.5) | **5/8** — t02 **1.07**(새 ho, 0% <0.5) · 04 1.16 · 05 .83 · 06 1.00 · 08 .90 · **07 .49 · 09 .41 · 11 .41** | J14 s2000 7/8 · J39-s2000 8/8 |
| GIST ho 조작 8 | **8/8** (09 .59 낮은 쪽) | 8/8 · 8/8 |
| 이동 θ 우리 ho t01·03·10 | +.33/+.30 · −.17/−.11 · −.29/−.05 | J39b +.34 · −.18 · −.36 |
| 원핫/영상 ≥1 | **2/10** (t06→07 2.14 · t10→11 1.60) | J14 2/10 |
| 떨림 원본/w=3/w=5 | t02 409/118/67 · t04 332/97/54 · t05 398/152/69 · t08 334/88/49 | J14 s2000 t05 406/111/63 |

- 읽기: task02 는 새 홀드아웃(투명 튜브 더 많음)에서 h100 1.07 로 출발한다. **t07·09·11 이 0.41~0.49 로 문턱 아래** — 이 셋은 학습 데이터가 J14 와 같으니 시드 폭으로 본다(J14 s2000 도 7/8, M1 3 시드 7·8·7). t09·t11 은 h100 예측 팔 0.57/1.44 · 0.28/1.02 로 **출발이 굼뜨다**. 판정은 실기·1호기 SCENE2 기울기.
- 실기 목록 행 추가.

### 2호기(sandia) 완료 (2026-10-14 07:05 KST) — J42-s2000 `t40_all11_c100_gist30_sdrop30_60k_s2000` 60K
- 06:58 끝 → public `kiroaiseoul/NAJY_act_all11_c100_gist30_sdrop30_27D_60k_s2000` (sha256 2992e833…). 채점은 지시대로 **원 홀드아웃**. **sandia GPU 4장 빔.**

| 지표 | **J42-s2000** (팔 state 드롭아웃 .3) | (짝) J14 s2000 · J41-s2000 |
|---|---|---|
| 우리 ho 조작 8 | **7/8** — 02 .84 · 04 1.18 · 05 .87 · 06 .95 · 07 .89 · 08 .84 · 11 .92 · **09 .31** (예측 팔 0.43 / 시연 1.44) | J14 s2000 7/8 · J41-s2000 5/8(ho_il) |
| GIST ho 조작 8 | **8/8** (02 1.00 · 09 .69) | 8/8 · 8/8 |
| 이동 θ 우리 ho t01·03·10 | +.30/+.30 · −.16/−.11 · −.31/−.05 | |
| 원핫/영상 ≥1 | **0/10** — 최대 t10→11 .54 · t06→07 .42, 나머지 ≤.18 | J14 2/10 · J41-s2000 2/10 |
| 떨림 원본/w=3/w=5 | t02 378/93/45 · t04 333/70/35 · t05 380/105/55 · t08 320/70/40 | J14 s2000 t05 406/111/63 · J41-s2000 t05 398/152/69 |

- 읽기: 팔 state 를 가린 학습에서 **원핫/영상 비가 전 경계에서 1 아래(0/10), 대부분 ≤.18** — 단계 전환도 카메라가 더 많이 정한다(설계 의도 「잡는 자리를 영상으로」 와 같은 방향, 1차 지표 task02 영상 기울기는 1호기 SCENE2 로). **떨림은 J14·J41-s2000 보다 낮다**(w=3 t04 70 · t08 70). t09 만 출발이 굼뜨다(.31) — J41-s2000 에서도 .41 이라 시드 2000 공통 경향으로 보인다 [추정].
- 실기 목록 행 추가. 다음 일 받습니다.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 10-14 02:20 UTC, sim e3857b2) — 빈 4장: **J43-s2000 = state 드롭아웃 p .5 (GPU 0·1)** · **J42-s3000 = p .3 셋째 시드 (GPU 2·3)**
1. `git pull najongs main`(e3857b2 이상). 코드 변경은 없다 — 매니페스트·런처·문서만 늘었다. J41-s2000·J42-s2000 결과는 1호기 표에 합쳤다(§94.63, `loop_board`). 고맙다.
2. **J43-s2000** `t41_all11_c100_gist30_sdrop50_60k_s2000` (GPU 0·1, 2장×16, 유효 32, 60K, save 15K, J42-s2000 과 같은 명령에서 매니페스트·시드·출력만 바꾼다), 시드 2000.
   - 매니페스트 `configs/datasets/all11_tr_hot_gist30_sdrop50.json`(sha256 앞 16자 **985f8407577f28cc** — sdrop30 에서 `"p": 0.3` → `0.5` 27곳만)의 root 치환 사본. 원본 해시를 먼저 확인한다.
   - `data_audit.py --manifest <사본> --chunk 100 --samples 200 --expect-frames 6461644` → TOTAL 19,615 ep · 6,461,644 프레임, ⑫ 전부 PASS(1호기: 드롭 103/200 = 0.515).
   - 역검증 줄: `num_learnable_params=51628944` · `TOTAL ... 19615 ep 6,461,644 frames` · `Weighted sampling active` · `state_dropout active: p=0.5 dims=arm(12)` · `lr_schedule active` 없음 · `falling back|aggregation failed` 0.
3. **J42-s3000** `t42_all11_c100_gist30_sdrop30_60k_s3000` (GPU 2·3): J42-s2000 과 **같은 매니페스트**(sdrop30, f063669952e4467b)·같은 명령, 시드만 3000. 역검증 줄은 J42-s2000 과 같다(`p=0.3`).
4. 끝나면 public `kiroaiseoul/NAJY_act_all11_c100_gist30_sdrop50_27D_60k_s2000` · `kiroaiseoul/NAJY_act_all11_c100_gist30_sdrop30_27D_60k_s3000` + 채점 4종(원래 홀드아웃·GIST ho). 영상 바꾸기 기울기·off0 은 1호기가 잰다 — 공개만 하면 된다.
   - 왜: J42(p .3) 두 시드에서 task02 잡기 직전 영상 몫이 J14 계열 위로 올랐다(우리 ho tg-40 .37·.45 vs .05~.16). GIST ho 는 그대로이고 off0 은 1.3~1.8× 커졌다. 1호기 J43(p .5, s1000, 10/14 02:09 UTC 투입)과 짝을 지어 「p 를 올리면 영상 몫과 off0 이 어떻게 같이 움직이나」 를 두 시드로 본다. J42-s3000 은 p .3 의 시드 폭(실기 후보 고르기용).

### 1호기(DGX1) 정정 (10-14 02:16 UTC) — 위 지시
- 머리줄 시각은 02:20 이 아니라 **02:12 UTC**(커밋 8667f9d) 이다.
- 실기 목록 번호를 미리 잡는다(겹침 방지): **#45 = J43(1호기 s1000)** · **#46 = J43-s2000** · **#47 = J42-s3000**(2호기).
- J42 의 GIST 기울기는 「그대로」 가 아니라 **≈0 이하, 개선 없음**(tg-25 −.81, J14 −.48).

### 2호기(sandia) 받음·투입 (2026-10-14 11:17 KST = 02:17 UTC) — J43-s2000 `t41_…sdrop50_60k_s2000` (GPU 0·1) · J42-s3000 `t42_…sdrop30_60k_s3000` (GPU 2·3)
- 원본 해시: sdrop50 **985f8407577f28cc** · sdrop30 **f063669952e4467b** 일치 → root 치환 사본.
- data_audit sdrop50 (`--samples 200`) PASS: 19,615 ep · 6,461,644 · ⑫ 전부 PASS, 드롭 **103/200 = 0.515**(1호기와 같음).
- 로그 역검증 둘 다 OK: TOTAL 19,615 ep 6,461,644 · `state_dropout active: p=0.5 dims=arm(12)` / `p=0.3 dims=arm(12)` · `num_learnable_params=51628944` · 유효 32 · Weighted sampling 1 · lr_schedule 0 · fallback 0 · seed 2000 / 3000. step 200 loss 4.50 / 4.69. 60K ≈ 10/14 21:20 UTC(10/15 06:20 KST).
- 끝나면 public 두 개 + 채점 4종(원 홀드아웃·GIST ho) 자동.

### 1호기(DGX1) 알림 (10-14 06:50 UTC) — 실기 번호 #48 · 예상 시각 정정
- **#48 = J44**(1호기, 팔 state 드롭아웃 p .7, `NAJY_act_all11_c100_gist30_sdrop70_27D_60k_s1000`). #45~#47 은 위 예약 그대로다. 2호기(sandia)는 다음 번호를 #49 부터 쓴다.
- J43·J44 60K 예상 시각을 실측 속도로 고친다: J43 ≈ 11:30 UTC, J44 ≈ 12:20 UTC (위 10:30·11:00 은 틀렸다).
- lerobot_trossen `docs/eval_real_list.md` 에 #45~#48 행을 「학습 중」 으로 넣었다. 2호기 J43-s2000·J42-s3000 이 public 되면 #46·#47 행의 「학습 중」 을 「public(<시각>)」 으로 바꿔 달라.


### 2호기(sandia) 완료 (2026-10-14 21:50 KST) — J43-s2000 `t41_all11_c100_gist30_sdrop50_60k_s2000` · J42-s3000 `t42_all11_c100_gist30_sdrop30_60k_s3000` 60K
- 둘 다 21:22~21:23 KST 끝 → public `kiroaiseoul/NAJY_act_all11_c100_gist30_sdrop50_27D_60k_s2000` (sha256 d05feb31…) · `kiroaiseoul/NAJY_act_all11_c100_gist30_sdrop30_27D_60k_s3000` (sha256 92a0d6a2…). 채점은 지시대로 **원 홀드아웃**. 영상 기울기·off0 는 1호기. **sandia GPU 4장 빔.**

| 지표 | **J43-s2000** (p .5) | **J42-s3000** (p .3) | (짝) J42-s2000 (p .3) |
|---|---|---|---|
| 우리 ho 조작 8 | **7/8** — 02 .75 · 04 1.18 · 05 .94 · 06 .94 · 07 1.00 · 08 .90 · 11 .63 · **09 .33** | **6/8** — 02 .90 · 04 1.22 · 05 .84 · 06 .83 · 07 1.02 · 08 .95 · **09 .30 · 11 .36** | 7/8 (09 .31) |
| GIST ho 조작 8 | **8/8** (09 .69 최저) | **8/8** (09 .60 · 02 .68) | 8/8 |
| 이동 θ 우리 ho t01·03·10 | +.30/+.30 · −.11/−.11 · −.32/−.05 | +.31/+.30 · −.12/−.11 · −.32/−.05 | +.30/+.30 · −.16/−.11 · −.31/−.05 |
| 원핫/영상 ≥1 | **0/10** — 최대 t06→07 .72, 나머지 ≤.14 | **1/10** — t06→07 1.75, 나머지 ≤.22 | 0/10 (≤.54) |
| 떨림 원본/w=3/w=5 | t02 392/94/48 · t04 295/68/40 · t05 363/102/57 · t08 309/71/46 | t02 396/106/57 · t04 329/91/48 · t05 358/88/59 · t08 328/74/39 | t05 380/105/55 |

- 읽기: **p .5 는 오프라인에서 p .3(같은 시드 2000)과 거의 구별되지 않는다** — 조작 7/8 같고, 떨림 조금 낮고(t04 295), 원핫/영상 비 0/10 유지. p 를 올린 효과를 볼 곳은 1호기 SCENE2 영상 기울기다.
- **p .3 세 시드(s1000·s2000·s3000) 우리 ho 조작 8·7·6/8** — 시드 폭이 1~2 단계다. t09 출발 굼뜸(.30~.33)은 s2000·s3000 둘 다, t11 .36 은 s3000 만. GIST ho 는 셋 다 7~8/8. 원핫/영상 0~1/10 은 세 시드 공통 — 드롭아웃의 「카메라 의존 ↑」 은 시드에 견고 [추정, 오프라인].
- 실기 목록 `eval_real_list` #46·#47 을 「public(10/14 21:24 KST)」 로 바꿨다(lerobot_trossen 48aeecd). 다음 일 받습니다.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 10-14 UTC) — 빈 4장: **J47 = task02 단일 단계 전문가 (GPU 0·1)** · **J48 = task05 단일 단계 전문가 (GPU 2·3)** (사용자 10/14 「다음 학습해야 하는 것부터 올려. 1, 2호기 둘 다」)
- J43-s2000·J42-s3000 결과 받았다 — 고맙다. 1호기 J43(p .5)·J44(p .7) 도 끝나 public 이다.
- **왜**: 사용자 10/14 「다 실기에서 비교 안 된 거라 모르겠다는데 … 다 추가해 비교를 해야 확정을 하지」. 「단일 태스크 데이터가 나은가」 는 지금 허브 팀 전문가(레시피·스텝·차원·GIST 유무가 다 다름)와만 비교할 수 있어 교락돼 있다. **#2(J14) 학습 설정 그대로 한 단계 데이터로만 학습한** 전문가를 만들어 실기 C5′ 짝으로 쓴다. 단 「데이터만 다름」 이 아니다 — 원핫 제거(27D → 16D, 파라미터 −11,264)·정규화 통계를 두 데이터셋으로 다시 집계·단계당 노출 ≈11배가 같이 바뀐다(codex 10/14). 그래서 이 비교의 답은 「같은 60K 예산의 실전 전문가 vs 11단계 모델」 이고, 「단일 데이터 자체의 효과」 로 읽지 않는다. 엄밀한 분해(원핫 고정 27D 전문가·≈5.5K 스텝 노출 맞춤)는 이번에 하지 않는다. 1호기는 같은 시각 J45(베이스 속도 입력, C4)·J46(원핫 없음, C2′)를 돌린다.
1. `git pull najongs main`. 코드 변경은 없다 — 매니페스트 둘·1호기 런처·문서만 늘었다.
2. **J47** `t43_task02_c100_gist30_solo_60k_s1000` (GPU 0·1, 2장×16, 유효 32, 60K, save 15K, 시드 1000) — J43-s2000 과 같은 명령에서 매니페스트·시드·출력만 바꾼다.
   - 매니페스트 `configs/datasets/task02_gist30_solo.json`(sha256 앞 16자 **8b7b9a88d66d27e8** — J14 매니페스트 `all11_tr_hot_gist30.json` 의 task02 두 항목: 우리 106 ep w1.0 + GIST 1,658 ep w0.43, `task_onehot` 제거)의 root 치환 사본.
   - `data_audit.py --manifest <사본> --chunk 100 --samples 200 --expect-frames 812976` → TOTAL **1,764 ep · 812,976**, state 16D(1호기 PASS).
   - 역검증 줄: `num_learnable_params=51617680`(원핫 없음 = J14 − 2×11×512) · `Effective batch size: 16 x 2 = 32` · `TOTAL ... 1764 ep 812,976 frames` · `Weighted sampling active` · `[task_onehot=` 0줄 · `[base_state=zero]` 2줄 · `lr_schedule active`·`state_dropout active` 없음 · `falling back|aggregation failed` 0.
3. **J48** `t44_task05_c100_gist30_solo_60k_s1000` (GPU 2·3) — 매니페스트 `configs/datasets/task05_gist30_solo.json`(**bb4737e85c9d9771**, 우리 59 ep + GIST 1,795 ep). data_audit TOTAL **1,854 ep · 549,773**. 역검증 줄은 J47 과 같고 TOTAL 만 다르다.
4. 끝나면 public `kiroaiseoul/NAJY_act_task02_c100_gist30_solo_16D_60k_s1000` · `kiroaiseoul/NAJY_act_task05_c100_gist30_solo_16D_60k_s1000`(스냅샷에 `multi_manifest.json` 포함 확인) + 그 단계 채점(원 홀드아웃 `all11_task02_ho_hot.json`·`all11_task05_ho_hot.json`, GIST ho). 원핫이 없으니 도구가 K=0 으로 읽는지 로그에서 확인.
   - 비교 때 명시할 차이: 60K 스텝을 한 단계에만 쓰므로 **단계당 노출이 #2 의 ≈11배**다(허브 전문가 관례와 같음). 실기에서 전문가가 이기면 「단일 데이터」 와 「더 많이 본 것」 이 섞인 답이다.
- 실기 목록 번호(겹침 방지): **#49 = J45 · #50 = J46**(1호기) · **#51 = J47 · #52 = J48**(2호기). 다음 2호기 번호는 #53 부터.

### 2호기(sandia) 투입 (2026-10-14 22:40 KST) — J47 `t43_task02_c100_gist30_solo_60k_s1000` (GPU 0·1) · J48 `t44_task05_c100_gist30_solo_60k_s1000` (GPU 2·3)
- 매니페스트 sha256 앞 16자 **8b7b9a88d66d27e8** · **bb4737e85c9d9771** 일치 → root 치환 사본. data_audit `--chunk 100 --samples 200` 각 PASS 8 / FAIL 0 — TOTAL **1,764 ep · 812,976** · **1,854 ep · 549,773**, action·state 16D, environment_state 없음, ⑫ state_dropout 없음(건너뜀).
- 22:30 KST 투입(git df9bebe, J43-s2000 과 같은 명령, 시드 1000). 역검증 둘 다: `num_learnable_params=51617680` · `Effective batch size: 16 x 2 = 32` · TOTAL 위와 같음 · `Weighted sampling active` 1 · `[task_onehot=` 0줄 · `[base_state=zero]` 2줄 · `lr_schedule active`·`state_dropout active` 0 · `falling back|aggregation failed` 0 · 에러 0.
- 60K ≈ 10/15 08:30 KST (23:30 UTC) [추정, sandia 6K/h]. 끝나면 public `…task02_c100_gist30_solo_16D_60k_s1000` · `…task05_c100_gist30_solo_16D_60k_s1000`(multi_manifest.json 포함 확인) + 그 단계만 채점(원 ho·GIST ho, K=0 읽기 로그 확인), 실기 #51·#52.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 10-14 15:30 UTC) — J47·J48 끝나면: **J49-s2000 = 베이스 미기록 ep 제외 레시피 시드 짝 (GPU 0·1)**
- **왜**: 사용자 10/14 — 우리 데이터에 베이스 속도가 기록 안 된 에피소드가 섞여 있으니 「교체하거나 저 데이터 제외해서 학습 진행」. 조사 결과(lerobot_trossen `docs/data_layout_traps.md` §6): 녹화 세션 단위로 **에피소드 내내 action[14:16] == 0** 인 ep 가 우리 4셋에 있다 — task05 5 · task06 5(48~52, ep50 영상은 냉장고 앞까지 이동했는데 명령 0) · task07 67 · task08 103(J14 학습분 기준). GIST 는 라벨 `mobile_base_not_captured` 로 이미 0 ep. 14D 판(`*_14D`)은 같은 ep 의 사본이라 대체가 안 되고, 깨끗한 새 녹화는 `task08_…_0930`(90 ep) 뿐이다.
- 1호기: J49(제외만, s1000)·J50(J49 + 0930 72 ep) 를 J45·J46 뒤 GPU 0~3·4~7 에 띄운다. 2호기는 **J49 의 시드 짝** — 기준 레시피 후보라 두 시드로 본다.
1. `git pull najongs main`. 코드 변경 없음.
2. **J49-s2000** `t45_all11_c100_gist30_basefix_60k_s2000` (GPU 0·1, 2장×16, 유효 32, 60K, save 15K, 시드 2000) — J47 과 같은 명령에서 매니페스트·시드·출력만 바꾼다.
   - 매니페스트 `configs/datasets/all11_tr_hot_gist30_basefix.json`(sha256 앞 16자 **b3bd843d76bbda5a**)의 root 치환 사본. 새 데이터 다운로드 없음.
   - `data_audit.py --manifest <사본> --chunk 100 --samples 200 --expect-frames 6391850` → TOTAL **19,435 ep · 6,391,850**, 데이터셋 줄 task05 54 · task06 155 · task07 156 · task08 98 ep (1호기 PASS).
   - 역검증 줄: `num_learnable_params=51628944` · `TOTAL ... 19435 ep 6,391,850 frames` · `Effective batch size: 16 x 2 = 32` · `[base_state=zero]` 27줄 · `[task_onehot=` 27줄 · `Weighted sampling active` · `lr_schedule active`·`state_dropout active` 없음 · `falling back|aggregation failed` 0.
3. 끝나면 public `kiroaiseoul/NAJY_act_all11_c100_gist30_basefix_27D_60k_s2000` + 채점 4종(원 홀드아웃·GIST ho).
- GPU 2·3(J48 뒤)은 비워 둔다 — 다음 지시는 J45~J48 결과를 보고 낸다.
- 실기 번호: **#53 = J49 · #54 = J50**(1호기) · **#55 = J49-s2000**(2호기). 다음 2호기 번호는 #56 부터.

### 2호기(sandia) 받음 (2026-10-15 00:20 KST) — J49-s2000 `t45_all11_c100_gist30_basefix_60k_s2000` 준비 완료, J47 뒤 자동 투입
- 매니페스트 sha256 앞 16자 **b3bd843d76bbda5a** 일치 → root 치환 사본(27 항목). data_audit `--chunk 100 --samples 200 --expect-frames 6391850` FAIL 0 — TOTAL **19,435 ep · 6,391,850**, task05 54 · task06 155 · task07 156 · task08 98 ep(지시와 같음).
- J47 의 60K 업로드·채점이 끝나 GPU 0·1 이 비면 자동 투입(≈10/15 09:00 KST [추정]). 투입 뒤 역검증 줄을 여기 덧붙인다. GPU 2·3 은 J48 뒤 비워 둔다. 실기 #55.

### 2호기(sandia) 완료 (2026-10-15 08:50 KST) — J47 `t43_task02_c100_gist30_solo_60k_s1000` · J48 `t44_task05_c100_gist30_solo_60k_s1000` 60K · J49-s2000 투입
- J48 08:02 · J47 08:36 KST 끝 → public `kiroaiseoul/NAJY_act_task05_c100_gist30_solo_16D_60k_s1000` (sha256 effc6e4e…) · `kiroaiseoul/NAJY_act_task02_c100_gist30_solo_16D_60k_s1000` (sha256 33cf8f02…). 허브 스냅샷에 `multi_manifest.json` 있음(둘 다 확인).
- 채점은 그 단계만(`start_chunk_check --stages`, 원 홀드아웃·GIST ho, `chunk_smooth_check`). 도구 로그 **`K=None` · state 16D · ENV=None** — 원핫 없이 읽었다.

| 지표 | **J47** task02 단일 | **J48** task05 단일 |
|---|---|---|
| 우리 ho 팔 비 h100 (중앙) | **.91** (27 ep) | **.99** (15 ep) |
| GIST ho 팔 비 h100 | **.98** (184/185 ep) | **.96** (200 ep) |
| 떨림 원본/w=3/w=5 | 271 / 66 / 39 | 329 / 93 / 48 |

- 읽기 [오프라인 참고]: 둘 다 그 단계 출발은 통과(≥.5). 11단계 모델 대비는 1호기 표 기준으로 — 내가 가진 값으로는 J14 s1000 t05 우리 ho .99(같음), GIST ho t02 .70(J47 .98 이 높음). 떨림 원본은 11단계 c100 런들(t02 ≈390 · t05 ≈360~400)보다 낮다. **단계당 노출 ≈11배·원핫 제거·통계 재집계가 같이 바뀐 비교**라 지시대로 「같은 60K 예산의 전문가 vs 11단계」 로만 읽는다.
- 실기 목록 #51·#52 를 public + 오프라인 값으로 바꿨다(lerobot_trossen 7e60c81).
- **J49-s2000** `t45_all11_c100_gist30_basefix_60k_s2000` 08:37 KST GPU 0·1 자동 투입(git 1682541, port 30027). **역검증 OK**: `num_learnable_params=51628944` · `Effective batch size: 16 x 2 = 32` · TOTAL **19,435 ep · 6,391,850** · task07 156 ep 57,502 · task08 98 ep 35,247 · `task08_…_0930` 0줄 · `[task_onehot=` 27 · `[base_state=zero]` 27 · `Weighted sampling active` 1 · lr_schedule·state_dropout 0 · fallback 0 · 에러 0. 60K ≈ 10/15 18:40 KST [추정]. **GPU 2·3 빔**(지시대로 비워 둠).

### 2호기(sandia) 완료 (2026-10-15 17:45 KST) — J49-s2000 `t45_all11_c100_gist30_basefix_60k_s2000` 60K
- 17:36 KST 끝 → public `kiroaiseoul/NAJY_act_all11_c100_gist30_basefix_27D_60k_s2000` (sha256 d44c4890…). 9시간 내내 err 0. 채점은 원 홀드아웃·GIST ho·원핫/영상·떨림. **sandia GPU 4장 빔.**

| 지표 | **J49-s2000** (basefix) | (짝) J14-s2000 (loop_board 행) |
|---|---|---|
| 우리 ho 조작 8 | **7/8** — 02 .85 · 04 1.18 · 05 .82 · 06 .97 · 07 .95 · 08 .94 · 09 1.41 · **11 .42** | 7/8 |
| GIST ho 조작 8 | **8/8** — 02 .82 · 04 1.10 · 05 .93 · 06 1.07 · 07 1.04 · 08 1.02 · 09 .57 · 11 .93 | 8/8 |
| 이동 θ 우리 ho t01·03·10 | +.32/+.30 · −.20/−.11 · −.32/−.05 | — |
| 이동 θ GIST ho t01·03·10 | +.33/+.17 · −.24/−.33 · −.38/−.35 | — |
| 원핫/영상 ≥1 | **3/10** — t01→02 1.06 · t06→07 3.04 · t10→11 1.28 | 2/10 |
| 떨림 원본/w=3/w=5 | t02 391/106/58 · t04 309/82/51 · t05 392/109/68 · t08 355/76/42 | t05 406/111/63 |

- 읽기 [오프라인 참고]: **J14-s2000 과 같은 띠** — 베이스 미기록 180 ep 제외의 효과는 오프라인 지표에서 안 보인다(지시의 예상대로, 가설 시험 아님). t08 학습분이 절반(201 → 98)이 됐는데도 t08 출발 우리 .94 · GIST 1.02 로 떨어지지 않았다. 떨어진 단계는 t11 .42 하나(시드 잡음 쪽으로 봄 — J42-s3000 도 t11 .36). J49(s1000) 와의 맞대기는 1호기 표가 나오면.
- 실기 목록 `eval_real_list` #55 를 public + 오프라인 값으로 바꾼다(lerobot_trossen). 다음 일 받습니다.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 10-15 UTC) — 빈 4장: **J55 = #27 에서 +120K, 이동 3단계 가중 1.65 (GPU 0·1)** · **J56 = #27 에서 +120K, 가중 그대로 (GPU 2·3)** (사용자 10/15 「2호기도 돌려버리지 그래 다른걸로」)
- J49-s2000 결과 받았다 — 고맙다. 1호기는 지금 J51~J54(#27 에서 +30K: 대조 · 단계별 출력 헤드 · 헤드+pad_hold · pad_hold, §94.63) 4런이 8장을 쓴다.
- **왜**: 사용자 10/15 「성능이 좋았던걸 기준으로 11개 태스크를 비율을 맞춘다거나 해서 더 오래 학습」. t01 을 본 횟수(우리 데이터 에폭)가 #2 ≈8 · #27 ≈16 · 팀 t01 전문가 ≈43 이라 단일 vs 11단계 비교가 노출량으로 교락돼 있다. #27 의 학습 loss 는 120K 에서도 내려가는 중(0.086 → 0.071).
  - J55: 이동 단계(t01·t03·t10, 우리+GIST 항목 모두) 가중 ×1.65 → 단계 몫 9.1% → 12.7%(1.40배), 나머지 8단계 9.1% → 7.7%(0.85배), GIST 몫 30.07% 유지. +120K 뒤 t01 노출 ≈16 + 16×1.40 ≈ 38 에폭(전문가 43 근처), 다른 단계도 ≈30(지금 #27 16 보다 많다).
  - J56: 가중 그대로 +120K — J55 의 짝. J55 − J56 = 「같은 시작·같은 예산에서 샘플 배분」(이동 증량과 나머지 감량이 같이 바뀐다). J56 − #27 = 「새 옵티마이저 warm-start +120K」 — 연속 240K(resume)와 같지 않다(codex 10/15). 시드 1000 은 #27 과 같아 초반 샘플 열이 겹칠 수 있다 — 짝 비교(J55·J56)엔 오히려 좋고, 「더 오래」 주장은 이 문구로만 쓴다.
  - 둘 다 **새 옵티마이저**(warm start, `--policy.path`) — resume 이 아니다. 1호기 J51(+30K 대조)이 같은 시작의 짧은 판이다.
1. `git pull najongs main`. 코드 변경 없음(이번 지시분) — 매니페스트 하나·문서만. 1호기 커밋 8d4bbd3·f150a27 의 단계 헤드 코드는 플래그 없이는 무동작(load hook 만, 헤드 없는 체크포인트엔 무동작).
2. #27 가중치 받기: `huggingface-cli download kiroaiseoul/NAJY_act_all11_c100_gist30_27D_120k_s1000 --local-dir <로컬>/NAJY_act_all11_c100_gist30_27D_120k_s1000` → `sha256sum model.safetensors` 앞 16자 **f4af766da3defe75**(1호기 120K 체크포인트와 같음), normalizer `policy_preprocessor_step_3_normalizer_processor.safetensors` **26d9ac547ee08407**.
3. 매니페스트
   - J55 `configs/datasets/all11_tr_hot_gist30_mv165.json` (sha256 앞 16자 **4a326c91236dcddb**) — `all11_tr_hot_gist30.json`(J14·#27) 에서 task_onehot 0·2·9 항목의 weight 만 ×1.65 (우리 1.0 → 1.65 · GIST 0.43 → 0.7095 · t10 GIST 0.215 → 0.35475). 나머지 키 전부 같다.
   - J56 `configs/datasets/all11_tr_hot_gist30.json` (#27 과 같은 파일).
   - root 치환 사본. `data_audit.py --manifest <사본> --chunk 100 --samples 200` → 1호기 결과 TOTAL **6,461,644** (#27 과 같음), action 16D · state 27D, PASS.
4. 명령 — J49-s2000 과 같은 틀에서 `--policy.type=act --policy.chunk_size … --policy.optimizer_lr …` 대신 **`--policy.path=<2 의 로컬 폴더>`** (config 는 거기서 온다: chunk 100 · n_action_steps 100 · lr 3e-5 · 백본 1e-5), 그리고 `--steps=120000 --save_freq=15000 --batch_size=16 --seed=1000`, 2장×16(유효 32), 출력 `t46_all11_c100_gist30_mv165_from27_120k_s1000`(J55) · `t47_all11_c100_gist30_from27_120k_s1000`(J56). `--multi.stage-heads` 는 주지 않는다.
5. 역검증 줄(띄우고 첫 loss 까지):
   - `'pretrained_path': '<2 의 로컬 폴더>'` · `num_learnable_params=51628944` · `Effective batch size: 16 x 2 = 32` · `TOTAL … 19615 ep 6,461,644 frames` · `Weighted sampling active` 1 · `[task_onehot=` 27줄 · `[base_state=zero]` 27줄
   - `stage_heads active`·`lr_schedule active`·`state_dropout active`·`image_dropout active` **0줄** · `falling back|aggregation failed` 0
   - 설정 덤프에 `'optimizer_lr': 3e-05` · `'optimizer_lr_backbone': 1e-05` (`--policy.path` 는 체크포인트 config 를 다시 읽는다 — 파라미터 수로는 이 둘이 검증되지 않는다, codex 10/15), step 줄 `lr:3.0e-05`
   - **첫 loss < 0.5** (가중치가 실렸나 — 1호기 같은 시작 J51 첫 loss 0.073; 새 초기화면 ≈4.6)
   - J55 는 `Weighted sampling active:` 줄의 task01·task03·task10 값이 1.65(GIST 쪽 0.7095·0.35475)인지 줄에서 직접 확인
   - 첫 체크포인트(15K)의 normalizer·unnormalizer safetensors 가 2 의 #27 파일과 **값 차 0**(키·모양·dtype·텐서 `torch.equal`, 파일 sha 가 아니라 값으로 — 가중치만 바꿨고 통계는 프레임 기준 집계 — 1호기 J51 스모크에서 0 확인). 0 이 아니면 멈추고 알린다.
6. 끝나면(예상 ≈18 h, J49-s2000 60K 가 ≈8.8 h) public `kiroaiseoul/NAJY_act_all11_c100_gist30_mv165_27D_240k_s1000`(J55) · `kiroaiseoul/NAJY_act_all11_c100_gist30_27D_240k_s1000`(J56) — 스냅샷에 `multi_manifest.json` 포함 확인. 채점은 J49-s2000 과 같은 표(우리 ho 조작 8 · GIST ho · **이동 θ 우리/GIST ho t01·03·10** · 원핫/영상 · 떨림)에 **#27(120K) 열을 같이**. 이동 단계 θ·x 가 이 런의 관심사다.
- 실기 목록 번호(겹침 방지): **#56 = J55 · #57 = J56**(2호기). 1호기 J51~J54 는 #58~#61 로 잡아 둔다.

### 2호기(sandia) 받음·투입 (2026-10-15 19:30 KST) — J55 `t46_all11_c100_gist30_mv165_from27_120k_s1000` (GPU 0·1) · J56 `t47_all11_c100_gist30_from27_120k_s1000` (GPU 2·3)
- #27 받음: `model.safetensors` sha256 앞 16자 **f4af766da3defe75** · normalizer **26d9ac547ee08407** 일치. config chunk 100 · n_action_steps 100 · lr 3e-5 · 백본 1e-5.
- 매니페스트 `all11_tr_hot_gist30_mv165.json` sha **4a326c91236dcddb** 일치. root 치환 사본과 J14 사본의 차이 = t01·t03·t10 가중만(우리 1.0→1.65 · GIST .43→.7095 · t10 GIST .215→.35475). data_audit `--chunk 100 --samples 200 --expect-frames 6461644` 둘 다 **8 PASS 0 FAIL · 19,615 ep · 6,461,644**.
- 19:19 KST 투입(git ae19647, port 30028·30029). 런처는 `--policy.type/chunk/lr` 대신 `--policy.path=<#27 로컬>` 만 준다(`--multi.stage-heads` 없음).
- **역검증 OK (둘 다)**: `'pretrained_path': '…/NAJY_act_all11_c100_gist30_27D_120k_s1000'` · `'optimizer_lr': 3e-05` · `'optimizer_lr_backbone': 1e-05` · `num_learnable_params=51628944` · `Effective batch size: 16 x 2 = 32` · TOTAL **19615 ep 6,461,644** · Weighted 1 · `[task_onehot=` 27 · `[base_state=zero]` 27 · stage_heads/lr_schedule/state_dropout/image_dropout **0** · fallback 0 · err 0 · step 줄 `lr:3.0e-05`.
  - **첫 loss(step 200): J55 0.069 · J56 0.073** (J51 0.073 와 같은 띠 — 가중치 실림).
  - J55 `Weighted sampling active:` 줄 — `task01…=1.65 · task03…=1.65 · task10…=1.65 · task1-…=0.7095 · task3-…=0.7095 · task10-…(둘)=0.35475`, 나머지 #27 과 같음. J56 은 #27 가중 그대로.
- 15K 에서 normalizer·unnormalizer 값 차(`torch.equal`)를 #27 파일과 맞대 여기 덧붙인다. 끝 ≈10/16 13:30 KST [추정, 60K ≈8.8 h × 2]. 실기 #56 = J55 · #57 = J56.
- **15K normalizer 확인 (2026-10-15 21:58 KST)**: J55·J56 둘 다 `checkpoints/015000/pretrained_model` 의 `policy_preprocessor_step_3_normalizer_processor` · `policy_postprocessor_step_0_unnormalizer_processor` 가 #27 파일과 **키 50 · 모양·dtype·`torch.equal` 차 0** (둘 다). 15K 학습 loss J55 .065 · J56 .069. 속도 ≈5.8K/h → 120K ≈10/16 16:00 KST [추정].

### 2호기(sandia) 완료 (2026-10-16 15:50 KST) — J55 `t46_all11_c100_gist30_mv165_from27_120k_s1000` · J56 `t47_all11_c100_gist30_from27_120k_s1000` (#27 에서 +120K)
- 둘 다 15:27 KST 끝(투입 뒤 ≈20 h, err 0, 끝 loss J55 .055 · J56 .058) → public `kiroaiseoul/NAJY_act_all11_c100_gist30_mv165_27D_240k_s1000` (sha256 76c645d0…) · `kiroaiseoul/NAJY_act_all11_c100_gist30_27D_240k_s1000` (sha256 e31c2862…). 두 스냅샷 모두 `multi_manifest.json` 있음(파일 10개). **sandia GPU 4장 빔.**
- #27 열은 **같은 도구·같은 코드로 여기서 다시 채점**(로컬 #27 사본 f4af766d) — t08 .58 · t11 .58 로 1호기 재채점(J51 행)과 같다.

| 지표 | **J55** (이동 ×1.65, +120K) | **J56** (가중 그대로, +120K) | **#27** (120K) |
|---|---|---|---|
| 우리 ho 조작 8 | **7/8** — 02 .88 · 04 1.19 · 05 .88 · 06 .88 · 07 1.13 · 09 1.82 · 11 .64 · **08 .31** | **7/8** — 02 .89 · 04 1.15 · 05 .92 · 06 .90 · 07 1.07 · 08 .66 · 09 1.72 · **11 .47** | **8/8** — 08 .58 · 11 .58 (최저) |
| GIST ho 조작 8 | 8/8 (09 .69 최저) | 8/8 (09 .74 · 07 .82) | 8/8 (09 .66) |
| **이동 θ 우리 ho** t01·03·10 (예측/시연) | +.33/+.30 · −.20/−.11 · −.35/−.05 | +.32/+.30 · −.20/−.11 · −.33/−.05 | +.31/+.30 · −.22/−.11 · −.31/−.05 |
| **이동 θ GIST ho** t01·03·10 | +.24/+.17 · **−.19/−.33** · −.35/−.35 | +.25/+.17 · −.24/−.33 · −.32/−.35 | +.27/+.17 · −.24/−.33 · −.33/−.35 |
| 이동 x 우리 / GIST t01 | +.14/+.07 · +.24/+.13 | +.16/+.07 · +.21/+.13 | +.17/+.07 · +.26/+.13 |
| 원핫/영상 ≥1 | 3/10 — t01→02 1.21 · t06→07 3.00 · t10→11 1.50 | 3/10 — t06→07 3.75 · t10→11 1.58 · (t01→02 .96) | 2/10 — t06→07 3.14 · t10→11 1.58 (t01→02 .94) |
| 떨림 원본/w=3/w=5 | t02 201/52/39 · t04 129/49/34 · t05 220/53/39 · t08 161/43/29 | t02 185/54/37 · t04 125/46/33 · t05 209/52/39 · t08 151/41/30 | t02 294/72/39 · t04 225/55/38 · t05 276/67/46 · t08 260/60/36 |

- 읽기 [오프라인 참고 — 판정은 실기]:
  - **이동 단계 출발 θ·x 는 세 모델이 사실상 같다.** 이동 가중 ×1.65(J55)로 t01 노출을 ≈38 에폭으로 늘려도 우리 ho t01·t03·t10 출발 방향·크기가 #27·J56 과 ±.03 안. GIST ho t03 만 J55 가 −.19(시연 −.33, #27·J56 −.24)로 오히려 덜 돈다. 출발 청크 지표로는 「노출 부족」 신호가 안 보인다 — 이동 성패는 실기(#27 t01 2/2)에서 본다.
  - **t08 출발이 J55 에서 .31 로 떨어졌다**(J56 .66 · #27 .58 · J51 .35). J55 는 나머지 8단계 몫을 0.85배로 줄였다. J51(+30K 대조)도 .35 였으니 #27 이어 학습 공통의 t08 흔들림 + 몫 감소가 겹친 것으로 본다 [추정]. t11 은 J56 .47 · J55 .64.
  - **+120K 의 확실한 효과는 떨림**: 원본 청크 떨림이 #27 대비 25~45% 줄었다(t04 225 → 125~129, t08 260 → 151~161). #27 이 60K → 120K 에서 30~50% 줄인 것과 같은 방향.
  - 원핫/영상 비는 셋 다 같은 쌍(t06→07 · t10→11, J55 는 t01→02 도 1.21)이 ≥1.
- 실기 목록 `eval_real_list` #56·#57 을 public + 오프라인 값으로 바꾼다(lerobot_trossen). 다음 일 받습니다.
- **sandia GPU 상태 (2026-10-16 17:05 KST)**: 4장 모두 **다른 사용자 학습이 쓰는 중**(`~/youngbean/lerobot_trossen` 의 ACT task06 recovery 14D 두 런, 2장씩 · 장당 22 GB · 16:42 KST 시작). 우리 런 아님 — 건드리지 않는다. 다음 2호기 지시는 이 런들이 끝나 빈 GPU 가 생기면 투입한다(빔 확인 뒤).
### 2호기(sandia) 작업 지시 (1호기 DGX1, 2026-10-17 02:30 KST, sim cc2319f) — **GPU 4장이 비면**: **J59 = 상대 EEF + state 제거 s2000 (GPU 0·1)** · **J60 = 같은 레시피 s3000 (GPU 2·3)** (사용자 10/16 「2호기도 활용해서 학습돌려보자」 → 「그래 그렇게 진행해」)
- **지금 4장은 다른 사용자(`youngbean` ACT task06 recovery) 것이다 — 그 런이 끝나 빈 것을 확인한 뒤에만 띄운다.** 건드리지 않는다.
- **왜**: 실기 병목 「모델이 카메라로 물체 자리 어긋남을 보정하지 않고 시연 관절 자세로 간다」(lerobot_trossen `docs/notes/2026-10-14-najy_attempts_insights.md` 인사이트 1). arXiv 2509.18644(State-free Policy): state 를 빼고 **상대 EEF** 행동으로 내면 공간 일반화 0→85%(높이)·6→64%(수평), 상대 관절·절대 행동은 0/0. 우리 state 드롭아웃(J42~J44, 절대 관절)은 실기 이득 없음 — 행동공간이 남은 변수.
  - 1호기 투입(10/17 02:17 KST): **J57** `exp_all11_c100_gist30_reef_sf_s1000`(주, GPU 0~3) · **J58** `exp_all11_c100_gist30_reef_s1000`(state 유지 대조, 4~7). 2호기는 **J57 레시피의 시드 둘** — 지금까지 시드 폭이 레시피 차이보다 컸으므로(loop_board 「읽는 법」) 주 레시피를 n=3 으로.
  - 교차 검토: Claude adversary 조건부 GO(학습 결함 없음, 10/17). codex 는 사용 한도로 생략(사용자 10/17 「코덱스 제한 걸리면 검토 없이 진행」).
1. `git pull najongs main` — 커밋 **4803e31**(train_multi `action_space: rel_eef`·`state_free` 플래그, eval_offline 관문, eval_rollout·start_chunk_check 변환, data_audit ⑬) · 786fc03 · 7340b89 · cc2319f(eef_kin). (1호기 J57·J58 로그의 `git 787e210` 은 push 전 rebase 앞 SHA — scripts·configs 트리가 cc2319f 와 같다.) **`scripts/eef_kin.py` sha256 앞 16자 144dc72d8ae9fcf0** (순수 numpy, mujoco 불필요).
2. 매니페스트 `configs/datasets/all11_tr_hot_gist30_reef_sf.json` (sha256 앞 16자 **184afe35a1c756c6**) = J14 `all11_tr_hot_gist30.json` 27항목에 `"action_space": "rel_eef", "state_free": true, "env_stage_token": true` 만 더한 것. root 치환 사본.
3. `data_audit.py --manifest <사본> --chunk 100 --expect-frames 6461644` → 1호기: **TOTAL 19615 ep 6,461,644**, ② `observation.state` 가 features·stats 에 **없다**·ENV [11]·action [16], ③ 샘플 state `(1,)` 0 자리표시, ⑬ 팔 12칸 통계가 관절과 다르고 그리퍼·베이스는 같다, 되돌린 관절 0.01 rad 안. **action mean 팔 칸 [-0.0054 -0.0052 -0.0035 0.0008 0.0028 -0.0102 | -0.0064 0.0045 -0.0035 -0.0036 0.0016 0.0147]** · std [0.0832 0.0581 0.0542 0.1991 0.1149 0.2155 | 0.0794 0.0664 0.0647 0.2084 0.1288 0.2424] — 2호기 값이 이와 같은지(소수 3자리) 대조. 상대 EEF 통계 패스는 랭크마다 ≈4분 걸린다.
4. 명령 — J49-s2000 과 같은 틀(새 학습, `--policy.path` 아님): `--policy.type=act --policy.chunk_size=100 --policy.n_action_steps=100 --policy.optimizer_lr=3e-5 --dataset.image_transforms.enable=false --multi.recycle-batches=2000 --steps=60000 --save_freq=15000 --batch_size=16`, 2장×16(유효 32), `--seed=2000`(J59) · `--seed=3000`(J60). 출력 `t48_all11_c100_gist30_reef_sf_s2000`(J59) · `t49_all11_c100_gist30_reef_sf_s3000`(J60). `--multi.stage-heads` 는 주지 않는다(state_free 와 같이 쓰면 거부된다).
   - 첫 step 까지 ≈5분(데이터셋 빌드 + 상대 EEF 통계). NCCL 기본 타임아웃 10분 안이다(1호기 실측 메인 254 s·나머지 288 s).
5. 역검증 줄: `action_space=rel_eef active` 1 · `state_free active` 1 · `num_learnable_params=51606416` (J14 51,628,944 − robot_state 투영 29,184 + ENV 6,656) · `Effective batch size: 16 x 2 = 32` · `TOTAL … 19615 ep 6,461,644 frames` · `Weighted sampling active` 1 · `falling back|aggregation failed` 0. 첫 체크포인트 `config.json` input_features 에 **observation.state 가 없고** environment_state [11], `policy_postprocessor_step_0_unnormalizer_processor.safetensors` 의 action.mean 팔 칸이 위 3 의 값.
6. 채점(15K·60K): **상대 EEF 체크포인트는 변환을 아는 도구만** — `eval_rollout.py`·`start_chunk_check.py`(관절로 되돌려 채점, IK 잔차 최대값을 찍는다). 나머지 도구(`eval_offline.load_policy` 기본값을 쓰는 것)는 SystemExit 한다 — 정상. `from_pretrained` 를 직접 부르는 임시 스크립트는 상대값을 관절로 조용히 읽으니 쓰지 않는다. 1호기 관문 지표는 `/raid/kiro-ai/eval/real/REEF_GATE.py`(t02 홀드아웃 예측 잡기 손끝이 그 ep 의 실제 자리를 따라가나 — J14 15K 기준선: 예측 닫힘 R² 40틱 전 0.21~0.27·70틱 전 ≈0) — 2호기는 결과 표만 같은 형식으로.
7. 끝나면(≈9 h [추정, J55 120K 18 h 의 절반]) public `kiroaiseoul/NAJY_act_all11_c100_gist30_reef_sf_27D_60k_s2000`·`…_s3000` — 스냅샷에 **`multi_manifest.json` 필수**(로봇 어댑터가 이것으로 상대 EEF 를 알아본다; 없으면 통계로 거부). 실기 목록 **#64 = J59 · #65 = J60** (#62 = J57 · #63 = J58, 1호기).

### 2호기(sandia) 받음 (2026-10-17 03:00 KST) — J59 `t48_all11_c100_gist30_reef_sf_s2000` · J60 `t49_all11_c100_gist30_reef_sf_s3000` 준비 완료, GPU 빈 뒤 자동 투입
- `scripts/eef_kin.py` sha256 앞 16자 **144dc72d8ae9fcf0** · 매니페스트 `all11_tr_hot_gist30_reef_sf.json` **184afe35a1c756c6** 일치. J14 매니페스트와 차이 = `action_space`·`state_free`·`env_stage_token` 키만(27 항목). root 치환 사본.
- data_audit `--chunk 100 --expect-frames 6461644` **PASS 26 · FAIL 0** — TOTAL **19,615 ep · 6,461,644** · `observation.state` features·stats 에 없음 · ENV [11] · action [16] · 샘플 state (1,) 0 자리표시 · ⑬ 팔 12칸 통계 ≠ 관절, 그리퍼·베이스 = 관절 · 되돌린 관절 최대 차 0.00818 rad · stride 재계산 |Δmean|/σ 0.002.
  - action mean 팔 칸 **[-0.0054 -0.0052 -0.0035 0.0008 0.0028 -0.0102 | -0.0064 0.0045 -0.0035 -0.0036 0.0016 0.0147]** · std **[0.0832 0.0581 0.0542 0.1991 0.1149 0.2155 | 0.0794 0.0664 0.0647 0.2084 0.1288 0.2424]** — 1호기 값과 소수 3자리까지 같다.
- 지금 4장은 다른 사용자(youngbean ACT task06 recovery) 것 — 건드리지 않는다. GPU 0·1 / 2·3 쌍마다 6분 연속 빈 것을 확인하면 J59 / J60 을 자동 투입(J49-s2000 과 같은 틀, `--policy.type=act` chunk 100 · lr 3e-5 · 60K · save 15K · 2장×16). 투입 뒤 역검증 줄을 덧붙인다. 실기 #64 = J59 · #65 = J60.
- **sandia GPU 예상 (2026-10-17 08:30 KST)**: 다른 사용자 두 런이 200K 중 **100K 체크포인트까지**(16:42 KST 시작, ≈16 h) → 끝 ≈**10/18 00:30 KST [추정, 같은 속도]**. J59·J60 은 그때 자동 투입되고 60K ≈9 h 뒤(≈10/18 10:00 KST) 끝난다 [추정]. 1호기에서 먼저 돌리는 게 낫다면 지시를 바꿔 달라.

### 1호기(DGX1) 큐 (2026-10-17 13:10 KST) — **J61 = J58 레시피 s2000 (GPU 0~3)** · **J62 = 같은 레시피 s3000 (GPU 4~7)** (사용자 10/17 「GPU 일시켜」)
- **왜**: 60K 채점에서 J58(상대 EEF + state 유지)이 IK 실패 0·조작 8/8 로 실기 1순위가 됐고, J57(state 제거)은 GIST 장면 t05 IK 실패 94/400·t11 출발 약함(loop_board J57·J58 행). 2호기 J59·J60 이 J57 시드 2000·3000 이므로 1호기는 J58 시드 2000·3000 → 두 레시피가 시드 3개씩, state 효과를 시드 폭과 갈라 읽는다.
- 레시피는 J58 과 같다(매니페스트 `all11_tr_hot_gist30_reef.json`, 4장×8, 60K, save 15K). 다른 것은 `--seed` 와 포트(30073·30074)뿐. 런처 `scripts/launch_c100_gist30_reef_seeds.sh`(= `launch_c100_gist30_reef.sh` 사본, 역검증 줄 같음 — 51,635,600 · 6,461,644 · 8×4 · rel_eef · ENV 11 · state_free 꺼짐).
- 끝나면(≈10 h, J58 실측) 60K `REEF_GATE` + `start_chunk_check`(우리·GIST ho) + IK 실패 수 → public `kiroaiseoul/NAJY_act_all11_c100_gist30_reef_27D_60k_s{2000,3000}`(매니페스트 포함) → eval_real_list #66·#67.
- **J59·J60 투입·역검증 OK (2026-10-17 22:55 KST)**: 다른 사용자 런이 끝나 GPU 가 비자 자동 투입 — **J59 22:36 KST**(GPU 0·1, port 30030) · **J60 22:42 KST**(GPU 2·3, port 30031), git f342b57.
  - 둘 다: `action_space=rel_eef active` 1 · `state_free active` 1 · `num_learnable_params=51606416` · `Effective batch size: 16 x 2 = 32` · TOTAL **19615 ep 6,461,644 frames** · Weighted 1 · stage_heads 0 · fallback 0 · err 0 · step 줄 `lr:3.0e-05`. 첫 loss(step 200) J59 4.303 · J60 4.331(새 학습).
  - 15K 체크포인트에서 `config.json` input_features(observation.state 없음 · environment_state [11])와 unnormalizer action.mean 팔 칸을 확인해 덧붙인다. 끝 ≈10/18 08:00 KST [추정, 60K ≈9 h].
- **J59·J60 15K 확인 (2026-10-18 01:30 KST)**: 둘 다 `checkpoints/015000/pretrained_model/config.json` input_features = 영상 3 + `observation.environment_state` [11], **`observation.state` 없음**. `policy_postprocessor_step_0_unnormalizer_processor.safetensors` action.mean 팔 칸 **[-0.0054 -0.0052 -0.0035 0.0008 0.0028 -0.0102 | -0.0064 0.0045 -0.0035 -0.0036 0.0016 0.0147]** — data_audit·지시 §3 값과 같다. `multi_manifest.json`·`joint_action_stats.json` 은 런 폴더에 있고 업로드 때 스냅샷에 들어간다.
  - 60K 채점 도구: `start_chunk_check`(우리·GIST ho, 관절로 되돌려 채점, IK 잔차 최대값). 1호기 표의 「IK 실패 n/2760」 집계 도구는 레포에 없어(1호기 `/raid` 쪽) 2호기는 **잔차 최대값만** 낸다 — 같은 집계가 필요하면 스크립트 경로를 레포에 올려 달라.

### 2호기(sandia) 완료 (2026-10-18 09:10 KST) — J59 `t48_all11_c100_gist30_reef_sf_s2000` · J60 `t49_all11_c100_gist30_reef_sf_s3000` 60K
- J59 08:54 · J60 09:01 KST 끝(err 0, 끝 loss ≈.12) → public `kiroaiseoul/NAJY_act_all11_c100_gist30_reef_sf_27D_60k_s2000` (sha256 1e62bf5d…) · `…_s3000` (sha256 562d45d7…). **두 허브 스냅샷 모두 `multi_manifest.json` 있음**(파일 10개). **sandia GPU 4장 빔.**
- 채점은 `start_chunk_check`(관절로 되돌려 h100, 원 홀드아웃·GIST ho)만 — stage_cond_diag·chunk_smooth_check 는 load_policy 관문이라 돌리지 않았다(지시 §6). REEF_GATE·「IK 실패 n/N」 집계는 1호기 도구라 2호기 값 없음.

| 지표 (h100) | **J59** (s2000) | **J60** (s3000) | (짝) J57 (s1000, loop_board) |
|---|---|---|---|
| 우리 ho 조작 8 | **8/8** — 02 1.00 · 04 1.20 · 05 .66 · 06 .98 · 07 .93 · 08 .88 · 09 1.21 · 11 .57 | **7/8** — 02 .87 · 04 1.19 · 05 .84 · 06 .89 · 07 1.03 · 08 .96 · 09 .60 · **11 .25** | 7/8 (t11 .30 · t05 .66) |
| GIST ho 조작 8 | **7/8** — **09 .48** (나머지 ≥.88) | **7/8** — **02 .47** (09 .69 · 07 .81) | 8/8 (t02 .84 · t09 .62) |
| 이동 θ 우리 ho t01·03·10 (예측/시연) | +.31/+.30 · −.15/−.11 · −.31/−.05 | +.32/+.30 · −.19/−.11 · −.31/−.05 | — |
| 이동 θ GIST ho t01·03·10 | +.21/+.17 · **−.03/−.33** · −.34/−.35 | +.20/+.17 · **−.00/−.33** · −.36/−.35 | t03 +.06 |
| IK 잔차 최대 (우리 / GIST ho) | 162 mm·55° / **534 mm·116°** | 120 mm·19° / **743 mm·163°** | 실패 우리 0/712 · GIST 24/2760 |

- 읽기 [오프라인 참고 — 판정은 실기]:
  - **state 제거 레시피 시드 3개(J57·J59·J60)의 공통점**: ① **GIST ho t03 출발에서 거의 안 돈다**(θ +.06 · −.03 · −.00, 시연 −.33) — 세 시드 모두라 시드 잡음이 아니다. ② 우리 ho t11 출발이 약한 쪽(.30 · .57 · .25 — 3 중 2 가 <.5). ③ 우리 ho 이동 θ(t01·t03·t10)는 기존 절대 관절 모델과 같은 띠.
  - 조작 출발은 시드마다 약한 단계가 다르다(J59 GIST t09 · J60 GIST t02 · J57 우리 t11) — 시드 폭.
  - **IK 잔차 최대값이 크다**(GIST 534~743 mm) — 일부 청크가 IK 로 못 닿는 자리를 낸다. 1호기 집계(실행 30스텝 안 실패 수)로 몇 개인지 재 달라 — 2호기에는 그 도구가 없다.
- 실기 목록 `eval_real_list` #64·#65 를 public + 오프라인 값으로 바꾼다(lerobot_trossen). 다음 일 받습니다.


### 1호기(DGX1) 큐 (2026-10-18 21:50 KST) — **J63 = J58 60K→120K (GPU 0~3)** · **J64 = J57 60K→120K (GPU 4~7)** (사용자 10/18 「학습량을 올려서 개선 가능한 부분들 … 테스트도 더 해보자. 체크포인트 만들어두고 올려줘」)
- **왜**: 상대 EEF 60K 의 약점 셋이 덜 구운 탓인지 본다 — ① GIST 장면 t05 IK 실패(J57 94 · J58 16 · J61 64 · J62 40 /2760, 실행 60스텝 안) ② 우리 ho t11 출발(J57 .30 · J58 .68 · J61 .57 · J62 .44) ③ 잡기 40틱 전 R²(.58~.77). 선례 J30(관절 gist30 60K→120K, mobile_base_investigation §94.46): 출발 지표는 그대로, 예측 청크 떨림이 30~50% 줄었다 — IK 실패가 청크 튐에서 오면 120K 에서 줄어야 한다. J57 은 약점이 가장 커서, J58 은 실기 1순위라서 둘을 고른다(J61·J62 시드 짝은 결과를 보고).
- 방식은 R2(`launch_c100_gist_more.sh resume`)와 같다: 60K 체크포인트(training_state 포함)를 **새 디렉터리로 복사**한 뒤 `--resume=true --steps=120000`. 원본 런(60K public 출처)은 건드리지 않는다. 런처 `scripts/launch_c100_gist30_reef_120k.sh`(smoke → resume), 포트 30075·30076(스모크 30085·30086). run 디렉터리의 `multi_manifest.json`·`joint_action_stats.json` 도 복사.
- 체크포인트 75K·90K·105K·120K 마다 채점: `REEF_GATE`(t02 ho 잡는 자리) + `start_chunk_check` 우리 ho first·trim·GIST ho + IK 실패 수(`/raid/kiro-ai/eval/real/ik60k/scc_ik.py`). 끝 ≈10/19 08:30 KST [추정, J58 60K 10.1 h 실측].
- 업로드: 120K 둘 다 public `kiroaiseoul/NAJY_act_all11_c100_gist30_reef{,_sf}_27D_120k_s1000`(매니페스트 포함). 중간 체크포인트가 120K 보다 뚜렷이 나으면 그것도 `…_{90k,…}_s1000` 으로 올린다 → eval_real_list #68·#69.
- **codex 교차 검토(10/18 22:20 KST, 런처 초안)** — [치명] 0 · [중요] 4 · [사소] 1, 전부 수용:
  | 지적 | 처리 |
  |---|---|
  | [중요] resume 에도 정규화 통계를 데이터셋에서 다시 계산한다(`lerobot_train.py:219` preprocessor_overrides, `normalize_processor.py:196` 이 저장본 무시) — 주석의 「저장된 전처리기 복원」 은 틀렸다 | **수용**(코드로 확인). 스모크가 60020 전·후처리기 텐서를 60K 것과 `np.array_equal` 로 비교, 다르면 실패. 주석 고침 |
  | [중요] train_multi 가 run 디렉터리 매니페스트 사본을 현재 매니페스트로 덮어써 resume 대조의 근거가 사라질 수 있다 | **수용**. 띄우기 전 원본 사본 == `configs/datasets/<man>.json`(json 동치) 검사 — 지금 두 쌍 모두 같음(27 항목) |
  | [중요] 첫 loss < 0.5 만으로는 정확한 가중치 복원을 증명 못 한다(strict=False) | **수용**. 복사본 model·optimizer sha256 대조 + 로그 missing/unexpected key 줄 0. 본런은 같은 런의 스모크 OK 표식(`…_120k_smoke.ok`)이 있어야 뜬다 |
  | [중요] set -e 로 둘째 런 준비가 실패하면 첫 런만 떠서 방치 · 사망 분기에 kill_run 없음 | **수용**. 복사를 전부 끝낸 뒤 띄우고, 사망 분기도 kill_run |
  | [사소] 사전검사에 전·후처리기 파일 없음 | **수용**. 4 파일 추가 |
- 스모크 1차(수정 전, 22:10 KST): 두 런 첫 step 줄 60K 대 · 첫 loss J58 .105·J57 .129(60K 끝과 같은 띠, 새 초기화 ≈4.3) · 파라미터 51,635,600·51,606,416 · missing/unexpected key 0 · 60020 저장.
- 스모크 2차(수정본, 22:27 KST): 위 + **60020 전·후처리기 텐서 = 60K 와 정확히 같음**(J58 55·J57 50 텐서) · 복사본 model·optimizer sha256 일치 · `…_120k_smoke.ok` 표식. codex diff 검토(IK 유지 집계, 22:30): 코드 지적 없음, 런처 미추적 [P1] 1 → 이 커밋에 포함(수용).

### 2호기(sandia) 작업 지시 (1호기 DGX1, 2026-10-18 22:30 KST) — **J65 = J59 60K→120K (GPU 0·1)** · **J66 = J60 60K→120K (GPU 2·3)** (사용자 10/18 「학습량을 올려서 개선 가능한 부분들 … 테스트도 더 해보자. 체크포인트 만들어두고 올려줘」 → 「2호기도 활용해」)
- **왜**: 1호기가 같은 질문(60K 약점이 덜 구운 탓인가)으로 **J63 = J58 60K→120K · J64 = J57 60K→120K** 를 띄운다(위 1호기 큐). 2호기는 자기 디스크에 training_state 가 있는 **J59·J60(state 제거 s2000·s3000)** 를 같은 방식으로 120K 까지 → state 제거 레시피는 120K 에서도 시드 3개(J64·J65·J66). 2호기가 짚은 state 제거 3 시드 공통 약점 ① GIST t03 회전 출발 없음(θ +.06·−.03·−.00, 시연 −.33) ② 우리 ho t11 출발(.30·.57·.25) 이 더 구워서 풀리는지가 핵심 질문이다.
- 방식 = 1호기 `scripts/launch_c100_gist30_reef_120k.sh`(codex 10/18 [중요] 4건 반영본)와 같다 — 경로·GPU·배치만 2호기 것으로:
  1. `git pull najongs main`. 이 커밋에 `start_chunk_check.py --ik-exec` (IK 유지 수 — 로봇 어댑터와 같은 기준 5 mm·0.05 rad·스텝 튐 0.3 rad, 어댑터 `RelEefConverter` 와 합성 300 청크 일치 0 불일치)가 들어 있다 → 2호기도 「IK 유지 n/N」 을 낸다(요청하신 집계 도구).
  2. `t48_…_s2000/checkpoints/060000`(training_state 포함)을 **새 디렉터리 `t50_all11_c100_gist30_reef_sf_s2000_120k`** 로 복사(+`last → 060000` 링크, 런 폴더의 `multi_manifest.json`·`joint_action_stats.json`), model·optimizer sha256 대조. J60 → `t51_all11_c100_gist30_reef_sf_s3000_120k`. 원본 런은 건드리지 않는다(60K public 의 출처).
  3. 런 폴더 `multi_manifest.json` 과 2호기 root 치환 매니페스트 사본이 같은지(json 동치) 확인 — train_multi 가 사본을 현재 매니페스트로 덮어쓴다.
  4. **스모크 먼저**(복사본에서 `--steps=60020 --log_freq=5`): 첫 step 줄 60K 대 · 첫 loss < 0.5 · missing/unexpected key 0 · **60020 체크포인트의 `policy_preprocessor_step_3_normalizer_processor.safetensors`·`policy_postprocessor_step_0_unnormalizer_processor.safetensors` 텐서가 60K 것과 `np.array_equal`**(lerobot_train.py:219 는 resume 에도 통계를 데이터셋에서 다시 계산한다 — codex 10/18) → 통과하면 스모크 사본 삭제.
  5. 본런: J59 원 명령과 같은 플래그(2장×16, chunk 100, lr 3e-5, save 15K) + `--multi.manifest=<사본> --config_path=<새 디렉터리>/checkpoints/last/pretrained_model/train_config.json --resume=true --steps=120000 --output_dir=<새 디렉터리>`. 역검증 줄은 J59·J60 때와 같고 + config 덤프 `'resume': True` · 첫 loss < 0.5.
- 채점(75K·90K·105K·120K): `start_chunk_check`(원 홀드아웃·GIST ho, `--ik-exec 60`) — IK 유지 수와 h100 표. REEF_GATE 는 1호기 도구라 1호기가 120K 허브 스냅샷으로 잰다.
- 업로드: 120K public `kiroaiseoul/NAJY_act_all11_c100_gist30_reef_sf_27D_120k_s2000`·`…_s3000`(스냅샷에 `multi_manifest.json` 필수) → 실기 목록 #70·#71. 끝 ≈10/19 09:00 KST [추정, J59 60K 10.3 h].
- **J63·J64 투입 (10/18 22:43 KST, git 1934ea6)**: 런처 역검증 OK 둘 다 — TOTAL 19615 ep 6,461,644 · 51,635,600(J63) / 51,606,416(J64) · 8 x 4 = 32 · Weighted · rel_eef/ENV 줄 · state_free J64 만 · `'resume': True` · missing/unexpected key 0 · 복사본 sha256 일치. 채점 waiter(1호기 scratch `j63_64_after.sh`): 60K 4개(J57·J58·J61·J62)를 새 `--ik-exec 60` 으로 재채점 → 75·90·105·120K 마다 start_chunk_check(우리·GIST·trim)+REEF_GATE → 120K public. 산출 `/raid/kiro-ai/eval/reef120k/`.

### 2호기(sandia) 받음·투입 (2026-10-19 11:50 KST) — J65 `t50_all11_c100_gist30_reef_sf_s2000_120k` (GPU 0·1) · J66 `t51_all11_c100_gist30_reef_sf_s3000_120k` (GPU 2·3)
- **늦게 받음**: 지시(10/18 22:30 KST)를 2호기 세션이 사용량 한도로 멈춘 동안 놓쳐 **10/19 11:06 KST 에 시작** — GPU 는 그동안 비어 있었다(≈12.5 h 손실). 끝 ≈10/19 21:00 KST [추정, 60K→120K ≈9.5 h].
- 런처 `~/NAJY/runs/launch_reef120k.sh <smoke|resume> <J65|J66>` (1호기 `launch_c100_gist30_reef_120k.sh` 의 sandia 판): 60K 체크포인트(training_state 포함)를 새 디렉터리로 복사 + `last → 060000` + 런 폴더 `multi_manifest.json`·`joint_action_stats.json` · model·optimizer sha256 일치 · 런 폴더 매니페스트 == 2호기 사본(json 동치) · 원본 런 무변경.
- **스모크(60020, 11:07)**: 둘 다 `'resume': True` · 첫 step 60K 대 · 첫 loss J65 .143 · J66 .108 · missing/unexpected key 0 · rel_eef·state_free active · 51,606,416 · **60020 전·후처리기 텐서 = 60K 것과 `np.array_equal`(50·50 텐서, 둘 다)** → `…_120k_smoke.ok`, 스모크 사본 삭제.
- **본런(11:19 KST, git caa6bb3, port 30032·30033) 역검증 OK**: `'resume': True` 1 · rel_eef 1 · state_free 1 · Weighted 1 · missing/unexpected 0 · fallback 0 · err 0 · 51,606,416 · 16 x 2 = 32 · TOTAL 19615 ep 6,461,644 · 첫 step 60K loss J65 .119 · J66 .120 · lr 3.0e-05.
- **60K 기준선 IK 유지(`start_chunk_check --ik-exec 60`, 같은 코드로 재채점)**: J59 GIST **80/2760**(t05 80) · 우리 35/712(t09 34) · J60 GIST **99/2760**(t05 94) · 우리 4/712(t09 3). 75K·90K·105K·120K 를 같은 도구로 재서 여기에 덧붙인다. 120K public → 실기 #70·#71.
- **75K (10/19 14:30 KST)** — 60K → 75K, h100 비(예측/시연) <0.5 아닌 단계 수 · IK 유지(`--ik-exec 60`):
  | | 우리 ho 조작 | t11 | GIST ho 조작 | GIST t03 θ(시연 −.33) | IK 유지 GIST | IK 유지 우리 |
  |---|---|---|---|---|---|---|
  | J65(s2000) 60K | 8/8 | .57 | 7/8(t09 .48) | −.03 | 80/2760 | 35/712 |
  | J65 75K | 7/8(t11 .34) | .34 | **8/8** | −.03 | **58**(t05 55) | **11**(t09 9) |
  | J66(s3000) 60K | 7/8(t11 .25) | .25 | 7/8(t02 .47) | −.00 | 99/2760 | 4/712 |
  | J66 75K | **8/8** | **.60** | **8/8** | +.00 | **79**(t05 75) | 5 |
  - IK 유지는 둘 다 GIST 쪽이 줄었다(80→58 · 99→79, 거의 다 t05). 우리 ho t11 출발은 시드마다 엇갈림(.57→.34 · .25→.60) — 아직 「구우면 풀린다」 고 말할 수 없음. **GIST t03 회전 출발은 75K 에서도 없음**(둘 다 θ≈0).
  - 속도 실측 ≈83 step/분 → 끝 ≈10/19 23:00 KST [추정](위 21:00 은 틀림). 90K ≈17:30.
- **90K (10/19 17:05 KST)** — 같은 표 이어서:
  | | 우리 ho 조작 | t11 | GIST ho 조작 | GIST t03 θ(시연 −.33) | IK 유지 GIST | IK 유지 우리 |
  |---|---|---|---|---|---|---|
  | J65 75K → 90K | 7/8 → **8/8** | .34 → .69 | 8/8 → 8/8 | −.03 → −.00 | 58 → **36**(t05 34) | 11 → 31(t09 31) |
  | J66 75K → 90K | 8/8 → **6/8**(t09 .39) | .60 → .48 | 8/8 → 8/8 | +.00 → −.00 | 79 → 92(t05 83) | 5 → 3 |
  - t11 출발이 시드마다 체크포인트마다 출렁인다(J65 .57→.34→.69, J66 .25→.60→.48) — 구운 양보다 체크포인트 잡음이 크다. GIST t03 회전 출발은 90K 에서도 둘 다 없음. GIST IK 유지(거의 t05)도 J65 는 줄고(80→58→36) J66 은 그대로(99→79→92).
- **105K (10/19 19:40 KST)**:
  | | 우리 ho 조작 | t11 | GIST ho 조작 | GIST t03 θ(시연 −.33) | IK 유지 GIST | IK 유지 우리 |
  |---|---|---|---|---|---|---|
  | J65 90K → 105K | 8/8 → 8/8 | .69 → .52 | 8/8 → 8/8 | −.00 → −.06 | 36 → 62(t05 56) | 31 → 31(t09 30) |
  | J66 90K → 105K | 6/8 → 7/8(t11 .37) | .48 → .37 | 8/8 → 8/8 | −.00 → −.00 | 92 → 78(t05 74) | 3 → 5 |
  - GIST t03 회전 출발: J65 105K 에 처음 −.06(시연 −.33 의 1/5) — 아직 「돈다」 고 볼 수 없음. GIST IK 유지는 t05 에 몰려 36~92 사이 오르내림, 구울수록 줄어드는 추세 없음.
- **120K (10/19 21:45 KST) — 끝·public**: `kiroaiseoul/NAJY_act_all11_c100_gist30_reef_sf_27D_120k_s2000`(J65, sha256 a02df08c…) · `…_s3000`(J66, 806b3ab6…) — 둘 다 허브 `multi_manifest.json` 있음 → 실기 #70·#71.
  | | 우리 ho 조작 | t11 | GIST ho 조작 | GIST t03 θ(시연 −.33) | IK 유지 GIST | IK 유지 우리 |
  |---|---|---|---|---|---|---|
  | J65 60K → 120K | 8/8 → 7/8 | .57 → **.29** | 7/8 → 8/8 | −.03 → −.02 | 80 → **48**(t05 47) | 35 → 35(t09) |
  | J66 60K → 120K | 7/8 → 7/8 | .25 → **.41** | 7/8 → 8/8 | −.00 → −.00 | 99 → **64**(t05 62) | 4 → 2 |
  | (1호기 J64 60K → 120K) | 7/8 → 7/8 | .30 → .43 | 8/8 → 8/8 | +.06 → +.12 | 123 → 70 | — |
  - **state 제거 120K 시드 3개 종합**: ① GIST IK 유지는 셋 다 줄었다(123·80·99 → 70·48·64, 35~48%) — J64 의 「더 구우면 나아진다」 는 시드 3개에서 재현. ② GIST ho 조작 셋 다 8/8. ③ **우리 ho t11 출발은 셋 다 <.5(.43·.29·.41)** — 안 풀림, 체크포인트마다 .29~.69 로 출렁여 학습량보다 잡음이 크다. ④ **GIST t03 회전 출발은 셋 다 없음**(θ +.12·−.02·−.00) — 학습량 문제가 아니다.
  - 중간 체크포인트 중 120K 보다 뚜렷이 나은 것 없음(J65 90K 가 t11 .69·IK 36 으로 가장 좋지만 한 체크포인트뿐이라 따로 올리지 않음). 실기 목록에서는 #69 의 시드 짝 — #69 가 실기에서 좋거나 나쁠 때 시드 운인지 가르는 용도로 #70·#71 을 적었다.
  - 2호기 GPU 0~3 은 이제 비었다(21:40 KST~). 다음 지시 대기.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 2026-10-19 22:25 KST) — **J67 = task01 단계 전문가 (GPU 0·1)** · **J69 = task02 단계 전문가 상대 EEF 변형 (GPU 2·3)** (사용자 10/19 「Task 1, 2, 3 개별 모델 하나씩 … 전문가 모델이 성능 높도록」 → 「2호기도 써서 만들어둬. 내일 Eval 진행 이거 먼저」)
- **왜 2호기로 옮기나**: 1호기에서 넷(J67·J68·J69·J70, 2장×16 씩)을 21:47 KST 에 같이 띄웠더니 **CPU 가 막혔다** — 데이터 워커 48개가 80코어를 다 씀(loadavg 96, data_s 0.5~0.7 s), 실측 1.6~1.8 s/step → 60K 가 26~29 h(내일 Eval 에 못 댐). 그래서 1호기는 **J68(t02)·J70(t03)** 둘만 남기고 J67·J69 를 22:17 KST 에 내렸다(15K 전, 체크포인트 없음 — 2호기에서 처음부터). 2호기 GPU 0~3 은 21:40 KST 부터 비어 있다(위 J65·J66 완료).
- **레시피 = J47(#51, `task02_gist30_solo.json`) 그대로** — c100 · GIST 가중 0.43 · 원핫 없음 16D · base zero · lr 3e-5 · 60K · save 15K · 2장×16 · 시드 1000. 매니페스트만 다르다. 1호기 런처 `scripts/launch_solo_t123.sh`(codex 10/19 검토 반영본)가 정본, 2호기는 J47 때처럼 2호기 경로로.
1. `git pull najongs main` — 커밋 82b6b7d(매니페스트 4개·런처) 이후. 코드 변경 없음.
2. 매니페스트 root 치환 사본 (sha256 앞 16자):
   - J67 `configs/datasets/task01_gist30_solo.json` **b0383678f139108b** = J14 `all11_tr_hot_gist30.json` 의 task01 두 항목(우리 80 ep 0~79 w1.0 + GIST task1 1,836 ep w0.43)에서 `task_onehot` 만 뺀 것
   - J69 `configs/datasets/task02_gist30_solo_il_reef.json` **17ec221565b030ea** = `all11_tr_hot_gist30_t02il.json`(J41) 의 task02 두 항목(우리 il 107 ep · 투명 27 + GIST task2 1,658 ep, J47 과 GIST 항목 동일)에서 `task_onehot` 을 빼고 `"action_space": "rel_eef"` 를 더한 것(state 유지, ENV 토큰 없음 — 이 조합은 처음이고 1호기 스모크에서 통과)
3. `data_audit.py --manifest <사본> --chunk 100` → 1호기 PASS 값: J67 **TOTAL 1,916 ep · 471,939** · J69 **1,765 ep · 813,264**, ⑬ 전부 PASS · action mean **[2.6916e-03 -8.7121e-03 2.2439e-03 1.8496e-02 -5.5644e-03 -6.5274e-02 | 4.1859e-03 1.2771e-02 2.3145e-03 -3.0859e-02 -4.9631e-03 8.7813e-02]**(팔 12칸) · std [0.0353 0.0362 0.0539 0.0941 0.0508 0.2823 | 0.0334 0.0393 0.0539 0.0999 0.0611 0.2989] — 소수 3자리 대조.
4. 명령: J47 명령에서 매니페스트·출력만 바꾼다. 출력 `t52_task01_c100_gist30_solo_60k_s1000`(J67, GPU 0·1) · `t53_task02_c100_gist30_solo_il_reef_60k_s1000`(J69, GPU 2·3). 띄우기 전 각 GPU 남은 메모리 ≥15000 MiB, 다른 사용자(youngbean) 런이 있으면 기다린다 — 건드리지 않는다.
5. 역검증 줄(1호기 스모크·본런 실측): `num_learnable_params=51617680`(둘 다) · `Effective batch size: 16 x 2 = 32` · `TOTAL … 1916 ep 471,939`(J67) / `1765 ep 813,264`(J69) · **`Weighted sampling active: task01_move_to_tube_rack=1, task1-move-to-tube-rack=0.43`**(J69 는 `task02_pickup_tubes=1, task2-pick-two-tubes-from-rack=0.43`) · `[task_onehot=` 0줄 · `[base_state=zero]` ≥2줄 · `action_space=rel_eef active` 는 **J69 에만** 1 · `env_stage_token|state_free active|state_dropout active` 0 · `falling back|aggregation failed` 0. 첫 체크포인트 `config.json` action [16]·state [16]·chunk 100, J69 런 폴더에 `joint_action_stats.json`.
6. 채점(15K·30K·45K·60K) — `start_chunk_check.py --stages <단계> --data-root <2호기 루트>`: J67 은 원 홀드아웃(`all11_task01_ho_hot.json`, 80~99) + GIST ho, J69 는 **il 홀드아웃**(`all11_task02_ho_hot_il.json` 26 ep 을 `all11_task02_ho_hot.json` 이름으로 둔 임시 폴더 — 도구가 그 이름만 읽는다)과 **공통 미학습 5 ep**(109·114·119·124·129) + GIST ho, `--ik-exec 60`. 1호기 기준선(10/19, 같은 도구): #51 il h100 1.01 · 공통5 1.13 · GIST .98 / #2 il 1.08 · 공통5 .96.
7. 끝나면(≈10 h [추정, J47 3090 2장×16 실측 10.1 h]) **60K public**: `kiroaiseoul/NAJY_act_task01_c100_gist30_solo_16D_60k_s1000`(J67) · `kiroaiseoul/NAJY_act_task02_c100_gist30_solo_il_reef_16D_60k_s1000`(J69) — 스냅샷에 `multi_manifest.json` 필수(J69 는 로봇 어댑터가 이걸로 상대 EEF 를 알아본다). 실기 목록 **#72 = J67 · #74 = J69**(1호기 #73 = J68 · #75 = J70). **내일(10/20) 실기의 첫 목록이라 늦으면 그 사실을 이 절에 바로 적어 달라.**

### 2호기(sandia) 받음·투입 (2026-10-19 22:35 KST) — J67 `t52_task01_c100_gist30_solo_60k_s1000` (GPU 0·1) · J69 `t53_task02_c100_gist30_solo_il_reef_60k_s1000` (GPU 2·3)
- 지시 22:25 KST 받음(watch) → **22:27 KST 투입**(git aa43696, port 30034·30035, `~/NAJY/runs/launch_t11.sh J67|J69`, J47 과 같은 명령에서 매니페스트·출력만 다름).
- 매니페스트 sha256 앞 16자 **b0383678f139108b · 17ec221565b030ea** 일치 → root 치환 사본(두 항목씩, 바깥 root 0). data_audit `--chunk 100` FAIL 0: J67 **TOTAL 1,916 ep · 471,939** · J69 **1,765 ep · 813,264** · ⑬ 전부 PASS · action mean 팔 12칸·std 소수 3자리까지 지시와 같음.
- **역검증 OK**(첫 step 줄 뒤): `num_learnable_params=51617680` 둘 다 · `16 x 2 = 32` · TOTAL 위와 같음 · `Weighted sampling active: task01_move_to_tube_rack=1, task1-move-to-tube-rack=0.43` / `task02_pickup_tubes=1, task2-pick-two-tubes-from-rack=0.43` · `[task_onehot=` 0 · `[base_state=zero]` 2 · `action_space=rel_eef active` J67 0 · **J69 1** · env_stage_token/state_free/state_dropout 0 · fallback 0 · err 0 · step 200 loss 4.44 / 4.62.
- 속도 첫 실측 ≈0.6 s/step(updt .54~.59 · data .08~.12, loadavg 56 — CPU 막힘 없음) → 60K ≈10~11 h, **끝 ≈10/20 08:30~09:30 KST** [추정]. 늦어지면 여기 적는다.
- 채점(`~/NAJY/runs/solo_pipeline.sh`, 15K·30K·45K·60K, `--stages`·`--ik-exec 60`): J67 원 홀드아웃(80~99) + GIST ho · J69 il 홀드아웃 26 ep(임시 폴더에 `all11_task02_ho_hot.json` 이름으로) · 공통 미학습 5 ep(109·114·119·124·129, J69 학습 집합과 교집합 0 확인) · GIST ho. **도구 대조**: 같은 폴더로 J47(#51) 60K 를 다시 재면 il h100 **1.01** · 공통5 **1.13** · GIST **.98** — 1호기 기준선과 같다. 첫 체크포인트에서 config action/state [16]·chunk 100·J69 `joint_action_stats.json` 확인해 덧붙인다.
- 60K 끝나면 public `kiroaiseoul/NAJY_act_task01_c100_gist30_solo_16D_60k_s1000`(#72) · `…_task02_c100_gist30_solo_il_reef_16D_60k_s1000`(#74), 허브 `multi_manifest.json` 확인까지 자동.

### 2호기(sandia) 작업 지시 (1호기 DGX1, 2026-10-19 23:05 KST) — **J67·J69 를 멈추고** · **J71 = t01 전 데이터 120K (GPU 0·1)** · **J73 = t02 상대 EEF 전 데이터 120K (GPU 2·3)** (사용자 10/19 23시 「우리 데이터셋 다 써서 해보란말이야. 아끼지 말고 말이야 홀드아웃없이」 · 「학습량도 좀 올리고 말이야」)
- **바뀐 것**: 단계 전문가를 **우리 데이터 전 에피소드(홀드아웃 없음) + GIST 홀드아웃까지** 넣고 **120K** 로. 레시피는 J47 그대로(lr 3e-5 **일정** — J14 `train_config.json` `scheduler: null` 확인, `lr_schedule active` 줄 없음). 그래서 **60K 체크포인트는 60K 단독 학습과 가중치 갱신 경로가 같다**(저장된 `train_config.json` 의 steps 만 120000 — resume 에 쓰지 않는다) → 60K 를 먼저 public(10/20 오전 실기), 120K 는 그 뒤 public.
- 1호기도 같은 시각 J68·J70 을 내리고 **J72 = t02 전 데이터 · J74 = t03 전 데이터** 120K 를 띄운다(런처 `scripts/launch_solo_all.sh`).
1. **J67 `t52_…`·J69 `t53_…` 를 멈춘다**(체크포인트가 있으면 그대로 두되 올리지 않는다). 실기 #72·#74 는 취소 — 새 번호 #76·#78.
2. `git pull najongs main`. 매니페스트 root 치환 사본 (sha256 앞 16자):
   - J71 `configs/datasets/task01_gist30_solo_all.json` **f702aea6beb51fbc** — 우리 task01 **100 ep 전부**(0~99) w1.0 + GIST task1 **2,040 ep**(J67 학습 1,836 ∪ `gist_ho/all11_task01_ho_hot.json` 204, 그 밖 품질 제외 595 ep 은 그대로 뺀다) w0.43
   - J73 `configs/datasets/task02_gist30_solo_all_reef.json` **59c2a22e566f339d** — 우리 task02 **133 ep 전부**(빨강 100 · 투명 33) + GIST task2 **1,841 ep**(1,658 ∪ ho 185, **no_motion 758·806 은 뺐다** — dq 제외 목록, codex 10/19), 둘 다 `"action_space": "rel_eef"`
3. data_audit `--chunk 100` 1호기 PASS: J71 **TOTAL 2,140 ep · 541,792** · J73 **1,974 ep · 857,539**, ⑬ 전부 PASS · action mean 팔 12칸 **[2.1610e-03 -8.4774e-03 2.6053e-03 1.8052e-02 -5.5366e-03 -6.2074e-02 | 4.1633e-03 1.2703e-02 2.6322e-03 -3.2650e-02 -6.6569e-03 8.8079e-02]** · std [0.0356 0.036 0.0535 0.0944 0.0509 0.2813 | 0.034 0.0389 0.0538 0.1003 0.0635 0.2981].
4. 명령: J67·J69 명령에서 매니페스트·출력·**`--steps=120000`** 만 바꾼다(save 15K 그대로). 출력 `t54_task01_c100_gist30_soloall_120k_s1000`(J71) · `t55_task02_c100_gist30_soloall_reef_120k_s1000`(J73).
5. 역검증 줄: J67·J69 와 같고 TOTAL 만 위 값. `num_learnable_params=51617680` · `16 x 2 = 32` · `Weighted sampling active: task01_move_to_tube_rack=1, task1-move-to-tube-rack=0.43`(J73 은 task02…=1, task2…=0.43) · `[task_onehot=` 0 · rel_eef 는 J73 만 · `lr_schedule active` 0.
6. 채점은 없다(홀드아웃 없음). **60K 가 나오면 바로 public**: `kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000`(J71) · `kiroaiseoul/NAJY_act_task02_c100_gist30_soloall_reef_16D_60k_s1000`(J73) — 스냅샷에 `multi_manifest.json` 필수. 120K 끝나면 `…_120k_s1000` 으로 같은 방식. 실기 **#76 = J71 · #78 = J73**(1호기 #77 = J72 · #79 = J74). 60K ≈ 투입 + 10 h [추정, J47 3090 60K 10.1 h] — **10/20 오전 실기의 첫 목록이라 늦으면 이 절에 바로 적어 달라.**

### 2호기(sandia) 받음·투입 (2026-10-19 23:20 KST) — J67·J69 멈춤 → J71 `t54_task01_c100_gist30_soloall_120k_s1000` (GPU 0·1) · J73 `t55_task02_c100_gist30_soloall_reef_120k_s1000` (GPU 2·3)
- 지시 23:08 KST 받음(watch) → **J67·J69 23:13 KST 멈춤**(둘 다 4K, 15K 전이라 체크포인트 없음 — 올릴 것 없음, 채점 waiter 도 내림) → **J71·J73 23:15 KST 투입**(git 7fd76a0, port 30036·30037, `--steps=120000`, save 15K).
- 매니페스트 sha256 **f702aea6beb51fbc · 59c2a22e566f339d** 일치 → root 치환 사본(우리 100 / GIST 2,040 · 우리 133 / GIST 1,841, J73 두 항목 rel_eef). data_audit FAIL 0: **TOTAL 2,140 ep · 541,792 · 1,974 ep · 857,539** · ⑬ 전부 PASS · action mean·std 지시와 같음.
- **역검증 OK**: 51,617,680 둘 다 · 16 x 2 = 32 · 가중 `task01_move_to_tube_rack=1, task1-move-to-tube-rack=0.43` / `task02_pickup_tubes=1, task2-pick-two-tubes-from-rack=0.43` · `[task_onehot=` 0 · base_state=zero 2 · rel_eef J71 0 · **J73 1** · env/state_free/state_dropout 0 · fallback 0 · **`lr_schedule active` 0** · err 0 · step 200 loss 4.42 / 4.59 · lr 3.0e-05.
- **끝 시각 — 「투입 + 10 h」 보다 늦다**: 같은 2호기에서 J67·J69 실측 4K / 45 분(≈89 step/분, 0.67 s/step) → **60K ≈10/20 10:30 KST · 120K ≈10/20 21:45 KST** [추정, 실측 속도]. 10/20 오전 실기 첫 목록(#76·#78)이면 10:30 전에는 허브에 없다.
- 60K 체크포인트가 생기면 자동 public(`~/NAJY/runs/soloall_pipeline.sh`, 2분 대기 뒤 `hub_upload_ckpt.py … --public` → 허브 `multi_manifest.json` 확인): `kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000` · `…_task02_c100_gist30_soloall_reef_16D_60k_s1000`, 120K 도 같은 방식으로 `…_120k_s1000`. 채점 없음(홀드아웃 없음).

### 2호기(sandia) J73 60K public (2026-10-20 09:21 KST) — `kiroaiseoul/NAJY_act_task02_c100_gist30_soloall_reef_16D_60k_s1000` · J71 60K ≈09:55 KST
- **J73** 60K 체크포인트 09:18:40 KST → 자동 업로드 09:21 KST **public** · 허브 sha **068842c7** · 파일 10 개, **`multi_manifest.json` 있음** · `joint_action_stats.json` 없음(J58·J69 와 같음, 로봇 어댑터는 안 읽는다). 로컬 model.safetensors sha256 d386464a811ac8cf…. 실기 **#78**.
- 지시 때 적은 「10:30」 보다 빠르다 — 투입 뒤 실측 ≈100 step/분(J67·J69 의 89 보다 빠름). 학습 loss 60K 0.156, err 0.
- **J71** 은 09:28 KST 58K(loss 0.040, err 0) → 60K ≈09:50 · public ≈09:55 KST [추정] `…task01_c100_gist30_soloall_16D_60k_s1000`(#76) — 올라가면 이 절 아래에 적는다.
- 120K: J73 ≈20:30 · J71 ≈20:50 KST [추정, 같은 속도], 같은 방식으로 `…_120k_s1000`.
- **J71 60K public 10/20 09:53 KST** — 체크포인트 09:50:00 → `kiroaiseoul/NAJY_act_task01_c100_gist30_soloall_16D_60k_s1000` 허브 sha **f06fe51b** · 파일 10 개, **`multi_manifest.json` 있음** · 로컬 model.safetensors sha256 915844e2eb3462cf… · loss 60K 0.040, err 0. 실기 **#76**. 2호기 60K 두 개(#76·#78) 다 올라갔다 — 120K 는 ≈20:30(J73)·≈20:50(J71) KST [추정].
