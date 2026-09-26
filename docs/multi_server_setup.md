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

- **⚠️ `--episodes 24` 이상.** 1호기에서 8개로 채점하다 **판정 둘을 철회**했다.
  8개는 표준오차가 3~7%p 라 5%p 미만 차이를 구분하지 못한다. 시드만 바꿔도 20%->23% 로 흔들린다.
- **회전은 `exec=30` 에서만 읽는다.** 매 프레임 재질의(`n_action_steps=1`)하면
  에코 정책이 0.0% 를 받아 지표가 무의미해진다
- **에코 하한을 함께 보고한다** -- task03 **7.7%**, task01 8.6% (24ep 기준. 하한은 8ep/24ep
  차이가 없다 -- 에코는 에피소드 난이도와 무관하기 때문)
- **같은 스텝끼리 비교한다.** 학습량이 다르면 설정 효과와 섞인다
- **에피소드 std 를 결과와 함께 적는다.** 차이를 표준오차와 나란히 읽어야 판정할 수 있다

### 표본 선택 코드가 한 번 고쳐졌다 (2026-09-26)

`sorted(spans)[::len//k]` 가 몫 내림으로 뒤쪽 에피소드를 버렸다 -- 117개에서 8개를 뽑으면
인덱스 0~98 만 쓴다. 그 뒤쪽이 **체계적으로 더 어려워** 모든 수치가 낙관 편향됐다.
`np.linspace` 로 고쳤고 `eval_rollout.py` / `eval_rollout_ens.py` / `eval_offline.py` 셋 다
반영됐다. **이 커밋 이전 수치와 이후 수치는 비교할 수 없다.**

24 에피소드로 다시 잰 기준선 (수정 전 선택 로직):

| 측정 | 8ep | 24ep |
|---|---:|---:|
| 에코 하한 | 7.6% | **7.7%** |
| chunk30 10K | 20% | 34% |
| lr3e5 20K (최고) | 16% | **32%** |

**현재 최고는 32%, 하한 7.7% -> 하한의 4.2배.** 8ep 로 "2.1배" 라 본 것의 두 배다.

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

지금까지의 결론이다. **다시 검증하지 말 것** -- 이미 측정으로 끝났다.

| 설정 | 값 | 근거 | 신뢰도 |
|---|---|---|---|
| 학습률 | **3e-5** | 1e-5 대비 오차 절반 (29%p 차) | **견고** |
| 색상 증강 | **필수** | 빼면 2.6배 나빠진다 (96%p 차) | **견고** |
| 데이터 | **태스크별 단독** | 합본은 진폭이 죽는다 (70%p+ 차) | **견고** |
| 학습량 | 20K | 40K 에서 뚜렷한 개선 없음 (4%p 차) | 약함 |
| 배치 | 16 (유효 32) | 64 와 궤적 차이는 노이즈(2%p)지만 2배 느리다 | 실용적 |
| 청크 | 30 (잠정) | 60 이 나을 수 있으나 1.1 표준오차로 미결 | **미결** |

⚠️ 아래 수치는 모두 **24 에피소드** 기준이다. 8 에피소드로 잰 옛 수치(최고 16%)와
섞지 말 것 -- 같은 체크포인트가 16%/32% 로 갈린다.

**학습 손실을 믿지 말 것.** 네 번의 비교 중 셋에서 궤적과 어긋났다 --
LR 1e-4 는 손실이 가장 낮은데(0.066) 궤적은 가장 나빴다.
반드시 `eval_rollout.py` 로 채점한다.

**청크 길이는 아직 열려 있다.** "chunk 30/10 이 같으니 무관" 이라 보고 60 을 뒤로 미뤘는데,
막상 돌려 보니 8ep 에서 11% vs 20% 로 최고 기록이었다. 다만 24ep 으로 다시 재니
25% vs 34% 로 차이가 1.1 표준오차에 불과해 **판정을 철회**했다. 청크가 유효한지는 미결이다.
task03 에피소드가 평균 267 프레임이라 청크 150 까지 패딩 손실이 거의 없다(유효 99.7%).

**현재 위치: 최고 32%, 하한 7.7% -> 하한의 4.2배.**

학습 설정(LR·학습량·배치·청크)과 데이터 구성(합본)은 모두 시도했다.
남은 것은 **관측/표현** 쪽이다 -- state 의 베이스 칸에 무엇을 넣을지,
베이스를 속도가 아닌 다른 형태로 표현할지. 2호기가 그 실험을 맡고 있다.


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
