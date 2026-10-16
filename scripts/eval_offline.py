#!/usr/bin/env python
"""Replay recorded episodes through a trained policy and compare against what was recorded.

Closed-loop evaluation in the simulator is not comparable to the real lab, so this scores the
policy the other way round: feed it the frames that were actually captured and ask how close
its predicted action chunk is to the trajectory the teleoperator produced.

What this does and does not tell you:

- It answers "does the policy reproduce the demonstrated motion from the demonstrated
  states?" That is a fitting check, and a hard floor -- a policy that fails here cannot
  succeed anywhere.
- It does *not* predict task success. Open-loop error ignores compounding drift, and a
  policy can deviate from the recording and still finish the task (or match it closely and
  still fail). Treat the numbers as a relative ranking between checkpoints, not an absolute.

Errors are reported both raw (in the action's own units) and divided by each channel's
corpus-wide std, since a 0.01 error means something different for a gripper (range 0.04)
than for a shoulder joint (range 3.5).

Usage::

    uv run python scripts/eval_offline.py \
        --checkpoint /raid/kiro-ai/outputs/foundation_smolvla_v2/checkpoints/last/pretrained_model \
        --manifest configs/datasets/foundation.json \
        --episodes-per-dataset 3
"""

import argparse
import importlib.util
import inspect
import json
import logging
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

_spec = importlib.util.spec_from_file_location(
    "train_multi", Path(__file__).with_name("train_multi.py")
)
tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm)

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.factory import get_policy_class  # noqa: E402

GRIPPER_DIMS = (6, 13)
BASE_DIMS = (14, 15)

# 언어(지시문) 조건 정책 -- 전처리기에 토크나이저 step 이 없을 때의 보조 판정에만 쓴다.
# 진단 도구가 실제로 지원하는 것은 **SmolVLA 뿐**이다: 고정 noise 가 필요한데
# `predict_action_chunk(noise=...)` 를 받는 것이 SmolVLA 뿐이고(pi0·pi05 는 인자가 없다),
# 고정 noise 없이는 변형 간 비교가 성립하지 않는다. 다른 타입은 chunk_with_noise 가 막는다.
LANG_POLICY_TYPES = ("smolvla", "pi0", "pi05", "pi0fast")


def policy_has_lang(cfg, pre=None) -> str | None:
    """언어 조건 정책이면 전처리기가 지시문을 읽는 **배치 키**, 아니면 ``None``.

    판정 근거는 **전처리기 파이프라인**이다 -- 토크나이저 step(`tokenizer_processor`)이 있으면
    그 step 의 ``task_key`` 를 그대로 돌려준다. lerobot 0.4.1 에서 그 키는 기본 ``"task"`` 이고
    (`processor/tokenizer_processor.py:71`), 값은 배치가 아니라 **complementary_data** 에서 읽는다(`:123`)
    (`get_task`: `complementary_data[self.task_key]`). 평평한 배치 dict 의 ``batch["task"]`` 가
    거기로 옮겨지는 통로는 `processor/converters.py:170`(`_extract_complementary_data`) 다 --
    그래서 호출자는 ``batch[키] = [문자열]*N`` 만 하면 된다.

    ``list[str]`` 는 배치 차원 추가 step 이 그대로 통과시키고(`batch_processor.py:160-164`),
    SmolVLA 는 그 뒤 각 문자열 끝에 ``"\\n"`` 을 붙인다(`processor_smolvla.py` NewLineProcessor).
    ACT 체크포인트에서는 ``None`` 이라 호출부의 lang 분기가 전혀 돌지 않는다.
    """
    for step in getattr(pre, "steps", None) or []:
        key = getattr(step, "task_key", None)
        if key is not None and getattr(step, "input_tokenizer", None) is not None:
            return str(key)
    return "task" if str(getattr(cfg, "type", "")).lower() in LANG_POLICY_TYPES else None


def trained_manifest(ckpt) -> list[dict] | None:
    """체크포인트가 **학습에 쓴** ``multi_manifest.json`` (배포 사본은 체크포인트 옆, 학습 런은 위 단계).

    지시문(`task`)의 정본은 여기다 -- 홀드아웃 매니페스트의 `task` 는 다를 수 있다
    (2호기 11단계: task06 만 다르다. 홀드아웃은 교체된 1호기 녹화의 문자열).
    """
    ckpt = Path(ckpt)
    for d in (ckpt, *ckpt.resolve().parents[:4]):
        p = d / "multi_manifest.json"
        if p.exists():
            return json.loads(p.read_text())
    return None


def lang_tasks(ckpt, stage_repos: dict[int, str] | None = None) -> list[str]:
    """체크포인트가 **학습에 쓴 단계별 지시문**. 신뢰할 수 없으면 ``SystemExit``.

    - 정본은 ``multi_manifest.json`` 의 ``task`` 다 -- 홀드아웃 매니페스트의 ``task`` 가 아니다
      (2호기 11단계에서 task06 만 다르다: 홀드아웃은 교체된 새 녹화의 문자열).
    - ``task_aliases`` 가 있으면 학습이 샘플마다 별칭 중 하나를 골랐으므로
      (`train_multi.py` `build_dataset`) ``task`` 하나를 「학습에 쓴 문자열」이라고 말할 수 없다 → 거부.
    - ``stage_repos`` (단계 0-based → 홀드아웃 repo_id) 를 주면 **매니페스트 순서가 단계 순서**인지
      repo 이름의 ``taskNN`` 접두사로 대조한다. 순서가 어긋나면 지시문이 조용히 한 칸 밀린다.
    """
    man = trained_manifest(ckpt)
    if man is None:
        raise SystemExit("언어 조건 모델인데 multi_manifest.json 이 없다 -- 학습에 쓴 지시문을 알 수 없다")
    bad = [i for i, e in enumerate(man) if e.get("task_aliases")]
    if bad:
        raise SystemExit(f"multi_manifest.json 항목 {bad} 에 task_aliases 가 있다 -- 학습이 별칭을 무작위로 골랐으므로 "
                         "단계당 지시문 하나를 정본으로 쓸 수 없다")
    tasks = [e.get("task") for e in man]
    if any(not t for t in tasks):
        raise SystemExit(f"multi_manifest.json 에 task 문자열이 빈 항목이 있다: {tasks}")
    if stage_repos is not None:
        k = len(stage_repos)
        if len(tasks) > k:
            # 혼합 매니페스트(우리 K 단계 + GIST 등 추가 항목): 앞 K 항목이 단계 순서이고(아래 접두사 대조),
            # 추가 항목은 **그 K 문장 중 하나를 그대로** 써야 한다 -- 학습이 본 지시문 집합이 K 개라는 뜻 (J18·J37, 10/12)
            extra = sorted({t for t in tasks[k:] if t not in tasks[:k]})
            if extra:
                raise SystemExit(f"매니페스트 뒤쪽 항목에 단계 지시문이 아닌 문장이 있다 -- 단계당 지시문 하나로 못 줄인다: {extra[:3]}")
            # 뒤 항목의 단계 번호(repo/root 의 taskN)와 그 문장의 단계가 같은가 -- 라벨이 엇갈린 혼합을 잡는다 (codex 10/12)
            import re as _re
            for e, t in zip(man[k:], tasks[k:], strict=True):
                m = (_re.search(r"task0*(\d+)", str(e.get("repo_id") or ""))
                     or _re.search(r"task0*(\d+)", str(e.get("root") or "")))
                if m and tasks.index(t) + 1 != int(m.group(1)):
                    raise SystemExit(f"{e.get('repo_id')}: task{m.group(1)} 항목에 단계 {tasks.index(t) + 1} 의 지시문이 붙어 있다")
            man, tasks = man[:k], tasks[:k]
        if len(tasks) != len(stage_repos):
            raise SystemExit(f"학습 매니페스트 지시문 {len(tasks)}개 ≠ 홀드아웃 단계 {len(stage_repos)}개")
        def pre_(rid: str) -> str:
            # 'kiroaiseoul/task06_...' 과 GIST 홀드아웃 'gist/task6-shake-...' 를 같은 단계 번호로 -- 'task06'·'task6' → 'task6'
            import re as _re
            name = rid.split("/")[-1]
            m = _re.match(r"task0*(\d+)", name)
            return f"task{m.group(1)}" if m else name.split("_")[0]
        bad = {k: (pre_(man[k]["repo_id"]), pre_(r)) for k, r in stage_repos.items()
               if pre_(man[k]["repo_id"]) != pre_(r)}
        if bad:
            raise SystemExit(f"매니페스트 순서가 단계 순서와 다르다 (단계: (학습, 홀드아웃)) {bad}")
    return tasks


def fixed_noise(cfg, n: int, seed: int, device) -> torch.Tensor:
    """flow matching 정책(SmolVLA)의 초기 noise 를 시드로 고정한다 -- (n, chunk, max_action_dim).

    진단은 「입력 하나만 바꿨을 때의 차이」를 재므로 변형끼리 **같은 noise** 를 써야 한다.
    안 그러면 모든 교환 지표에 샘플링 퍼짐(실측 중앙 0.020 rad)이 섞여 hot/img 비가 무의미해진다.
    모양은 실기 경로(`eval_rollout.py:301-305`)와 같다.
    """
    g = torch.Generator().manual_seed(int(seed))
    return torch.normal(0.0, 1.0, size=(n, int(cfg.chunk_size), int(getattr(cfg, "max_action_dim", 32))),
                        generator=g, dtype=torch.float32).to(device)


def chunk_with_noise(policy, processed, noise=None):
    """``policy.predict_action_chunk`` -- ``noise`` 를 **복제해서** 넘긴다.

    SmolVLA 의 적분 루프는 ``x_t = noise`` 뒤 ``x_t += dt * v_t`` 로 **넘긴 텐서를 제자리에서**
    덮어쓴다 (`policies/smolvla/modeling_smolvla.py:735-746`). 같은 텐서를 두 번 넘기면 두 번째
    호출의 초기값이 첫 호출의 **출력**이 되어, 고정 시드인데도 재현되지 않는다
    (실측: 복제 없이 재사용 l2 0.073 rad, 복제하면 0.0 -- 비트 동일).
    ``noise=None`` 이면 인자 없이 호출한다 -- ACT 경로는 이 함수 전후가 완전히 같다.
    ``noise`` 를 줬는데 정책이 그 인자를 안 받으면(pi0·pi05) **조용히 넘기지 않고 멈춘다** --
    고정 noise 없이 샘플링 정책을 교란 비교하면 모든 열에 샘플링 퍼짐이 섞인다.
    """
    if noise is None:
        return policy.predict_action_chunk(processed)
    if "noise" not in inspect.signature(policy.predict_action_chunk).parameters:
        raise SystemExit(f"{type(policy).__name__}.predict_action_chunk 가 noise 인자를 받지 않는다 -- "
                         "고정 noise 없이는 변형 간 비교가 성립하지 않는다 (지금 지원되는 것은 SmolVLA 뿐)")
    return policy.predict_action_chunk(processed, noise=noise.clone())


def squeeze_obs_time(item: dict) -> dict:
    """obs 의 길이-1 시간축을 떼어낸 **새 dict**. 언어 모델(SmolVLA) 경로에서만 쓴다.

    SmolVLA 는 ``observation_delta_indices == [0]`` 이라 `delta_timestamps` 로 로드한 item 의
    state 가 ``(1,16)`` 로 온다 (ACT 는 ``None`` 이라 안 붙는다). **영상은 실측 ``(3,H,W)`` 그대로**
    오므로(`*_is_pad` 만 `(1,)`) 실제로 줄어드는 것은 state 다 -- 영상에 시간축이 붙는 구성에서도
    같은 규칙으로 떨어지도록 조건을 넓게 뒀다.
    정책 안에서는 ``[:, -1]`` 로 어차피 같은 프레임만 쓰므로(`modeling_smolvla.py` prepare_state·
    prepare_images) 떼는 것과 두는 것이 같은 입력이고, 떼면 진단 쪽 numpy 인덱싱이 ACT 와 같아진다.
    """
    out = dict(item)
    for k, v in item.items():
        if k.startswith("observation.") and torch.is_tensor(v) and v.ndim in (2, 4) and v.shape[0] == 1:
            out[k] = v[0]
    return out


def _install_action_query_hook():
    """SmolVLA ActionQuery(J38) 체크포인트를 읽을 때 쿼리를 붙인다 -- 없으면 lerobot strict=False 가 쿼리를 **조용히 버린** 채
    채점한다. 쿼리 키가 없는 체크포인트(ACT·J18 등)에는 아무 일도 하지 않는다 (§94.50)."""
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location("smolvla_action_query", Path(__file__).with_name("smolvla_action_query.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.install_load_hook()
    return mod


def _install_stage_heads_hook():
    """ACT 단계 헤드(§94.63) 체크포인트를 읽을 때 헤드·쿼리 오프셋을 붙인다. 헤드가 3차원이 아닌 체크포인트에는 무동작."""
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location("act_stage_heads", Path(__file__).with_name("act_stage_heads.py"))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.install_load_hook()
    return mod


# codex(10/15): 직접 from_pretrained 하는 도구(eval_rollout_ens·gripper_open_check 등)도 이 모듈을 import 하므로
# import 시점에 훅을 건다 -- 단계 헤드 체크포인트가 그 경로에서 모양 불일치로 죽지 않게. 헤드 없는 체크포인트에는 무동작.
_install_stage_heads_hook()


def load_policy(checkpoint: str, device: str, num_steps: int | None = None, allow_rel_eef: bool = False):
    """``allow_rel_eef``: 상대 EEF·state_free 체크포인트를 받을지 (``tm.checkpoint_action_space`` 관문).

    기본 ``False`` -- 이 함수를 쓰는 도구 대부분은 정책 출력을 관절로 읽고 state 를 입력으로 가정하므로 rel_eef
    체크포인트에서 조용히 틀린다. 변환을 아는 도구(``eval_rollout``·``start_chunk_check``)만 ``True``.
    """
    aq = _install_action_query_hook()
    sh = _install_stage_heads_hook()
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    tm.checkpoint_action_space(checkpoint, cfg, allow_rel_eef)
    cfg.device = device
    if num_steps is not None:
        # 체크포인트가 저장한 값을 덮어쓴다. 실기 추론에서 --policy.num_steps 로 하는 것과
        # 같은 조작이라, 여기서 잰 정확도 손실이 거기서 사는 지연 감소의 대가다.
        cfg.num_steps = num_steps
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
    aq.verify(policy, checkpoint)  # 파일에 쿼리가 있는데 안 실렸으면 여기서 멈춘다 (§94.50)
    sh.verify(policy, checkpoint)  # 단계 헤드 체크포인트가 헤드·쿼리 오프셋 없이 실렸으면 멈춘다 (§94.63)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(cfg, pretrained_path=checkpoint)
    return cfg, policy, preprocessor, postprocessor


def episode_spans(dataset: LeRobotDataset, episodes: list[int] | None) -> dict[int, tuple[int, int]]:
    rows = tm._episode_rows(dataset).set_index("episode_index")
    if episodes is not None:
        rows = rows.loc[sorted(set(episodes) & set(rows.index))]
    return {
        int(i): (int(a), int(b))
        for i, a, b in zip(rows.index, rows["dataset_from_index"], rows["dataset_to_index"],
                           strict=True)
    }


@torch.no_grad()
def evaluate_entry(entry, cfg, policy, pre, post, device, n_episodes, stride, max_frames, seed=None):
    kwargs = {}
    if entry.get("tolerance_s") is not None:
        kwargs["tolerance_s"] = float(entry["tolerance_s"])
    meta = LeRobotDatasetMetadata(entry["repo_id"], entry.get("root"))
    delta = resolve_delta_timestamps(cfg, meta)
    ds = LeRobotDataset(entry["repo_id"], root=entry.get("root"),
                        delta_timestamps=delta, **kwargs)

    index_map = tm._index_map(entry)
    scale = tm._scale_map(entry)
    spans = episode_spans(ds, entry.get("episodes"))
    # linspace 로 전 구간에 균등 분포시킨다. 기존의 `[::len//k]` 는 몫이 내림이라
    # 뒤쪽 에피소드를 버렸다 -- 117개에서 8개를 뽑으면 14칸씩 뛰어 앞 112개만 쓰고,
    # 그 구간이 체계적으로 쉬웠다 (docs §35: 8ep 26.5% vs 나머지 34.0%).
    _keys = sorted(spans)
    _idx = np.unique(np.linspace(0, len(_keys) - 1, min(n_episodes, len(_keys))).astype(int))
    chosen = [_keys[i] for i in _idx]

    errs, horizon_err, grip_hit, grip_n, frames = [], [], 0, 0, 0
    for ep in chosen:
        lo, hi = spans[ep]
        for idx in range(lo, hi, stride):
            item = ds[idx]
            if index_map:
                for key, order in index_map.items():
                    if key in item:
                        item[key] = item[key].index_select(-1, torch.as_tensor(order))
            if scale:
                for key, vec in scale.items():
                    if key in item:
                        item[key] = item[key] * torch.as_tensor(vec, dtype=item[key].dtype)

            truth = item["action"].clone()                       # (chunk, 16)
            batch = {}
            for k, v in item.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.unsqueeze(0).to(device)
                else:
                    batch[k] = [v] if isinstance(v, str) else v
            batch.pop("action", None)

            processed = pre(batch)
            # 시드를 주면 플로우매칭 시작 노이즈를 프레임마다 고정한다. 노이즈를 명시적으로
            # 넘기면 적분 루프는 RNG 를 더 쓰지 않으므로, num_steps 를 바꿔도 같은 노이즈에서
            # 출발한다 -- 그래야 5 와 10 의 차이가 적분 단계 수만의 차이가 된다.
            # ACT 는 플로우매칭이 아니라 결정적이다 -- max_action_dim 도, noise 인자도
            # 없다. 시드를 줘도 고정할 노이즈가 없으므로 그냥 부른다.
            noise = None
            if seed is not None and hasattr(cfg, "max_action_dim"):
                g = torch.Generator().manual_seed(seed + ep * 100003 + idx)
                noise = torch.normal(
                    0.0, 1.0,
                    size=(1, cfg.chunk_size, cfg.max_action_dim),
                    generator=g, dtype=torch.float32,
                ).to(device)
            try:
                pred = policy.predict_action_chunk(processed, noise=noise)
            except TypeError:                      # ACT 는 noise 를 받지 않는다
                pred = policy.predict_action_chunk(processed)
            pred = post(pred)[0].float().cpu()                   # (n_steps, dim)

            n = min(pred.shape[0], truth.shape[0])
            d = truth.shape[-1]
            diff = (pred[:n, :d] - truth[:n]).numpy()
            errs.append(np.abs(diff))
            horizon_err.append(np.abs(diff).mean(axis=1))

            for g in GRIPPER_DIMS:
                open_true = truth[:n, g].numpy() > 0.02
                open_pred = pred[:n, g].numpy() > 0.02
                grip_hit += int((open_true == open_pred).sum())
                grip_n += int(open_true.size)
            frames += 1
            if frames >= max_frames:
                break
        if frames >= max_frames:
            break

    if not errs:
        return None
    stacked = np.concatenate(errs, axis=0)                       # (samples*steps, 16)
    return dict(
        repo_id=entry["repo_id"],
        episodes=len(chosen),
        frames=frames,
        mae_per_dim=stacked.mean(axis=0).tolist(),
        rmse_per_dim=np.sqrt((stacked ** 2).mean(axis=0)).tolist(),
        horizon=np.stack([h[: min(len(x) for x in horizon_err)] for h in horizon_err]).mean(
            axis=0).tolist(),
        gripper_agreement=grip_hit / max(grip_n, 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", default="configs/datasets/foundation.json")
    ap.add_argument("--datasets", nargs="*", default=None, help="repo_id filter")
    ap.add_argument("--episodes-per-dataset", type=int, default=3)
    ap.add_argument("--stride", type=int, default=25, help="sample every Nth frame")
    ap.add_argument("--max-frames", type=int, default=60, help="per dataset")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=None,
                    help="플로우매칭 시작 노이즈를 프레임마다 고정한다 (체크포인트/설정 비교용)")
    ap.add_argument("--num-steps", type=int, default=None,
                    help="플로우매칭 적분 단계 수를 덮어쓴다 (체크포인트 기본값 대신)")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg, policy, pre, post, = load_policy(args.checkpoint, args.device, args.num_steps)

    manifest = json.loads(Path(args.manifest).read_text())
    if args.datasets:
        wanted = set(args.datasets)
        manifest = [e for e in manifest if e["repo_id"] in wanted]

    # Channel scales come from the corpus, so errors are comparable across dimensions.
    stats_path = Path(args.checkpoint) / "policy_preprocessor.json"
    names = None
    results = []
    for entry in manifest:
        try:
            r = evaluate_entry(entry, cfg, policy, pre, post, args.device,
                               args.episodes_per_dataset, args.stride, args.max_frames,
                               seed=args.seed)
        except Exception as exc:
            logging.warning(f"{entry['repo_id']}: skipped ({type(exc).__name__}: {exc})")
            continue
        if r:
            results.append(r)
            logging.info(f"  {r['repo_id']:<58} {r['episodes']:>3} ep {r['frames']:>4} frames"
                         f"  MAE {np.mean(r['mae_per_dim']):.4f}"
                         f"  gripper {r['gripper_agreement']:.1%}")

    if not results:
        raise SystemExit("평가된 데이터셋이 없습니다")

    mae = np.array([r["mae_per_dim"] for r in results])
    weights = np.array([r["frames"] for r in results], dtype=float)
    overall = (mae * weights[:, None]).sum(axis=0) / weights.sum()

    print()
    print(f"체크포인트: {args.checkpoint}")
    print(f"num_steps={getattr(cfg, 'num_steps', '-')}  seed={args.seed}")
    print(f"데이터셋 {len(results)}개 · 총 {int(weights.sum())} 프레임")
    print()
    print(f"{'i':>2} {'dim':<32} {'MAE':>10} {'상대(std 대비)':>14}")
    corpus_std = _corpus_std(args.manifest)
    for i in range(overall.size):
        rel = overall[i] / corpus_std[i] if corpus_std is not None and corpus_std[i] > 0 else float("nan")
        label = _DIM_NAMES[i] if i < len(_DIM_NAMES) else f"dim{i}"
        print(f"{i:>2} {label:<32} {overall[i]:>10.5f} {rel:>13.1%}")
    print()
    print(f"그리퍼 개폐 일치율: {np.average([r['gripper_agreement'] for r in results], weights=weights):.1%}")
    horizon = np.stack([np.array(r["horizon"])[: min(len(r['horizon']) for r in results)]
                        for r in results]).mean(axis=0)
    print(f"예측 구간별 오차: 1스텝 {horizon[0]:.4f} → 중간 {horizon[len(horizon)//2]:.4f}"
          f" → 마지막 {horizon[-1]:.4f}  (증가율 {horizon[-1]/max(horizon[0],1e-9):.1f}배)")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"checkpoint": args.checkpoint, "per_dataset": results,
             "overall_mae_per_dim": overall.tolist(), "horizon": horizon.tolist()}, indent=1))
        print(f"\n-> {args.out}")


_DIM_NAMES = [
    "left_joint_0", "left_joint_1", "left_joint_2", "left_joint_3", "left_joint_4",
    "left_joint_5", "left_gripper", "right_joint_0", "right_joint_1", "right_joint_2",
    "right_joint_3", "right_joint_4", "right_joint_5", "right_gripper", "x.vel", "theta.vel",
]

_STD_CACHE = {}


def _corpus_std(manifest_path: str):
    """Per-channel std over the corpus, used to make the raw errors comparable."""
    if manifest_path in _STD_CACHE:
        return _STD_CACHE[manifest_path]
    try:
        manifest = json.loads(Path(manifest_path).read_text())
        datasets, perms, eps, scales = [], [], [], []
        for e in manifest:
            kw = {"tolerance_s": float(e["tolerance_s"])} if e.get("tolerance_s") else {}
            datasets.append(LeRobotDataset(e["repo_id"], root=e.get("root"), **kw))
            perms.append(tm._index_map(e))
            eps.append(e.get("episodes"))
            scales.append(tm._scale_map(e))
        concat = tm.ConcatLeRobotDataset(datasets, perms, eps, scales)
        std = np.asarray(concat.meta.stats["action"]["std"], dtype=float)
    except Exception:
        std = None
    _STD_CACHE[manifest_path] = std
    return std


if __name__ == "__main__":
    main()
