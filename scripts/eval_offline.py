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


def load_policy(checkpoint: str, device: str, num_steps: int | None = None):
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = device
    if num_steps is not None:
        # 체크포인트가 저장한 값을 덮어쓴다. 실기 추론에서 --policy.num_steps 로 하는 것과
        # 같은 조작이라, 여기서 잰 정확도 손실이 거기서 사는 지연 감소의 대가다.
        cfg.num_steps = num_steps
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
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
