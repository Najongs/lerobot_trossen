#!/usr/bin/env python
"""Train a LeRobot policy on many datasets at once, without merging them on disk.

lerobot 0.4.1 refuses a list of ``repo_id`` (``factory.py:113``), so the usual route is
``aggregate_datasets`` -- which copies every frame to a new location. That costs a second
full copy of the data and forces every source to share one video codec, because
``concatenate_video_files`` stream-copies. With ~50 GB of sources and 48 GB free that is
not an option, and our sources are a mix of h264 (GIST) and av1 (kiro, community).

This wrapper concatenates the datasets in memory instead. Each ``LeRobotDataset`` decodes
its own videos, so codecs may differ freely and nothing is copied. It swaps out
``lerobot_train.make_dataset``, which is resolved as a module attribute at call time, so
the training code itself is untouched -- same trick as ``train_weighted.py``.

Two per-dataset knobs live in the manifest:

``action_perm``
    Column order fix. Our data (GIST/kiro) and ``gym_trossen_ai`` both use
    ``[left 7, right 7, x.vel, theta.vel]``, but the ``trossen_ai_mobile`` datasets on the
    hub put the base first: ``[linear_vel, angular_vel, left 7, right 7]``. Both are 16-D,
    so mixing them silently trains garbage. Pass ``"base_first"`` to reorder such a
    dataset on the fly (both the samples and its stats).

``episodes``
    Which episodes to keep. Note that ``LeRobotDataset(episodes=...)`` does NOT do this in
    lerobot 0.4.1 -- it only narrows which files get *downloaded* (``load_hf_dataset`` reads
    every parquet under ``data/`` regardless), so a local dataset is never filtered and
    ``num_frames`` stays at the full count. The selection is applied here instead, over both
    the sampled frames and the normalization stats.

``state_select``
    Column selection for ``observation.state`` when a dataset carries a superset. E.g.
    ``JulienRineau/trossen_folds_v30_256`` stores 55 dims (odometry, EE poses, relative
    frames) around the 16 we use; ``[0..13, 17, 18]`` picks out the arms and the base
    velocities in our order.

``resize_images``
    Handled automatically: a dataset whose decoded frames differ from the reference
    resolution is resized to match, otherwise the batch cannot be collated. Needed because
    ``info.json`` is not always truthful -- ``JulienRineau/trossen_folds_v30_256`` declares
    480x640 but decodes 256x256.

``scale``
    Per-dimension multiplier applied after the column selection, for datasets that record a
    channel in a different unit. Eight datasets (``mrrl-emcnei/*`` and
    ``trossen_ai_mobile_lego``) log the *left* gripper as a joint angle in radians (0..2.97)
    while every other dataset -- and their own right gripper -- logs carriage travel in
    metres (0..0.041). Pooled without a fix, the shared std for that channel comes out 66x
    too large and the left-gripper signal is squashed for 88% of the corpus.

``tolerance_s``
    Per-dataset timestamp tolerance for video decoding. lerobot defaults to 1e-4 s, which
    some hub datasets violate: their consolidated video files drift by exactly one frame
    period against the recorded timestamps, and the decoder aborts the whole batch. Raising
    it to just over ``1/fps`` accepts the nearest frame, so the image can be at most one
    frame (33 ms at 30 fps) away from its state/action. Set it only where needed.

``task`` / ``task_aliases``
    What language instruction this dataset's frames carry. The corpus records the same
    physical stage under different wording -- GIST says "Move from the start point to face
    the tube rack" where kiro says "Move to the tube rack", and 8 of the 10 shared stages
    disagree (GIST's own task8 disagrees between its two variants). A language-conditioned
    policy treats those as different tasks, which splits the data per instruction and leaves
    deployment guessing which string the model was trained on.

    ``task`` pins one canonical string for the dataset. ``task_aliases`` gives a list and one
    is drawn per sample, so the policy learns the phrasings are interchangeable -- more
    useful for a foundation model, at the cost of some variance. Set neither to keep whatever
    the dataset recorded.

``weight``
    Relative share of sampled frames.

``base_state``
    What the two base slots of ``observation.state`` (dims 14, 15) carry. The state stays
    16-D either way, so a checkpoint's shapes do not change -- only the meaning of the slots:

    - ``"vel"`` (default): the recorded ``x.vel``/``theta.vel``, i.e. the measured base
      velocity. Because the base has no leader device, this equals ``action[14:16]`` on every
      frame of our data, so replaying recorded observations hands the policy the answer.
    - ``"zero"``: both slots pinned to 0. Carries no information -- the functional twin of the
      14-D state the robot now records by default (``include_base_in_state=false``).
    - ``"odom"``: distance (m) and heading (rad) integrated from the start of the episode,
      *excluding* the current frame -- where the base has got to before action t runs. On the
      robot this is the running sum of the base's own velocity, which the driver can supply.

    Stats for the replaced slots are recomputed from the replaced values.

``--multi.recycle-batches``
    How many batches one dataloader pass yields before the sampler is exhausted. lerobot
    wraps the loader in ``cycle()``, which calls ``iter()`` again when a pass ends, and that
    tears down the worker processes and spawns fresh ones. Without a bound the workers live
    for the whole run and whatever they leak accumulates until the machine OOMs -- which is
    what killed two runs here (a worker reached 16.2 GB; 7 ranks x 6 workers does not fit in
    503 GB). Set it low enough that a worker never grows dangerously; 0 disables recycling.

A decode failure on a single frame is not allowed to kill the run: under DDP one dead rank
leaves the other seven spinning forever in all-reduce, so a multi-day job stalls silently on
one bad sample. ``__getitem__`` retries instead, and reports what it skipped at the end.

The failures seen here are transient rather than corruption -- ffmpeg decodes every file in
the corpus cleanly, and the frames that killed a training run replay fine on their own. They
only appear with 8 ranks x 6 workers all decoding at once, so the retry first tries the same
frame again, then neighbours, then jumps somewhere else in the dataset (a different video
file) rather than grinding away at the same few frames. Without it a merged corpus is sampled uniformly,
    which pins each source's share to its frame count -- GIST alone would be ~60% and the
    small community sets would vanish.

Manifest (JSON list)::

    [
      {"repo_id": "kiroaiseoul/task08_takeout_and_put_beaker_gist",
       "root": "data/gist/task8-swap-beakers-in-fridge_0804", "weight": 3.0},
      {"repo_id": "mrrl-emcnei/trossen_ai_mobile_handoff", "action_perm": "base_first"}
    ]

Usage::

    accelerate launch --num_processes=8 scripts/train_multi.py \
        --multi.manifest=configs/foundation_datasets.json \
        --policy.type=smolvla --output_dir=outputs/foundation --steps=200000
"""

import copy
import glob
import os
import random
import json
import logging
import sys
import time
import threading
from pathlib import Path

import datasets as hf_datasets
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.data as torch_data
from torch.utils.data import WeightedRandomSampler

import lerobot.scripts.lerobot_train as lerobot_train
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.transforms import ImageTransforms

# 16-D action layouts. Ours puts the base last; some hub datasets put it first.
BASE_FIRST_TO_BASE_LAST = list(range(2, 16)) + [0, 1]
ACTION_KEY = "action"
STATE_KEY = "observation.state"
BASE = slice(14, 16)
BASE_STATE_MODES = ("vel", "zero", "odom")
BASE_ACTION_MODES = ("vel", "odom")


def odometry_table(dataset: LeRobotDataset) -> tuple[np.ndarray, np.ndarray]:
    """에피소드 시작부터 적분한 프레임별 (거리 m, 헤딩 rad) 과 에피소드 끝 index.

    반환: ``(cum, last)`` -- ``cum[i]`` 는 전역 index ``i`` 의 배타적 누적,
    ``last[i]`` 는 그 프레임이 속한 에피소드의 마지막 전역 index.

    Row ``i`` is indexed by the dataset's global ``index`` column. The sum is exclusive: frame
    t holds the integral of frames before t, which is where the base is when observation t is
    taken. Integrates the *measured* velocity in ``observation.state``, as the robot would.
    """
    files = sorted(glob.glob(str(Path(dataset.root) / "data" / "**" / "*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", STATE_KEY]) for f in files])
    df = df.sort_values("index")
    vel = np.stack(df[STATE_KEY].to_numpy())[:, BASE].astype(np.float64) / dataset.meta.fps
    ep = df["episode_index"].to_numpy()
    cum = np.zeros_like(vel)
    for col in range(2):
        cum[:, col] = pd.Series(vel[:, col]).groupby(ep).cumsum().to_numpy() - vel[:, col]
    out = np.zeros((int(df["index"].max()) + 1, 2), dtype=np.float32)
    out[df["index"].to_numpy()] = cum
    # 각 프레임이 속한 에피소드의 **마지막 전역 index**. 청크 조회를 여기서 잘라야 한다 --
    # lerobot 은 청크 질의를 에피소드로 클램프하는데(lerobot_dataset.py:911-925) odom 조회에는
    # 그 클램프가 없어서, 패딩 스텝이 다음 에피소드의 odom(0 에서 재시작)을 읽는다.
    # 실측(task03 t=186, chunk 30): 목표가 −0.993 rad 에서 0.000 으로 57° 점프하고
    # 30 스텝 중 24 개가 그 상태다. (frame, step) 쌍의 약 5.8%.
    last = np.zeros(out.shape[0], dtype=np.int64)
    gi = df["index"].to_numpy()
    for _, rows in pd.Series(gi).groupby(ep).groups.items():
        sel = gi[np.asarray(rows)]
        last[sel] = sel.max()
    return out, last


def apply_base_state(state: torch.Tensor, mode: str, odom=None) -> torch.Tensor:
    """Rewrite the base slots of one state vector for ``mode``; ``odom`` is (dist, heading)."""
    if mode == "vel":
        return state
    state = state.clone()
    if mode == "zero":
        state[..., BASE] = 0.0
    elif mode == "odom":
        state[..., BASE] = torch.as_tensor(odom, dtype=state.dtype)
    else:
        raise ValueError(f"base_state must be one of {BASE_STATE_MODES}, got {mode!r}")
    return state


def apply_base_action(action: torch.Tensor, mode: str, odom_rows, fps: float) -> torch.Tensor:
    """베이스 action 을 속도에서 **누적 위치**로 바꾼다 (H10, docs §49).

    팔이 잘 되는 이유는 **절대 관절각**이라 청크마다 목표를 다시 찍어 오차가 누적되지
    않기 때문이다. 베이스는 속도라 ``각도 = ∫속도·dt`` 로 적분돼 모든 스텝 오차가 쌓인다.
    이 변환은 베이스를 팔과 같은 구조로 만든다.

    스텝 k 의 목표는 **그 스텝을 실행한 뒤의 위치**다::

        target[k] = odom[t+k] + action_vel[k] / fps

    ``odom`` 테이블은 배타적(프레임 t 는 t 이전의 적분)이므로 위 식이 곧 ``odom[t+k+1]`` 이다.
    실기 배포는 차분으로 되돌린다: ``vel[k] = (target[k] - target[k-1]) * fps``,
    ``target[-1]`` 은 현재 오도메트리다.

    ⚠️ ``odom`` 은 ``observation.state`` 의 **측정** 속도를 적분한 것이다. 우리 데이터에서는
    ``action[14:16] == state[14:16]`` 이 100% 여서(docs §41) 같은 테이블을 쓸 수 있다.
    그 등식이 깨진 데이터셋에서는 action 쪽 테이블을 따로 만들어야 한다.
    """
    if mode == "vel":
        return action
    if mode != "odom":
        raise ValueError(f"base_action must be one of {BASE_ACTION_MODES}, got {mode!r}")
    action = action.clone()
    base = torch.as_tensor(odom_rows, dtype=action.dtype)
    if base.ndim == 1:                      # 프레임 하나
        action[..., BASE] = base + action[..., BASE] / fps
    else:                                   # 청크 (K, 2)
        k = min(base.shape[0], action.shape[0])
        action[:k, BASE] = base[:k] + action[:k, BASE] / fps
        if k < action.shape[0]:             # 에피소드 끝 패딩 -- 마지막 목표를 유지한다
            action[k:, BASE] = action[k - 1, BASE]
    return action


def _base_action_stats(stats: dict, mode: str, values: np.ndarray | None) -> dict:
    """누적 위치로 바꾼 베이스 칸의 action 통계. 정규화가 모델이 보는 것과 맞아야 한다."""
    if mode == "vel" or ACTION_KEY not in stats:
        return stats
    out = copy.deepcopy(stats)
    st = out[ACTION_KEY]
    new = {"mean": values.mean(0), "std": values.std(0),
           "min": values.min(0), "max": values.max(0)}
    # q* 도 함께 교체한다. 남겨 두면 속도 통계가 되고, NormalizationMode 를
    # QUANTILES/QUANTILE10 으로 바꾸는 순간 조용히 틀린다 (types.py:34-39).
    if values is not None:
        for q in ("q01", "q10", "q50", "q90", "q99"):
            if q in st:
                new[q] = np.quantile(values, float(q[1:]) / 100.0, axis=0)
    # q* 도 함께 교체한다. 남겨 두면 속도 통계가 되고, NormalizationMode 를
    # QUANTILES/QUANTILE10 으로 바꾸는 순간 조용히 틀린다 (types.py:34-39).
    if values is not None:
        for q in ("q01", "q10", "q50", "q90", "q99"):
            if q in st:
                new[q] = np.quantile(values, float(q[1:]) / 100.0, axis=0)
    for key, vec in new.items():
        if key in st:
            arr = np.asarray(st[key], dtype=np.float64).copy()
            arr[BASE] = vec
            st[key] = arr
    return out


def _base_state_stats(stats: dict, mode: str, values: np.ndarray | None) -> dict:
    """Stats for the replaced base slots, so normalization matches what the model sees."""
    if mode == "vel" or STATE_KEY not in stats:
        return stats
    out = copy.deepcopy(stats)
    st = out[STATE_KEY]
    if mode == "zero":
        new = {"mean": np.zeros(2), "std": np.zeros(2), "min": np.zeros(2), "max": np.zeros(2)}
    else:
        new = {"mean": values.mean(0), "std": values.std(0),
               "min": values.min(0), "max": values.max(0)}
    for name, vec in new.items():
        if name in st:
            arr = np.asarray(st[name], dtype=np.float64).copy()
            arr[BASE] = vec
            st[name] = arr
    return out


def apply_task_onehot(state: torch.Tensor, onehot: tuple[int, int] | None) -> torch.Tensor:
    """state 뒤에 태스크 원-핫 K 칸을 붙인다 (2호기 T7, docs S2-17).

    ACT 는 언어 입력이 없어 단일 모델이 지금 어느 단계인지 알 길이 없다. 매니페스트
    ``task_onehot: [i, K]`` 가 있으면 state 를 16+K 차원으로 늘리고 i 번째 칸만 1 로 둔다.
    학습(``ConcatLeRobotDataset``)과 채점(``eval_rollout.py``)이 **이 함수 하나**를 같이 쓴다.
    """
    if not onehot:
        return state
    i, k = int(onehot[0]), int(onehot[1])
    extra = torch.zeros(*state.shape[:-1], k, dtype=state.dtype)
    extra[..., i] = 1.0
    return torch.cat([state, extra], dim=-1)


def _task_onehot_meta(meta, k: int):
    """원-핫 칸의 통계(평균 0·표준편차 1 → 정규화 후에도 0/1)와 feature 모양을 늘린다.

    ``meta.info["features"]`` 는 datasets[0] 과 공유되는 dict 라 깊은 복사 후 고친다.
    """
    info = copy.deepcopy(meta.info)
    ft = info["features"][STATE_KEY]
    n = int(ft["shape"][0])
    ft["shape"] = [n + k]
    names = ft.get("names")
    if isinstance(names, list):
        ft["names"] = list(names) + [f"task_onehot_{j}" for j in range(k)]
    meta.info = info
    st = dict(meta.stats[STATE_KEY])
    fill = {"mean": 0.0, "std": 1.0, "min": 0.0, "max": 1.0}
    for key, val in st.items():
        arr = np.asarray(val)
        if arr.ndim and arr.shape[-1] == n:
            pad = np.full(arr.shape[:-1] + (k,), fill.get(key, 0.0 if not key.startswith("q") else 0.5),
                          dtype=arr.dtype)
            st[key] = np.concatenate([arr, pad], axis=-1)
    meta.stats = {**meta.stats, STATE_KEY: st}
    return meta


def _pop_arg(name: str, default: str | None = None) -> str:
    """Remove ``--name=value`` (or ``--name value``) from argv and return the value.

    Must run before draccus parses argv, which rejects unknown arguments.
    """
    for i, arg in enumerate(sys.argv):
        if arg == name and i + 1 < len(sys.argv):
            value = sys.argv[i + 1]
            del sys.argv[i : i + 2]
            return value
        if arg.startswith(f"{name}="):
            del sys.argv[i]
            return arg.split("=", 1)[1]
    if default is None:
        raise SystemExit(f"{name} is required")
    return default


def _sanitize_stats(stats: dict, label: str) -> dict:
    """Drop non-finite entries so one bad dataset cannot poison the aggregate.

    Several hub datasets ship ``std = nan`` on the base-velocity axes -- their base never
    moved and whatever computed the stats divided by zero. ``aggregate_stats`` propagates
    that to every dataset, normalization then divides by nan, and the loss is nan from the
    first step with nothing in the logs pointing at the cause.
    """
    out = copy.deepcopy(stats)
    for key, feature in out.items():
        for name, value in feature.items():
            arr = np.asarray(value, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                n = int(np.sum(~np.isfinite(arr)))
                logging.warning(
                    f"{label}: {key}/{name} has {n} non-finite value(s); treating them as 0"
                )
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            feature[name] = arr
    return out


def _floor_std(stats: dict) -> dict:
    """Give constant channels std=1 so normalization centers them instead of exploding.

    A channel that never varies (a frozen mobile base, a gripper held shut) aggregates to
    std ~ 0; dividing by that turns rounding noise into huge inputs.
    """
    out = copy.deepcopy(stats)
    for key, feature in out.items():
        if "std" not in feature:
            continue
        std = np.asarray(feature["std"], dtype=np.float64)
        flat = np.where(std < 1e-6)
        if flat[0].size:
            names = None
            logging.warning(
                f"{key}: {flat[0].size} channel(s) have no variance across the corpus"
                f" (indices {np.unique(flat[0]).tolist()}); using std=1 for them"
            )
            std = np.where(std < 1e-6, 1.0, std)
        feature["std"] = std
    return out


def _remap_stats(stats: dict, index_map: dict[str, list[int]]) -> dict:
    """Apply the per-feature column selection to the stats, matching the samples."""
    out = copy.deepcopy(stats)
    for key, idx in index_map.items():
        if key not in out:
            continue
        for stat_name, value in out[key].items():
            arr = np.asarray(value)
            if arr.ndim == 1 and arr.shape[0] > max(idx):
                out[key][stat_name] = arr[idx]
    return out


def _scale_map(entry: dict) -> dict[str, np.ndarray] | None:
    """Per-feature multiplier vector from a manifest ``scale`` block, or None."""
    spec = entry.get("scale")
    if not spec:
        return None
    vec = np.ones(16, dtype=np.float64)
    for dim, factor in spec.items():
        vec[int(dim)] = float(factor)
    return {ACTION_KEY: vec, STATE_KEY: vec}


def _scale_stats(stats: dict, scale: dict[str, np.ndarray]) -> dict:
    """Rescale the stats exactly as the samples are rescaled.

    ``count`` is a sample count, not a measurement; min/max/mean/std are all linear in the
    data and scale directly.
    """
    out = copy.deepcopy(stats)
    for key, vec in scale.items():
        if key not in out:
            continue
        for name, value in out[key].items():
            if name == "count":
                continue
            arr = np.asarray(value, dtype=np.float64)
            if arr.shape == vec.shape:
                out[key][name] = arr * vec
    return out


def _index_map(entry: dict) -> dict[str, list[int]] | None:
    """Per-feature column selection for one manifest entry, or None if it needs no fixing."""
    out = {}
    if entry.get("action_perm") == "base_first":
        out[ACTION_KEY] = BASE_FIRST_TO_BASE_LAST
    elif isinstance(entry.get("action_perm"), list):
        out[ACTION_KEY] = entry["action_perm"]
    if entry.get("state_select"):
        out[STATE_KEY] = entry["state_select"]
    elif ACTION_KEY in out:
        # state shares the action layout unless told otherwise
        out[STATE_KEY] = out[ACTION_KEY]
    return out or None


def _episode_rows(dataset: LeRobotDataset) -> pd.DataFrame:
    """Raw episode table including the ``stats/*`` columns that ``load_episodes`` drops."""
    files = sorted(glob.glob(str(Path(dataset.root) / "meta" / "episodes" / "**" / "*.parquet"),
                             recursive=True))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _frame_indices(dataset: LeRobotDataset, episodes: list[int] | None) -> np.ndarray | None:
    """Global row indices belonging to ``episodes``; ``None`` means the whole dataset."""
    if episodes is None:
        return None
    rows = _episode_rows(dataset).set_index("episode_index")
    keep = rows.loc[sorted(set(episodes) & set(rows.index))]
    spans = [
        np.arange(int(a), int(b), dtype=np.int64)
        for a, b in zip(keep["dataset_from_index"], keep["dataset_to_index"], strict=True)
    ]
    return np.concatenate(spans) if spans else np.empty(0, dtype=np.int64)


def _flat_floats(value) -> np.ndarray:
    """Read one stats cell into a flat float array without letting numpy guess.

    The episode parquet nests every element in its own one-element array --
    ``array([array([0.435])], dtype=object)`` for each image channel. Handing that to
    ``np.asarray(..., dtype=float)`` works today but emits a DeprecationWarning per cell and
    is slated to become an error, so unwrap it explicitly. Nesting is walked to any depth
    rather than assuming one level, and nothing is dropped.
    """
    arr = np.asarray(value)
    if arr.dtype != object:
        return arr.astype(np.float64).ravel()
    out: list[float] = []
    pending = list(arr.ravel())
    while pending:
        item = np.asarray(pending.pop(0))
        if item.dtype == object:
            pending = list(item.ravel()) + pending
        else:
            out.extend(item.astype(np.float64).ravel().tolist())
    return np.asarray(out, dtype=np.float64)


def _subset_stats(dataset: LeRobotDataset, episodes: list[int]) -> dict:
    """Normalization stats over the selected episodes only.

    Whole-dataset stats would be wrong here: ``task9-close-fridge-door`` keeps 1 episode out
    of 1897, and the 1896 discarded ones have a frozen base, so their std for the base axes
    is ~0. Normalizing by that blows the base channels up.
    """
    rows = _episode_rows(dataset)
    rows = rows[rows["episode_index"].isin(set(episodes))]
    stat_cols = [c for c in rows.columns if c.startswith("stats/")]
    keys = sorted({c.split("/")[1] for c in stat_cols})
    wanted = ("min", "max", "mean", "std", "count")

    per_episode = []
    for _, row in rows.iterrows():
        entry = {}
        for key in keys:
            got = {}
            for name in wanted:
                col = f"stats/{key}/{name}"
                if col not in rows.columns:
                    continue
                # lerobot validates shapes strictly: count is (1,), image stats are (3,1,1).
                # The parquet stores them nested, so unwrap and reshape rather than let
                # aggregation fail and silently fall back to whole-dataset stats.
                arr = _flat_floats(row[col])
                if name == "count":
                    arr = arr.reshape(1)
                elif "image" in key:
                    arr = arr.reshape(3, 1, 1)
                else:
                    arr = np.atleast_1d(arr)
                got[name] = arr
            if len(got) == len(wanted):
                entry[key] = got
        per_episode.append(entry)

    try:
        return aggregate_stats(per_episode)
    except Exception as exc:  # pragma: no cover - stats schema drift
        logging.warning(f"{dataset.repo_id}: per-episode stats aggregation failed ({exc});"
                        " falling back to whole-dataset stats")
        return dataset.meta.stats


class ConcatLeRobotDataset(torch_data.Dataset):
    """Several ``LeRobotDataset`` objects presented as one, with per-dataset column fixes.

    Only what ``lerobot_train`` touches is reproduced: ``__getitem__``/``__len__``,
    ``num_frames``, ``num_episodes``, and a ``meta`` carrying merged stats. The features,
    fps and camera keys are taken from the first dataset -- callers must pass datasets that
    agree on those (the manifest builder checks this).
    """

    def __init__(
        self,
        datasets: list[LeRobotDataset],
        perms: list[list[int] | None],
        episode_sets: list[list[int] | None] | None = None,
        scales: list[dict | None] | None = None,
        tasks: list[list[str] | None] | None = None,
        base_modes: list[str] | None = None,
        action_modes: list[str] | None = None,
        onehots: list | None = None,
    ):
        self.datasets = datasets
        self.onehots = onehots or [None] * len(datasets)
        self.base_modes = base_modes or ["vel"] * len(datasets)
        self.action_modes = action_modes or ["vel"] * len(datasets)
        # odom 테이블은 state·action 중 **하나라도** odom 이면 필요하다
        need = ["odom" if "odom" in (a, b) else "vel"
                for a, b in zip(self.base_modes, self.action_modes, strict=True)]
        tables = [odometry_table(d) if m == "odom" else (None, None)
                  for d, m in zip(datasets, need, strict=True)]
        self.odom = [t[0] for t in tables]
        self.odom_last = [t[1] for t in tables]
        self.perms = perms
        self.scales = scales or [None] * len(datasets)
        self.episode_sets = episode_sets or [None] * len(datasets)

        self.index_maps = [
            _frame_indices(d, eps) for d, eps in zip(datasets, self.episode_sets, strict=True)
        ]
        self.lengths = [len(m) if m is not None else len(d)
                        for m, d in zip(self.index_maps, datasets, strict=True)]
        self.offsets = np.cumsum([0] + self.lengths)

        self.num_frames = int(self.offsets[-1])
        self.num_episodes = sum(
            len(eps) if eps is not None else d.num_episodes
            for d, eps in zip(datasets, self.episode_sets, strict=True)
        )
        self.skipped = [0] * len(datasets)
        self.tasks = tasks or [None] * len(datasets)
        self._rng = random.Random(0)
        self.image_keys = list(datasets[0].meta.video_keys)
        self.target_hw = self._probe_image_size(0)
        self.resize_from = {}
        for i in range(1, len(datasets)):
            hw = self._probe_image_size(i)
            if hw != self.target_hw:
                self.resize_from[i] = hw
                logging.warning(
                    f"{datasets[i].repo_id}: images decode as {hw}, resizing to"
                    f" {self.target_hw} to match the rest"
                )
        self.meta = self._build_meta()

    def _probe_image_size(self, ds_idx: int) -> tuple[int, int]:
        index_map = self.index_maps[ds_idx]
        local = int(index_map[0]) if index_map is not None else 0
        sample = self.datasets[ds_idx][local]
        return tuple(sample[self.image_keys[0]].shape[-2:])

    def _build_meta(self):
        # Shallow copy: assigning here must not disturb datasets[0]'s own lookups.
        meta = copy.copy(self.datasets[0].meta)
        stats = []
        for i, (d, p, eps) in enumerate(
            zip(self.datasets, self.perms, self.episode_sets, strict=True)
        ):
            st = _subset_stats(d, eps) if eps is not None else d.meta.stats
            st = _sanitize_stats(st, d.repo_id)
            if p:
                st = _remap_stats(st, p)
            if self.scales[i] is not None:
                st = _scale_stats(st, self.scales[i])
            rows = self.index_maps[i] if self.index_maps[i] is not None else slice(None)
            if self.base_modes[i] == "odom":
                st = _base_state_stats(st, "odom", self.odom[i][rows])
            else:
                st = _base_state_stats(st, self.base_modes[i], None)
            if self.action_modes[i] == "odom":
                # action 목표는 odom[t] + vel[t]/fps 이므로 분포가 odom 과 거의 같다.
                # 한 스텝(최대 0.037 rad)만큼 차이 나는데 std 대비 작아 odom 통계를 쓴다.
                st = _base_action_stats(st, "odom", self.odom[i][rows])
            stats.append(st)
        meta.stats = _floor_std(aggregate_stats(stats))
        meta.info = {
            **self.datasets[0].meta.info,
            "total_episodes": self.num_episodes,
            "total_frames": self.num_frames,
        }
        meta.episodes = self._concat_episodes()
        if self.onehots[0]:
            meta = _task_onehot_meta(meta, int(self.onehots[0][1]))
        return meta

    def _concat_episodes(self):
        """Concatenate the episode tables, shifting the frame-index columns per dataset.

        Only needed by ``EpisodeAwareSampler`` (policies with ``drop_n_last_frames``);
        built anyway so the meta is not quietly wrong. Falls back to the first table if the
        schemas do not line up, which would only affect that sampler.
        """
        tables = []
        try:
            for i, d in enumerate(self.datasets):
                offset = int(self.offsets[i])
                ep = d.meta.episodes
                eps = self.episode_sets[i]
                if eps is not None:
                    keep = set(eps)
                    ep = ep.filter(lambda row, k=keep: row["episode_index"] in k)
                # Selected episodes are laid out back to back in the compacted index space,
                # so their spans are the running sum of their own lengths -- the original
                # from/to values no longer apply once episodes are dropped.
                lengths = [t - f for f, t in zip(ep["dataset_from_index"], ep["dataset_to_index"],
                                                 strict=True)]
                starts = np.cumsum([0] + lengths[:-1]) + offset
                ep = ep.remove_columns(["dataset_from_index", "dataset_to_index"])
                ep = ep.add_column("dataset_from_index", [int(x) for x in starts])
                ep = ep.add_column("dataset_to_index",
                                   [int(x + n) for x, n in zip(starts, lengths, strict=True)])
                tables.append(ep)
            common = set.intersection(*(set(t.column_names) for t in tables))
            tables = [t.select_columns(sorted(common)) for t in tables]
            return hf_datasets.concatenate_datasets(tables)
        except Exception as exc:  # pragma: no cover - schema drift across dataset versions
            logging.warning(f"episode table concat failed ({exc}); EpisodeAwareSampler unavailable")
            return self.datasets[0].meta.episodes

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, idx: int):
        ds_idx = int(np.searchsorted(self.offsets, idx, side="right") - 1)
        item = self._get_with_retry(ds_idx, idx - int(self.offsets[ds_idx]))
        if ds_idx in self.resize_from:
            for key in self.image_keys:
                if key in item:
                    img = item[key]
                    flat = img.reshape(-1, *img.shape[-3:])
                    flat = F.interpolate(flat, size=self.target_hw, mode="bilinear",
                                         align_corners=False)
                    item[key] = flat.reshape(*img.shape[:-2], *self.target_hw)

        index_map = self.perms[ds_idx]
        if index_map:
            for key, idx in index_map.items():
                if key in item:
                    item[key] = item[key].index_select(-1, torch.as_tensor(idx))

        choices = self.tasks[ds_idx]
        if choices:
            item["task"] = choices[0] if len(choices) == 1 else self._rng.choice(choices)

        scale = self.scales[ds_idx]
        if scale:
            for key, vec in scale.items():
                if key in item:
                    item[key] = item[key] * torch.as_tensor(vec, dtype=item[key].dtype)

        mode = self.base_modes[ds_idx]
        if mode != "vel" and STATE_KEY in item:
            odom = self.odom[ds_idx][int(item["index"])] if mode == "odom" else None
            item[STATE_KEY] = apply_base_state(item[STATE_KEY], mode, odom)

        amode = self.action_modes[ds_idx]
        if amode != "vel" and ACTION_KEY in item:
            # action 은 delta_timestamps 때문에 (K, 16) 청크다. 프레임 t 에서 시작하므로
            # odom 의 t..t+K-1 행이 필요하다.
            t = int(item["index"])
            k = item[ACTION_KEY].shape[0] if item[ACTION_KEY].ndim > 1 else 1
            # **에피소드 경계에서 자른다.** lerobot 은 청크 질의를 에피소드로 클램프하고
            # action_is_pad 를 세우지만 odom 조회에는 그 클램프가 없다 -- 안 자르면
            # 패딩 스텝이 다음 에피소드의 odom(0 재시작)을 읽어 목표가 57° 점프한다.
            end = int(self.odom_last[ds_idx][t])
            rows = self.odom[ds_idx][t: min(t + k, end + 1)]
            item[ACTION_KEY] = apply_base_action(
                item[ACTION_KEY], amode, rows, float(self.datasets[ds_idx].meta.fps))
        if self.onehots[ds_idx] and STATE_KEY in item:
            item[STATE_KEY] = apply_task_onehot(item[STATE_KEY], self.onehots[ds_idx])
        return item

    def _get_with_retry(self, ds_idx: int, local: int, attempts: int = 12):
        """Fetch one frame, retrying elsewhere if the video decoder refuses it.

        Attempt order: the frame itself, then it again, then two neighbours, then random
        positions. Adjacent frames usually live in the same video file, so retrying only
        those repeats the same failure -- the jump is what actually recovers.
        """
        index_map = self.index_maps[ds_idx]
        n = self.lengths[ds_idx]
        first_error = None
        for attempt in range(attempts):
            if attempt == 0 or attempt == 1:
                pos = local
            elif attempt <= 3:
                pos = (local + attempt - 1) % n
            else:
                pos = self._rng.randrange(n)
            real = int(index_map[pos]) if index_map is not None else pos
            try:
                return self.datasets[ds_idx][real]
            except Exception as exc:  # torchcodec raises bare RuntimeError
                if first_error is None:
                    first_error = exc
                self.skipped[ds_idx] += 1
        raise RuntimeError(
            f"{self.datasets[ds_idx].repo_id}: {attempts} attempts around frame {local}"
            f" failed to decode ({type(first_error).__name__}: {first_error})"
        ) from first_error

    def skip_report(self) -> str:
        total = int(sum(self.skipped))
        if not total:
            return "no frames were skipped for decode errors"
        worst = sorted(
            ((n, self.datasets[i].repo_id) for i, n in enumerate(self.skipped) if n),
            reverse=True,
        )
        detail = ", ".join(f"{repo}={n}" for n, repo in worst[:8])
        return f"skipped {total} undecodable frames ({detail})"

    def sample_weights(self, weights: list[float]) -> torch.Tensor:
        """Per-frame weights that give each dataset its requested share of samples."""
        total = sum(weights)
        per_frame = [
            (w / total) / max(n, 1) for w, n in zip(weights, self.lengths, strict=True)
        ]
        return torch.tensor(
            np.repeat(per_frame, self.lengths), dtype=torch.double
        )


def load_manifest(path: str) -> list[dict]:
    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"{path}: expected a non-empty JSON list")
    return entries


def build_dataset(cfg, entries: list[dict]) -> ConcatLeRobotDataset:
    image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )
    datasets, perms, episode_sets, scales, tasks, base_modes = [], [], [], [], [], []
    action_modes: list[str] = []
    delta_timestamps = None
    for entry in entries:
        repo_id = entry["repo_id"]
        mode = entry.get("base_state", "vel")
        if mode not in BASE_STATE_MODES:
            raise SystemExit(f"{repo_id}: base_state must be one of {BASE_STATE_MODES}, got {mode!r}")
        amode = entry.get("base_action", "vel")
        if amode not in BASE_ACTION_MODES:
            raise SystemExit(f"{repo_id}: base_action must be one of {BASE_ACTION_MODES}, got {amode!r}")
        # odom 은 **퍼뮤테이션·스케일 전** 의 observation.state[:, 14:16] 을 적분한다.
        # 퍼뮤테이션이 있으면 팔 관절각을 적분해 베이스 목표에 더하고, 스케일이 있으면
        # 스케일된 샘플에 raw odom 을 더한다 -- 둘 다 조용히 틀린다. 지금은 겹치는
        # 매니페스트가 없지만 서드파티를 합본에 넣는 순간 터진다.
        if "odom" in (mode, amode):
            for key in ("action_perm", "state_perm", "state_select", "layout", "scale"):
                if entry.get(key) is not None:
                    raise SystemExit(
                        f"{repo_id}: base_state/base_action=odom 은 {key!r} 와 함께 쓸 수 없다. "
                        f"odom 은 퍼뮤테이션·스케일 전 열을 적분하므로 결과가 어긋난다.")
        root = entry.get("root")
        if delta_timestamps is None:
            probe = LeRobotDatasetMetadata(repo_id, root=root)
            delta_timestamps = resolve_delta_timestamps(cfg.policy, probe)
        # `episodes` is deliberately not passed through: in lerobot 0.4.1 it only narrows
        # the download, never the sampling. ConcatLeRobotDataset applies it for real.
        ds_kwargs = {}
        if entry.get("tolerance_s") is not None:
            ds_kwargs["tolerance_s"] = float(entry["tolerance_s"])
        ds = LeRobotDataset(
            repo_id,
            root=root,
            delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=cfg.dataset.video_backend,
            **ds_kwargs,
        )
        datasets.append(ds)
        episode_sets.append(entry.get("episodes"))
        perms.append(_index_map(entry))
        scales.append(_scale_map(entry))
        aliases = entry.get("task_aliases") or ([entry["task"]] if entry.get("task") else None)
        tasks.append(aliases)
        base_modes.append(mode)
        action_modes.append(amode)

    _check_compatible(datasets, perms)
    onehots = [entry.get("task_onehot") for entry in entries]
    if any(onehots):
        ks = {int(o[1]) for o in onehots if o}
        if not all(onehots) or len(ks) != 1:
            raise SystemExit("task_onehot 은 모든 항목에 같은 K 로 있어야 한다 (예: [i, 4])")
        for o in onehots:
            if not 0 <= int(o[0]) < int(o[1]):
                raise SystemExit(f"task_onehot {o}: 색인이 범위 밖")
    concat = ConcatLeRobotDataset(datasets, perms, episode_sets, scales, tasks,
                                  base_modes, action_modes,
                                  onehots if any(onehots) else None)
    for i, (entry, perm) in enumerate(zip(entries, perms, strict=True)):
        eps = episode_sets[i]
        n_ep = len(eps) if eps is not None else datasets[i].num_episodes
        note = ""
        if perm:
            bits = []
            if ACTION_KEY in perm:
                bits.append("action reordered")
            if STATE_KEY in perm and len(perm[STATE_KEY]) != 16:
                bits.append(f"state {len(perm[STATE_KEY])}D selected")
            elif STATE_KEY in perm:
                bits.append("state reordered")
            note = f"  [{', '.join(bits)}]"
        if entry.get("task_aliases"):
            note += f"  [task: {len(entry['task_aliases'])}개 표현 무작위]"
        elif entry.get("task"):
            note += f"  [task 고정: {entry['task'][:40]}...]"
        if entry.get("scale"):
            note += f"  [rescaled dims {sorted(int(k) for k in entry['scale'])}]"
        if entry.get("tolerance_s") is not None:
            note += f"  [tolerance_s={entry['tolerance_s']}]"
        if entry.get("task_onehot"):
            note += f"  [task_onehot={entry['task_onehot']}]"
        if base_modes[i] != "vel":
            note += f"  [base_state={base_modes[i]}]"
        if action_modes[i] != "vel":
            note += f"  [base_action={action_modes[i]}]"
        if eps is not None:
            note += f"  [{datasets[i].num_episodes - n_ep} ep filtered out]"
        logging.info(
            f"  {entry['repo_id']:<60} {n_ep:>6} ep {concat.lengths[i]:>9,} frames{note}"
        )
    logging.info(f"  {'TOTAL':<60} {concat.num_episodes:>6} ep {concat.num_frames:>9,} frames")
    return concat


def _check_compatible(datasets: list[LeRobotDataset], maps: list[dict | None]) -> None:
    """Fail loudly on the mismatches that would otherwise train silently-wrong models.

    Shapes are compared *after* the per-dataset column selection, since that is what the
    policy actually sees.
    """
    ref = datasets[0].meta
    for ds, index_map in zip(datasets, maps, strict=True):
        if ds.meta.fps != ref.fps:
            raise SystemExit(f"{ds.repo_id}: fps {ds.meta.fps} != {ref.fps}")
        if sorted(ds.meta.camera_keys) != sorted(ref.camera_keys):
            raise SystemExit(f"{ds.repo_id}: cameras {ds.meta.camera_keys} != {ref.camera_keys}")
        for key in (ACTION_KEY, STATE_KEY):
            got = ds.meta.features[key]["shape"][0]
            if index_map and key in index_map:
                got = len(index_map[key])
            want = ref.features[key]["shape"][0]
            if got != want:
                raise SystemExit(
                    f"{ds.repo_id}: {key} shape ({got},) != ({want},)"
                    + ("  -- add a state_select/action_perm for it" if not index_map else "")
                )


def _pin_local_device() -> None:
    """Make this rank build its model on its own GPU instead of everyone piling onto one.

    ``make_policy`` ends with ``policy.to(cfg.device)`` (``policies/factory.py:305``) and
    ``cfg.device`` is a bare ``"cuda"``, which means the *current* device -- 0 for every
    rank. So all seven ranks allocate the 450M model on one card, accelerate then moves them
    to their own, and the caching allocator never returns that first allocation: ~1.2 GB per
    rank stays stranded, leaving one card ~8 GB heavier and close to OOM.

    ``CUDA_VISIBLE_DEVICES`` does not fix this -- it only changes *which* physical card ends
    up as device 0, so the pile just moves there. Naming the device explicitly does fix it,
    which is why this rewrites ``--policy.device`` to ``cuda:<local_rank>`` before draccus
    parses. (Newer lerobot uses ``accelerator.device`` here; 0.4.1 does not, and upgrading
    is not an option while Isaac Sim pins numpy 1.26.)
    """
    if not torch.cuda.is_available():
        return
    local_rank = None
    for var in ("LOCAL_RANK", "ACCELERATE_LOCAL_PROCESS_INDEX", "SLURM_LOCALID"):
        value = os.environ.get(var)
        if value is not None and value.isdigit():
            local_rank = int(value)
            break
    if local_rank is None or local_rank >= torch.cuda.device_count():
        return

    torch.cuda.set_device(local_rank)
    target = f"cuda:{local_rank}"
    for i, arg in enumerate(sys.argv):
        if arg.startswith("--policy.device="):
            sys.argv[i] = f"--policy.device={target}"
            return
        if arg == "--policy.device" and i + 1 < len(sys.argv):
            sys.argv[i + 1] = target
            return
    sys.argv.append(f"--policy.device={target}")


def main() -> None:
    _pin_local_device()
    manifest_path = _pop_arg("--multi.manifest")
    recycle_batches = int(_pop_arg("--multi.recycle-batches", "250"))
    entries = load_manifest(manifest_path)

    # draccus requires dataset.repo_id even though make_dataset is overridden below.
    # Point it at the first entry so its root/revision defaults stay coherent in the log.
    if not any(a.startswith("--dataset.repo_id") for a in sys.argv):
        sys.argv.append(f"--dataset.repo_id={entries[0]['repo_id']}")
        if entries[0].get("root"):
            sys.argv.append(f"--dataset.root={entries[0]['root']}")
    weights = [float(e.get("weight", 1.0)) for e in entries]
    # ``balance: true`` 는 가중치가 모두 같아도 **데이터셋별 몫**으로 뽑게 한다 (프레임 수 비례가 아니라).
    # 단일 모델(T7)에서 task06 이 프레임 수로 절반을 먹는 것을 막는다.
    use_weights = (any(w != weights[0] for w in weights)
                   or any(e.get("balance") for e in entries))

    holder: dict[str, ConcatLeRobotDataset] = {}

    def make_dataset(cfg):
        logging.info(f"Creating {len(entries)} datasets from {manifest_path}")
        dataset = build_dataset(cfg, entries)
        holder["dataset"] = dataset
        return dataset

    def _save_manifest_copy() -> None:
        """매니페스트를 ``<output_dir>/multi_manifest.json`` 에 남긴다.

        ``--multi.manifest`` 는 draccus 파싱 전에 argv 에서 지워지므로 저장된
        ``train_config.json`` 에 안 남는다 -- 그러면 체크포인트만 보고 이 정책의 베이스
        입출력이 위치인지 속도인지 알 수 없고 채점 쪽이 조용히 틀린다 (docs §50).

        **make_dataset 시점에 쓴다.** 더 일찍 쓰려고 디렉터리를 미리 만들면 lerobot 이
        「already exists and resume is False」 로 거부한다 (``lerobot_train.py:143``) --
        실제로 그 버그를 냈다.
        """
        out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), None)
        if not out:
            return
        d = Path(out)
        payload = json.dumps(entries, indent=1, ensure_ascii=False)

        def _write_when_ready() -> None:
            # lerobot 은 output_dir 을 **첫 체크포인트 저장 때** 만든다. 우리가 미리 만들면
            # "already exists and resume is False" 로 학습이 죽는다(실제로 겪었다).
            # 그래서 생기기를 기다렸다가 쓴다. 상한 4시간, 30초 간격.
            for _ in range(480):
                try:
                    if d.exists():
                        (d / "multi_manifest.json").write_text(payload, encoding="utf-8")
                        return
                except OSError as exc:
                    logging.warning(f"매니페스트 사본을 못 남겼다: {exc}")
                    return
                time.sleep(30)

        threading.Thread(target=_write_when_ready, daemon=True).start()

    _orig_make_dataset = make_dataset

    def make_dataset(*a, **kw):             # noqa: F811 -- 사본 저장을 끼운다
        _save_manifest_copy()
        return _orig_make_dataset(*a, **kw)

    lerobot_train.make_dataset = make_dataset

    # The wrapper carries two independent jobs: weighted sampling, and bounding how long a
    # worker lives. Either one alone is reason enough to install it -- recycling must not
    # quietly do nothing just because every dataset happens to share a weight.
    if use_weights or recycle_batches > 0:
        real_dataloader = torch_data.DataLoader

        class WeightedDataLoader(real_dataloader):
            def __init__(self, dataset, *args, sampler=None, shuffle=False, **kwargs):
                concat = holder.get("dataset")
                if sampler is None and concat is not None and dataset is concat:
                    batch_size = kwargs.get("batch_size") or 1
                    num_samples = (
                        recycle_batches * batch_size if recycle_batches > 0 else len(concat)
                    )
                    if use_weights:
                        per_frame = concat.sample_weights(weights)
                    else:
                        per_frame = torch.ones(len(concat), dtype=torch.double)
                    sampler = WeightedRandomSampler(
                        per_frame, num_samples=num_samples, replacement=True
                    )
                    shuffle = False
                    if recycle_batches > 0:
                        logging.info(
                            f"Workers recycle every {recycle_batches} batches"
                            " (bounds per-worker memory growth)"
                        )
                    if use_weights:
                        logging.info("Weighted sampling active: " + ", ".join(
                            f"{e['repo_id'].split('/')[-1]}={w:g}"
                            for e, w in zip(entries, weights, strict=True)
                        ))
                super().__init__(dataset, *args, sampler=sampler, shuffle=shuffle, **kwargs)

        torch_data.DataLoader = WeightedDataLoader

    try:
        lerobot_train.train()
    finally:
        dataset = holder.get("dataset")
        if dataset is not None:
            logging.info(dataset.skip_report())


if __name__ == "__main__":
    main()
