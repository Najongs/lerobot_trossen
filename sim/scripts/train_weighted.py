#!/usr/bin/env python
"""Train a LeRobot policy on a merged dataset with a controllable mixing ratio.

LeRobot 0.4.1 cannot load two datasets at once (``factory.py`` raises
``NotImplementedError`` for a list of ``repo_id``), so datasets must be merged on
disk first. But a merged dataset is sampled uniformly over frames, which pins the
mixing ratio to the frame-count ratio. When the two sources differ a lot in size
-- e.g. 40,549 vs 730,881 frames -- the smaller one is effectively drowned out.

This wrapper leaves ``lerobot_train`` untouched and swaps in a
``WeightedRandomSampler`` so the effective ratio is whatever you ask for. It works
because ``lerobot_train`` builds its loader as ``torch.utils.data.DataLoader(...)``,
i.e. an attribute lookup on the module at call time, so replacing that attribute
takes effect without editing the training code.

Usage (same as lerobot_train, plus two arguments)::

    accelerate launch --num_processes=8 scripts/train_weighted.py \
        --mix.head_episodes=101 --mix.head_frac=0.5 \
        --policy.type=act --dataset.repo_id=<merged> --output_dir=<out> --steps=60000

``--mix.head_episodes`` is the episode count of the dataset listed FIRST in the
merge; frames before its boundary are the "head", the rest are the "tail".
``--mix.head_frac`` is the head's target share of sampled frames.
"""

import logging
import sys

import torch
import torch.utils.data as torch_data
from torch.utils.data import WeightedRandomSampler

import lerobot.scripts.lerobot_train as lerobot_train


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


def _build_sampler(dataset, head_episodes: int, head_frac: float) -> WeightedRandomSampler:
    """Weight frames so the head dataset gets `head_frac` of the sampled mass."""
    boundary = int(dataset.meta.episodes[head_episodes]["dataset_from_index"])
    total = len(dataset)
    if not 0 < boundary < total:
        raise SystemExit(f"bad boundary {boundary} for dataset of {total} frames")

    weights = torch.empty(total, dtype=torch.double)
    weights[:boundary] = head_frac / boundary
    weights[boundary:] = (1.0 - head_frac) / (total - boundary)

    logging.info(
        f"weighted sampler: head=[0,{boundary}) {boundary} frames -> {head_frac:.1%}, "
        f"tail=[{boundary},{total}) {total - boundary} frames -> {1 - head_frac:.1%}"
    )
    return WeightedRandomSampler(weights, num_samples=total, replacement=True)


def main() -> None:
    head_episodes = int(_pop_arg("--mix.head_episodes"))
    head_frac = float(_pop_arg("--mix.head_frac", "0.5"))
    if not 0.0 < head_frac < 1.0:
        raise SystemExit(f"--mix.head_frac must be in (0, 1), got {head_frac}")

    original_dataloader = torch_data.DataLoader
    applied = False

    # Must stay a *class*: accelerate does `isinstance(obj, torch.utils.data.DataLoader)`
    # in `Accelerator._prepare_one`, which raises TypeError if the attribute is a
    # function. Subclassing also keeps that isinstance check True for our instance.
    class WeightedDataLoader(original_dataloader):
        def __init__(self, dataset, *args, sampler=None, batch_sampler=None, shuffle=False, **kwargs):
            nonlocal applied
            # lerobot_train passes sampler=None for policies without `drop_n_last_frames`
            # (ACT); an EpisodeAwareSampler would already be set for the others.
            if not applied and sampler is None and batch_sampler is None and hasattr(dataset, "meta"):
                sampler = _build_sampler(dataset, head_episodes, head_frac)
                shuffle = False
                applied = True
                # Restore immediately so nothing else (accelerate rebuilds loaders
                # internally) gets a sampler injected behind our back.
                torch_data.DataLoader = original_dataloader
            super().__init__(
                dataset, *args, sampler=sampler, batch_sampler=batch_sampler, shuffle=shuffle, **kwargs
            )

    torch_data.DataLoader = WeightedDataLoader
    try:
        lerobot_train.train()
    finally:
        torch_data.DataLoader = original_dataloader
        if not applied:
            # Fail loudly rather than silently training on the natural ratio, which
            # is what a future lerobot version could cause by building its loader
            # differently.
            logging.error("weighted sampler was NEVER applied -- ratio is unchanged!")


if __name__ == "__main__":
    main()
