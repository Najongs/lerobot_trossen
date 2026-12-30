#!/usr/bin/env python
"""Reserve episodes for offline evaluation, before they can leak into training.

Only GIST and kiro episodes are held out: those are the stages we actually care about
evaluating, and the third-party sets exist for diversity rather than as a target.

The split is deterministic (seeded by repo id) so the same episodes come back on every
regeneration -- a held-out set that shifts between runs is not a held-out set.
"""

import argparse
import glob
import json
import random
from pathlib import Path

import pandas as pd

FRACTION = 0.02      # of each dataset
MIN_EPISODES = 3     # enough for a stable per-stage number
MAX_EPISODES = 50    # no need for more; every one of these is lost to training
MAX_SHARE = 0.20     # never gut a small dataset
MIN_DATASET = 20     # below this, keep everything for training instead


def episodes_of(entry: dict) -> list[int]:
    if entry.get("episodes") is not None:
        return list(entry["episodes"])
    root = Path(entry["root"]) if entry.get("root") else Path("/raid/kiro-ai/lerobot") / entry["repo_id"]
    rows = pd.concat(
        [pd.read_parquet(f, columns=["episode_index"])
         for f in sorted(glob.glob(str(root / "meta" / "episodes" / "**" / "*.parquet"), recursive=True))],
        ignore_index=True,
    )
    return [int(i) for i in rows["episode_index"]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/datasets/foundation.json")
    ap.add_argument("--out", default="configs/datasets/holdout.json")
    ap.add_argument("--groups", nargs="*", default=["gist", "kiro"])
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    holdout = {}
    for entry in manifest:
        repo = entry["repo_id"]
        group = "gist" if repo.startswith("gist/") else ("kiro" if repo.startswith("kiroaiseoul/") else "hub")
        if group not in args.groups:
            continue
        eps = sorted(episodes_of(entry))
        if len(eps) < MIN_DATASET:
            # Holding out of a tiny dataset costs more in training signal than it buys
            # in evaluation -- task9-close-fridge-door has exactly one usable episode.
            continue
        n = min(
            max(round(FRACTION * len(eps)), MIN_EPISODES),
            MAX_EPISODES,
            max(int(MAX_SHARE * len(eps)), 1),
        )
        rng = random.Random(f"holdout:{repo}")
        holdout[repo] = sorted(rng.sample(eps, min(n, len(eps))))

    Path(args.out).write_text(json.dumps(holdout, indent=1))
    print(f"{'dataset':<58} {'전체':>6} {'held-out':>9}")
    for repo, eps in sorted(holdout.items()):
        total = len(episodes_of(next(e for e in manifest if e["repo_id"] == repo)))
        print(f"{repo:<58} {total:>6} {len(eps):>9}")
    print(f"\n총 {len(holdout)}개 데이터셋에서 {sum(len(v) for v in holdout.values())} 에피소드 예약")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
