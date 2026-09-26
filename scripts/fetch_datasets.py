#!/usr/bin/env python
"""Download the training corpus into ``HF_LEROBOT_HOME`` and verify it actually loads.

Counting files after a download is not enough: the GIST delivery shipped 24 zero-row
parquet files that pass any size/count check and then blow up inside pyarrow with
``BatchSize must be greater than 0``, taking the whole dataset with them. So every
dataset is opened with ``LeRobotDataset`` here, and any empty parquet found is moved
aside before that check.

Usage::

    HF_LEROBOT_HOME=/raid/kiro-ai/lerobot uv run scripts/fetch_datasets.py \
        --curated configs/datasets/hub_candidates.json
"""

import argparse
import glob
import json
import os
import shutil
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import pyarrow.parquet as pq  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

KIRO = [
    "task01_move_to_tube_rack", "task02_pickup_tubes", "task03_turn_to_face_beaker",
    "task04_pour_liquid_from_tubes_to_beaker", "task05_tube_disposal",
    "task06_pickup_beaker_and_move_to_refrigerator", "task07_open_refrigerator",
    "task08_takeout_and_put_beaker", "task09_close_refrigerator", "task10_move_to_beaker_shelf",
    "task11_place_beaker_on_the_shelf",
]

# _14D 변형은 받지 않는다: observation.state 가 14D(베이스 2축 없음)라 16D 코퍼스와 섞을 수 없다.


def quarantine_empty_parquet(root: Path, bin_dir: Path) -> list[str]:
    """Move zero-row parquet files out of the dataset; they are inert but break loading."""
    moved = []
    for f in sorted(glob.glob(str(root / "**" / "*.parquet"), recursive=True)):
        try:
            if pq.ParquetFile(f).metadata.num_rows > 0:
                continue
        except Exception:
            pass  # unreadable counts as bad
        rel = Path(f).relative_to(root)
        dst = bin_dir / root.name / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(f, dst)
        moved.append(str(rel))
    return moved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curated", default="configs/datasets/hub_candidates.json")
    ap.add_argument("--groups", nargs="*", default=["kiro", "hub"], choices=["kiro", "hub"])
    ap.add_argument("--quarantine", default="data/_quarantine")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    from lerobot.utils.constants import HF_LEROBOT_HOME

    repos = []
    if "kiro" in args.groups:
        repos += [f"kiroaiseoul/{n}" for n in KIRO]
    if "hub" in args.groups:
        repos += [d["repo"] for d in json.loads(Path(args.curated).read_text())]

    print(f"저장 위치: {HF_LEROBOT_HOME}")
    print(f"대상: {len(repos)} repos\n")
    if args.dry_run:
        for r in repos:
            print(" ", r)
        return

    bin_dir = Path(args.quarantine)
    failed = []
    for i, repo in enumerate(repos, 1):
        root = HF_LEROBOT_HOME / repo
        print(f"[{i}/{len(repos)}] {repo}", flush=True)
        snapshot_download(repo, repo_type="dataset", local_dir=str(root))

        moved = quarantine_empty_parquet(root, bin_dir)
        if moved:
            print(f"    빈 parquet {len(moved)}개 격리: {moved}", flush=True)

        try:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            ds = LeRobotDataset(repo, root=str(root))
            size = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
            print(f"    OK  {ds.num_episodes:>5} ep  {len(ds):>9,} frames  {size/1e9:.2f} GB",
                  flush=True)
        except Exception as exc:
            cause = exc
            while cause.__cause__ is not None:
                cause = cause.__cause__
            failed.append((repo, f"{type(cause).__name__}: {str(cause)[:160]}"))
            print(f"    로딩 실패: {failed[-1][1]}", flush=True)

    print()
    if failed:
        print(f"로딩 실패 {len(failed)}개:")
        for repo, err in failed:
            print(f"  {repo}: {err}")
    else:
        print(f"{len(repos)}개 전부 다운로드·로딩 확인 완료")


if __name__ == "__main__":
    main()
