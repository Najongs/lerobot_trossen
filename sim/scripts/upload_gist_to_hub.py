"""GIST 배포본(data/gist/*)을 kiroaiseoul 네이밍 + _gist 접미사로 허브에 올린다.

압축 푼 그대로 1:1 업로드한다. _0804 변형본은 별도 repo(`..._gist_0804`)로 간다.
labels.csv 는 허브 표준 파일이 아니라서 repo 루트에 같이 넣는다.
원본 디렉토리는 건드리지 않고, 하드링크 스테이징(cp -al, 추가 용량 0)으로 올린다.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

SRC = Path("data/gist")
STAGE = Path("/tmp/claude-1000/-home-kiro-ai-NAJY-trossen-ai-simulation/"
             "c8bb21f8-0c39-4edc-ad39-565c510e3b8f/scratchpad/hub_stage")

# GIST 배포명 -> kiroaiseoul 스테이지명. 번호가 같은 작업을 가리키는 것은
# 양쪽 meta/tasks.parquet 문구 대조로 확인했다 (task6/7은 kiro 쪽에 GIST 문구가 그대로 있음).
NAME_MAP = {
    "task1-move-to-tube-rack": "task01_move_to_tube_rack",
    "task2-pick-two-tubes-from-rack": "task02_pickup_tubes",
    "task3-scan-and-move-to-beaker": "task03_turn_to_face_beaker",
    "task4-pour-tubes-into-leftmost-beaker": "task04_pour_liquid_from_tubes_to_beaker",
    "task5-dispose-empty-tubes-in-tray": "task05_tube_disposal",
    "task6-shake-beaker-and-move-to-fridge": "task06_pickup_beaker_and_move_to_refrigerator",
    "task7-open-fridge-door": "task07_open_refrigerator",
    "task8-swap-beakers-in-fridge": "task08_takeout_and_put_beaker",
    "task9-close-fridge-door": "task09_close_refrigerator",
    "task10-move-to-beaker-storage-shelf": "task10_move_to_beaker_shelf",
    # kiro 쪽에 대응 repo가 없어 사용자가 지정한 이름
    "task11-place-beaker-on-storage-shelf": "task11_place_beaker_on_the_shelf",
}

README = """---
license: apache-2.0
task_categories:
- robotics
tags:
- LeRobot
- mobile-ai
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# {repo}

GIST AI Lab이 수집한 11스테이지 실험실 프로토콜 데이터 중 **stage {stage}** 입니다.
kiroaiseoul 네이밍(`{kiro}`)에 맞춰 재배포한 사본이고, 원본 배포명은 `{src}` 입니다.
{variant}

- **Task:** "{task}"
- **Episodes:** {eps:,} / **Frames:** {frames:,}
- **FPS:** {fps} · **robot_type:** {robot} · **codebase_version:** {ver}
- **Cameras:** cam_high, cam_left_wrist, cam_right_wrist (480x640x3, {codec})
- **action / observation.state:** 16D (Mobile AI — base 2 + left 7 + right 7)

## labels.csv

원본 배포에 동봉돼 있던 에피소드 단위 라벨이다. LeRobot 표준 파일이 아니라 repo 루트에 따로 둔다.
컬럼은 `episode_id, task_scenario, success, data_issue`.

| | episodes |
| --- | ---: |
| 전체 | {eps:,} |
| `success == 1` | {ok:,} |
| `data_issue` 있음 | {issues:,} |
| **학습 권장 (`success == 1` & `data_issue` 없음)** | **{clean:,}** |

`data_issue` 는 전 스테이지 통틀어 `mobile_base_not_captured` 한 종류뿐이다 — 모바일 베이스
상태가 고정값으로 기록돼 base 2D가 무의미해진 에피소드다. 팔 동작만 쓰는 경우엔 문제가 없지만
base를 학습에 넣는다면 걸러야 한다.

```python
import pandas as pd
lab = pd.read_csv("labels.csv")
keep = lab[(lab.success == 1) & (lab.data_issue.isna())]
episodes = sorted(int(e.removeprefix("ep_")) for e in keep.episode_id)
```
"""

VARIANT_NOTE = {
    "orig": "\n> 이 스테이지는 GIST가 **원본과 `_0804` 재수집본을 둘 다** 배포했다. 이쪽이 원본이고,"
            "\n> 재수집본은 [`{other}`](https://huggingface.co/datasets/{other}) 에 있다."
            " 베이스 결함률은 대체로 재수집본이 더 낮다.\n",
    "0804": "\n> 이 스테이지는 GIST가 **원본과 `_0804` 재수집본을 둘 다** 배포했다. 이쪽이 0804 재수집본이고,"
            "\n> 원본은 [`{other}`](https://huggingface.co/datasets/{other}) 에 있다.\n",
    "only": "",
}


def plan():
    """(src_dir, repo_name, variant, sibling_repo) 목록을 만든다."""
    out = []
    dirs = sorted(p.name for p in SRC.iterdir() if p.is_dir())
    for d in dirs:
        base = re.sub(r"_0804$", "", d)
        kiro = NAME_MAP[base]
        is_0804 = d.endswith("_0804")
        repo = f"{kiro}_gist_0804" if is_0804 else f"{kiro}_gist"
        has_sibling = (base + "_0804") in dirs and base in dirs
        if not has_sibling:
            variant, other = "only", None
        else:
            variant = "0804" if is_0804 else "orig"
            other = f"kiroaiseoul/{kiro}_gist" if is_0804 else f"kiroaiseoul/{kiro}_gist_0804"
        out.append((d, repo, variant, other))
    return out


def build_stage(src_dir: str, repo: str, variant: str, other: str | None) -> Path:
    src = SRC / src_dir
    dst = STAGE / repo
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)

    # 하드링크 복사 — 같은 파일시스템이라 추가 용량이 들지 않는다.
    for sub in ("data", "videos", "meta"):
        subprocess.run(["cp", "-al", str(src / sub), str(dst / sub)], check=True)

    labels_src = SRC / f"{src_dir}_labels.csv"
    shutil.copy(labels_src, dst / "labels.csv")

    info = json.loads((src / "meta" / "info.json").read_text())
    codec = next(
        (v.get("info", {}).get("video.codec")
         for v in info["features"].values()
         if isinstance(v, dict) and v.get("dtype") == "video"),
        "unknown",
    )
    task = pd.read_parquet(src / "meta" / "tasks.parquet").index.tolist()[0]
    lab = pd.read_csv(labels_src)
    clean = int(((lab.success == 1) & (lab.data_issue.isna())).sum())

    (dst / "README.md").write_text(README.format(
        repo=repo,
        stage=int(re.match(r"task(\d+)", src_dir).group(1)),
        kiro=NAME_MAP[re.sub(r"_0804$", "", src_dir)],
        src=src_dir,
        variant=VARIANT_NOTE[variant].format(other=other) if other else "",
        task=task,
        eps=info["total_episodes"],
        frames=info["total_frames"],
        fps=info["fps"],
        robot=info.get("robot_type", "?"),
        ver=info["codebase_version"],
        codec=codec,
        ok=int((lab.success == 1).sum()),
        issues=int(lab.data_issue.notna().sum()),
        clean=clean,
    ))
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="이 GIST 디렉토리들만 처리")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--private", action="store_true")
    args = ap.parse_args()

    api = HfApi()
    items = plan()
    if args.only:
        items = [it for it in items if it[0] in args.only]

    for i, (src_dir, repo, variant, other) in enumerate(items, 1):
        repo_id = f"kiroaiseoul/{repo}"
        size = sum(f.stat().st_size for f in (SRC / src_dir).rglob("*") if f.is_file())
        print(f"\n[{i}/{len(items)}] {src_dir}  ->  {repo_id}  ({size/1e9:.2f} GB)", flush=True)
        if args.dry_run:
            continue

        api.create_repo(repo_id, repo_type="dataset", private=args.private, exist_ok=True)
        folder = build_stage(src_dir, repo, variant, other)
        api.upload_large_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(folder),
            print_report_every=60,
        )
        print(f"[{i}/{len(items)}] DONE {repo_id}", flush=True)
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
