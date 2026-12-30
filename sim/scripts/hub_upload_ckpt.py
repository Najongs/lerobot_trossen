#!/usr/bin/env python3
"""학습 체크포인트 하나를 허브(kiroaiseoul/<name>, 기본 private)에 올린다 — 2호기·로봇 PC 로 넘기는 통로.

사용:
  uv run --no-sync python scripts/hub_upload_ckpt.py <run> <step> [--name NAME] [--public] [--root /raid/kiro-ai/outputs/act]
  예) uv run --no-sync python scripts/hub_upload_ckpt.py exp_all11_tph_s2000 120000
      → kiroaiseoul/NAJY_act_all11_tph_120k_s2000 (private)

올리는 것: <root>/<run>/checkpoints/<step>/pretrained_model/* (config·가중치·전/후처리기·train_config) +
<root>/<run>/multi_manifest.json (학습 매니페스트 사본 — 채점 도구가 플래그를 여기서 읽는다) + README.md(출처·sha256).
받는 쪽은 `sha256sum model.safetensors` 가 README 의 값과 같은지 본다.

이름 규칙: NAJY_act_all11_<run 에서 exp_all11_ 를 뗀 것>_<step/1000>k — seed 접미사(_s1000)는 run 이름에 이미 있다.
⚠️ 로봇 PC 의 scripts/eval_chain.sh 가 기다리는 이름(NAJY_act_all11_tph_27D_120k_s1000)과 **일부러 다르다** —
분석용 업로드가 실기 go 신호로 읽히지 않게. 실기 후보로 확정되면 --name 으로 그 이름에 다시 올린다.
토큰: ~/.cache/huggingface/token (kiroaiseoul). 레포에 토큰을 적지 마라.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("step", type=int)
    ap.add_argument("--name", default=None, help="허브 레포 이름(kiroaiseoul/ 뒤). 기본은 run·step 에서 만든다")
    ap.add_argument("--public", action="store_true", help="기본 private")
    ap.add_argument("--root", default="/raid/kiro-ai/outputs/act")
    ap.add_argument("--owner", default="kiroaiseoul")
    args = ap.parse_args()

    run_dir = Path(args.root) / args.run
    ckpt = run_dir / "checkpoints" / f"{args.step:06d}" / "pretrained_model"
    if not (ckpt / "model.safetensors").exists():
        print(f"!! 체크포인트가 없다: {ckpt}", file=sys.stderr)
        return 2
    manifest = run_dir / "multi_manifest.json"
    name = args.name or f"NAJY_act_all11_{re.sub(r'^exp_all11_', '', args.run)}_{args.step // 1000}k"
    repo_id = f"{args.owner}/{name}"

    digest = sha256(ckpt / "model.safetensors")
    log = Path("/raid/kiro-ai/logs/act") / f"{args.run}.log"
    launch = ""
    if log.exists():
        with open(log, errors="replace") as f:
            for line in f:
                if line.startswith("=== launch"):
                    launch = line.strip()
                    break
    cfg = json.loads((ckpt / "config.json").read_text())
    feats = {k: v.get("shape") for k, v in {**cfg.get("input_features", {}), **cfg.get("output_features", {})}.items()}
    flags = {}
    if manifest.exists():
        entries = json.loads(manifest.read_text())
        e0 = entries[0] if isinstance(entries, list) else entries
        flags = {k: e0.get(k) for k in ("trim_idle", "pad_hold", "progress", "env_stage_token", "image_dropout", "boundary_hold", "image_affine", "mask_state_dims", "state_dropout") if k in e0}

    readme = f"""---
license: apache-2.0
tags: [lerobot, act, robotics, trossen-mobile-ai]
---
# {name}

NAJY 11단계 ACT 체크포인트 (1호기 DGX_1 학습). 분석·채점용 업로드 — 실기 배포 후보 확정과는 별개.

| 항목 | 값 |
|---|---|
| run | `{args.run}` step {args.step} |
| 학습 로그 첫 줄 | `{launch or '?'}` |
| features | `{json.dumps(feats)}` |
| 매니페스트 플래그(첫 항목) | `{json.dumps(flags, ensure_ascii=False)}` |
| model.safetensors sha256 | `{digest}` |

받은 뒤: `sha256sum model.safetensors` 가 위와 같은지. 채점 도구는 같은 폴더의 `multi_manifest.json` 에서 플래그를 읽는다
(`--checkpoint <이 폴더>`; `pretrained_model` 구조 그대로이므로 `stage_cond_diag.py` 등에 바로 쓴다).
배경: trossen-ai-simulation `docs/mobile_base_investigation.md` §94.
"""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, private=not args.public, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "pretrained_model"
        stage.mkdir()
        for p in ckpt.iterdir():
            os.symlink(p, stage / p.name)
        if manifest.exists():
            os.symlink(manifest, stage / "multi_manifest.json")
        (stage / "README.md").write_text(readme)
        api.upload_folder(repo_id=repo_id, folder_path=str(stage), commit_message=f"{args.run} step {args.step}")
    url = f"https://huggingface.co/{repo_id}"
    print(f"OK {repo_id} ({'public' if args.public else 'private'}) sha256={digest[:16]}… {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
