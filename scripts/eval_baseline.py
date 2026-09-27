#!/usr/bin/env python
"""관측을 전혀 안 쓰는 기준선을 **정책과 같은 채점 경로로** 잰다.

왜 있는가: 2026-09-27 까지 문서의 기준선(`mean_traj.json`, 29.8%)은 레포에 스크립트가 없는
일회성 계산이었고, 실제로 깨져 있었다 -- 평균 **속도** 프로파일을 에피소드 길이에 맞춰
늘려 적분했기 때문에 예측 총회전이 에피소드 길이와 r = -1.00 으로 묶였다. 회전량이 아니라
길이를 예측하는 기준선이었던 것이다. 그 숫자가 §42~§52 의 "기준선을 넘었다/못 넘었다"
판정을 전부 떠받치고 있었다 (docs §53).

여기서는 세 가지를 잰다. 전부 **관측을 안 본다** -- 영상도 state 도 읽지 않는다:

``zero``
    아무 것도 안 한다. 베이스 명령 0.
``const``
    적합 분할의 전역 평균 베이스 명령을 매 스텝 낸다 (차원별 상수).
``profile``
    적합 분할 에피소드를 시간 정규화해 평균 낸 프로파일을 채점 에피소드 길이로 되늘린다.
    **스텝별 지표(`base_step_mae`)의 바닥값이다.**
``fixed``
    같은 평균 프로파일을 **적합 분할의 평균 길이 그대로** 내고, 그 뒤로는 0 을 낸다.
    ``profile`` 과 달리 채점 에피소드 길이에 맞춰 늘리지 않으므로 적분값(총회전)이
    길이와 무관한 상수가 된다. **적분 지표(`rot%`)의 바닥값이고, 실기에 올릴 수도 있는
    형태다** -- 정책이 자기 길이만큼만 명령하고 멈추면 된다.

    ``const`` 와 ``profile`` 이 왜 적분 지표의 바닥이 아닌지: 둘 다 채점 길이만큼 속도를
    내므로 적분이 길이에 정비례한다. 옛 기준선 ``mean_traj`` 가 r = -1.00 으로 길이에
    묶였던 것과 같은 함정이다 (docs §53.1).

적합은 ``--fit-manifest`` (학습 분할), 채점은 ``--manifest`` (홀드아웃) 로 분리한다 --
같은 에피소드로 적합하고 채점하면 기준선이 부당하게 좋아진다.

팔/그리퍼 칸은 적합 분할 평균으로 채운다. 이 스크립트의 목적은 베이스 지표의 바닥이라
팔 수치는 참고용이다.

사용법::

    uv run python scripts/eval_baseline.py \\
        --fit-manifest configs/datasets/foundation_task03_iidtr.json \\
        --manifest     configs/datasets/foundation_task03_iidho.json \\
        --episodes 24 --kind profile --out /raid/kiro-ai/eval/BASE_profile.json
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "eval_rollout", Path(__file__).with_name("eval_rollout.py")
)
_er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_er)
_eo = _er._eo

from lerobot.datasets.lerobot_dataset import (  # noqa: E402
    LeRobotDataset,
    LeRobotDatasetMetadata,
)

GRID = 200          # 시간 정규화 격자


def _open(entry):
    meta = LeRobotDatasetMetadata(entry["repo_id"], entry.get("root"))
    fps = float(getattr(meta, "fps", _er.FPS) or _er.FPS)
    ds = LeRobotDataset(entry["repo_id"], root=entry.get("root"))
    return ds, fps


def _actions(ds, spans, eps):
    """에피소드별 원본 action 행렬 목록."""
    hf = ds.hf_dataset.with_format("numpy")
    act = np.asarray(hf["action"])
    return [act[spans[e][0]: spans[e][1]] for e in eps]


def _resample(x, n):
    src = np.linspace(0.0, 1.0, len(x))
    dst = np.linspace(0.0, 1.0, n)
    return np.stack([np.interp(dst, src, x[:, d]) for d in range(x.shape[1])], axis=1)


def build(kind, fit_segments):
    """적합 분할에서 예측기를 만든다. 반환값은 ``length -> (T, D)`` 함수다."""
    dim = fit_segments[0].shape[1]
    if kind == "zero":
        return lambda n: np.zeros((n, dim), dtype=np.float32)
    if kind == "const":
        mean = np.concatenate(fit_segments).mean(0)
        return lambda n: np.tile(mean, (n, 1)).astype(np.float32)
    if kind == "profile":
        prof = np.mean([_resample(s, GRID) for s in fit_segments], axis=0)
        return lambda n: _resample(prof, n).astype(np.float32)
    if kind == "fixed":
        prof = np.mean([_resample(s, GRID) for s in fit_segments], axis=0)
        hold = int(round(np.mean([len(s) for s in fit_segments])))

        def _fixed(n):
            out = np.zeros((n, dim), dtype=np.float32)
            take = min(hold, n)
            out[:take] = _resample(prof, hold)[:take]
            return out
        return _fixed
    raise SystemExit(f"모르는 기준선: {kind}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, help="채점할 분할 (홀드아웃)")
    ap.add_argument("--fit-manifest", required=True, help="기준선을 적합할 분할 (학습)")
    ap.add_argument("--kind", choices=("zero", "const", "profile", "fixed"), default="profile")
    ap.add_argument("--episodes", type=int, default=24)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    fit_entries = json.loads(Path(a.fit_manifest).read_text())
    entries = json.loads(Path(a.manifest).read_text())
    fit_by_repo = {e["repo_id"]: e for e in fit_entries}

    per_dataset, summary = {}, {}
    for entry in entries:
        repo = entry["repo_id"]
        if repo not in fit_by_repo:
            print(f"  {repo}: 적합 분할에 없다 -- 건너뜀")
            continue
        ds, fps = _open(entry)
        spans = _eo.episode_spans(ds, entry.get("episodes"))
        fit_spans = _eo.episode_spans(ds, fit_by_repo[repo].get("episodes"))
        overlap = set(spans) & set(fit_spans)
        if overlap:
            raise SystemExit(
                f"{repo}: 적합 분할과 채점 분할이 {len(overlap)}개 에피소드를 공유한다 "
                f"{sorted(overlap)[:5]}... -- 기준선이 부당하게 좋아진다.")

        predict = build(a.kind, _actions(ds, fit_spans, sorted(fit_spans)))
        chosen = _er.choose_episodes(spans, a.episodes)
        rows = []
        for ep in chosen:
            T = _actions(ds, spans, [ep])[0]
            rows.append(_er.score_pair(predict(len(T)), T, ep, fps))
        per_dataset[repo] = rows

        rt = np.array([r["rot_true"] for r in rows])
        re_ = np.array([r["rot_err"] for r in rows])
        summary[repo] = {
            "n": len(rows),
            "rot_pct": float(100 * np.abs(re_).sum() / np.abs(rt).sum()),
            "base_step_mae": float(np.mean([r["base_step_mae"] for r in rows])),
        }
        print(f"  {repo}: n={len(rows)} rot%={summary[repo]['rot_pct']:.1f} "
              f"base_step_mae={summary[repo]['base_step_mae']:.4f}")

    out = {"baseline": a.kind, "fit_manifest": a.fit_manifest, "manifest": a.manifest,
           "self_base": False, "summary": summary, "per_dataset": per_dataset}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"-> {a.out}")


if __name__ == "__main__":
    main()
