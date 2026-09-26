#!/usr/bin/env python
"""``eval_rollout.py`` 와 같은 롤아웃을 temporal ensembling 을 켜고 돈다.

ACT 는 ``temporal_ensemble_coeff`` 를 네이티브 지원하지만 ``n_action_steps == 1`` 을
요구한다 -- 매 스텝 재질의하고 겹치는 청크를 지수가중 평균한다(Zhao et al. 2023, Alg.2).
``eval_rollout.py`` 는 ``predict_action_chunk`` 를 직접 불러 큐를 우회하므로 앙상블이
적용되지 않는다. 그래서 ``select_action`` 을 쓰는 경로를 따로 둔다.

앙상블은 청크 이음매의 불연속을 없애는 장치다. 베이스는 속도라 이음매의 튐이 곧바로
적분돼 각도 오차가 되므로, 팔보다 이득이 클 수 있다 -- 그게 이 스크립트로 재려는 것이다.

``--coeff`` 는 ACT 관례를 따른다: 양수면 오래된 예측에 가중치를 더 준다(0.01 이 논문 기본값),
0 이면 균등, 음수면 최신을 선호한다.

사용법::

    uv run python scripts/eval_rollout_ens.py \\
        --checkpoint /raid/kiro-ai/outputs/act/task03/checkpoints/last/pretrained_model \\
        --manifest configs/datasets/foundation_task03.json \\
        --episodes 10 --coeff 0.01
"""

import argparse
import importlib.util
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

_spec = importlib.util.spec_from_file_location(
    "eval_offline", Path(__file__).with_name("eval_offline.py")
)
_eo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eo)
tm = _eo.tm

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import (  # noqa: E402
    LeRobotDataset,
    LeRobotDatasetMetadata,
)
from lerobot.policies.factory import get_policy_class, make_pre_post_processors  # noqa: E402

FPS = 30.0
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = [6, 13]
BASE_X, BASE_TH = 14, 15


def load_with_ensemble(checkpoint: str, device: str, coeff: float | None):
    """체크포인트를 열되 앙상블 설정을 덮어쓴다.

    coeff 를 주면 n_action_steps 를 1 로 낮춰야 한다 -- ACT 설정이 그 조합만 허용한다
    (configuration_act.py:148). 모델 가중치는 그대로이고 실행 방식만 바뀐다.
    """
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = device
    if coeff is not None:
        cfg.n_action_steps = 1
        cfg.temporal_ensemble_coeff = coeff
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=checkpoint)
    return cfg, policy, pre, post


@torch.no_grad()
def rollout(entry, cfg, policy, pre, post, device, n_episodes, max_frames):
    kwargs = {}
    if entry.get("tolerance_s") is not None:
        kwargs["tolerance_s"] = float(entry["tolerance_s"])
    meta = LeRobotDatasetMetadata(entry["repo_id"], entry.get("root"))
    ds = LeRobotDataset(entry["repo_id"], root=entry.get("root"),
                        delta_timestamps=resolve_delta_timestamps(cfg, meta), **kwargs)

    index_map = tm._index_map(entry)
    scale = tm._scale_map(entry)
    spans = _eo.episode_spans(ds, entry.get("episodes"))
    chosen = sorted(spans)[:: max(1, len(spans) // max(n_episodes, 1))][:n_episodes]

    rows = []
    for ep in chosen:
        lo, hi = spans[ep]
        if max_frames:
            hi = min(hi, lo + max_frames)
        policy.reset()                       # 에피소드마다 앙상블 버퍼를 비운다

        P, T = [], []
        for t in range(lo, hi):
            item = ds[t]
            if index_map:
                for key, order in index_map.items():
                    if key in item:
                        item[key] = item[key].index_select(-1, torch.as_tensor(order))
            if scale:
                for key, vec in scale.items():
                    if key in item:
                        item[key] = item[key] * torch.as_tensor(vec, dtype=item[key].dtype)

            truth = item["action"][0].numpy()          # 이 프레임의 정답 한 스텝
            batch = {}
            for k, v in item.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.unsqueeze(0).to(device)
                elif isinstance(v, str):
                    batch[k] = [v]
            batch.pop("action", None)

            act = policy.select_action(pre(batch))
            P.append(post(act)[0].float().cpu().numpy())
            T.append(truth)

        P = np.stack(P); T = np.stack(T)
        rows.append({
            "episode": int(ep), "frames": int(len(P)),
            "arm_mae": float(np.abs(P[:, ARM] - T[:, ARM]).mean()),
            "grip_mae": float(np.abs(P[:, GRIP] - T[:, GRIP]).mean()),
            "rot_pred": float(np.degrees(P[:, BASE_TH].sum() / FPS)),
            "rot_true": float(np.degrees(T[:, BASE_TH].sum() / FPS)),
            "fwd_pred": float(P[:, BASE_X].sum() / FPS),
            "fwd_true": float(T[:, BASE_X].sum() / FPS),
            "trot_pred": float(np.degrees(np.abs(P[:, BASE_TH]).sum() / FPS)),
            "trot_true": float(np.degrees(np.abs(T[:, BASE_TH]).sum() / FPS)),
        })
        rows[-1]["rot_err"] = rows[-1]["rot_pred"] - rows[-1]["rot_true"]
        rows[-1]["fwd_err"] = rows[-1]["fwd_pred"] - rows[-1]["fwd_true"]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--coeff", type=float, default=0.01,
                    help="temporal_ensemble_coeff. 'none' 대신 --no-ensemble 을 쓸 것")
    ap.add_argument("--no-ensemble", action="store_true",
                    help="앙상블 없이 체크포인트 기본 설정으로 (기준선)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    coeff = None if args.no_ensemble else args.coeff
    cfg, policy, pre, post = load_with_ensemble(args.checkpoint, args.device, coeff)

    manifest = json.loads(Path(args.manifest).read_text())
    print(f"체크포인트: {args.checkpoint}")
    print(f"chunk={cfg.chunk_size}  n_action_steps={cfg.n_action_steps}  "
          f"ensemble_coeff={cfg.temporal_ensemble_coeff}")

    out = {}
    for entry in manifest:
        try:
            rows = rollout(entry, cfg, policy, pre, post, args.device,
                           args.episodes, args.max_frames)
        except Exception as exc:
            logging.warning(f"{entry['repo_id']}: 건너뜀 ({type(exc).__name__}: {exc})")
            continue
        out[entry["repo_id"]] = rows
        a = np.array([r["arm_mae"] for r in rows])
        re_ = np.array([r["rot_err"] for r in rows])
        fe = np.array([r["fwd_err"] for r in rows])
        rt = np.array([r["rot_true"] for r in rows])
        tp = np.array([r["trot_pred"] for r in rows])
        tt = np.array([r["trot_true"] for r in rows])
        print(f"\n=== {entry['repo_id']} ({len(rows)} 에피소드) ===")
        print(f"  팔 MAE          {a.mean():.4f} ± {a.std():.4f}")
        print(f"  회전 오차        {re_.mean():+.1f}° ± {re_.std():.1f}"
              f"   (절대 {np.abs(re_).mean():.1f}°, 정답 평균 {rt.mean():+.1f}°)")
        if np.abs(rt).mean() > 3:
            print(f"     -> 정답 대비 {np.abs(re_).mean()/np.abs(rt).mean()*100:.0f}% 오차")
        print(f"  전진 오차        절대 {np.abs(fe).mean():.3f}m")
        print(f"  총회전량        예측 {tp.mean():.1f}° / 정답 {tt.mean():.1f}°"
              f"   비율 {tp.mean()/max(tt.mean(),1e-9):.2f}")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"checkpoint": args.checkpoint, "coeff": coeff,
             "chunk_size": cfg.chunk_size, "per_dataset": out}, indent=1, ensure_ascii=False))
        print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
