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
_spec_er = importlib.util.spec_from_file_location(
    "eval_rollout", Path(__file__).with_name("eval_rollout.py"))
_er = importlib.util.module_from_spec(_spec_er)
_spec_er.loader.exec_module(_er)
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
    aq = _eo._install_action_query_hook()  # SmolVLA ActionQuery 체크포인트가 들어오면 쿼리를 싣고 확인한다 (§94.50)
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    tm.checkpoint_action_space(checkpoint, cfg)  # rel_eef·state_free 체크포인트는 여기서 멈춘다 (관절로 채점하면 조용히 틀린다)
    cfg.device = device
    if coeff is not None:
        cfg.n_action_steps = 1
        cfg.temporal_ensemble_coeff = coeff
    policy = get_policy_class(cfg.type).from_pretrained(checkpoint, config=cfg)
    aq.verify(policy, checkpoint)
    policy.to(device).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=checkpoint)
    return cfg, policy, pre, post


def check_entries(checkpoint: str, manifest: list[dict]) -> None:
    """이 스크립트가 바르게 채점할 수 없는 항목이면 모델을 올리기 전에 멈춘다."""
    for entry in manifest:
        # 여기서는 누적 위치(odom)를 만들지도, 누적 목표를 속도로 되돌리지도 않는다.
        if entry.get("base_state", "vel") == "odom" or entry.get("base_action", "vel") != "vel":
            raise SystemExit(f"{entry['repo_id']}: base_state=odom · base_action=odom 은 이 스크립트가 다루지 않는다 "
                             f"-- eval_rollout.py 로 채점하라")
        _er.check_trained_modes(checkpoint, entry)


@torch.no_grad()
def rollout(entry, cfg, policy, pre, post, device, n_episodes, max_frames, manifest):
    kwargs = {}
    if entry.get("tolerance_s") is not None:
        kwargs["tolerance_s"] = float(entry["tolerance_s"])
    meta = LeRobotDatasetMetadata(entry["repo_id"], entry.get("root"))
    ds = LeRobotDataset(entry["repo_id"], root=entry.get("root"),
                        delta_timestamps=resolve_delta_timestamps(cfg, meta), **kwargs)

    fps = float(getattr(meta, "fps", 30.0) or 30.0)
    # 2라운드 ENV 단계 토큰 (§94.7) -- 정책 설정으로 판정 (eval_rollout.py 와 같다).
    env_k = tm.policy_has_env_token(cfg)
    if env_k is not None:
        for _e in manifest:
            if _e.get('task_onehot') and int(_e['task_onehot'][1]) != env_k:
                raise SystemExit(f"{_e['repo_id']}: task_onehot K={_e['task_onehot'][1]} ≠ 체크포인트 ENV 토큰 폭 {env_k}")
    if env_k and not entry.get("task_onehot"):
        raise SystemExit(f"{entry['repo_id']}: 체크포인트가 ENV 단계 토큰({env_k}D)으로 학습됐는데 "
                         f"매니페스트 항목에 task_onehot 이 없다")
    index_map = tm._index_map(entry)
    scale = tm._scale_map(entry)
    spans = _eo.episode_spans(ds, entry.get("episodes"))
    # eval_rollout 과 **같은** 선택 함수를 쓴다. 이 파일에는 §35 에서 고친 옛 방식
    # (`[::len//k]`, 몫이 내림이라 뒤쪽 에피소드를 통째로 버린다)이 남아 있었다 -- task06
    # 홀드아웃 40개에서 앞 24개만 쓰게 돼 다른 채점과 표본이 어긋난다 (docs §77).
    chosen = _er.choose_episodes(spans, n_episodes)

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

            # eval_rollout.py 와 같은 state 가공을 거쳐야 한다 -- 이 스크립트는 2호기의
            # task_onehot 추가(016c50b) 이전 판이라 그 단계가 빠져 있었다 (docs §77).
            st = item.get(tm.STATE_KEY)
            if st is not None:
                st = tm.apply_base_state(st, entry.get("base_state", "vel"))
                if entry.get("task_onehot"):
                    st = tm.apply_task_onehot(st, entry["task_onehot"])
                item[tm.STATE_KEY] = st

            truth = item["action"][0].numpy()          # 이 프레임의 정답 한 스텝
            batch = {}
            for k, v in item.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.unsqueeze(0).to(device)
                elif isinstance(v, str):
                    batch[k] = [v]
            batch.pop("action", None)
            # 단계 원핫을 ENV 토큰으로 한 번 더 (§94.7) -- eval_rollout.py 와 같은 가공.
            if env_k and tm.STATE_KEY in batch:
                tm.apply_env_stage_token(batch, int(entry["task_onehot"][0]), env_k)

            act = policy.select_action(pre(batch))
            P.append(post(act)[0].float().cpu().numpy())
            T.append(truth)

        P = np.stack(P); T = np.stack(T)
        # **정책 채점과 같은 함수를 쓴다.** 이 파일은 자체 지표 계산을 들고 있어
        # 주 지표 base_step_mae 와 꼬리 필드가 빠져 있었다 -- §53.9 에서 세운
        # 「기준선도 정책과 같은 score_pair() 를 통과시킨다」 규칙에서 이 파일만
        # 빠져 있었던 것이다 (docs §77).
        rows.append(_er.score_pair(P, T, ep, fps))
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
    _er.set_aside(args.out)
    manifest = json.loads(Path(args.manifest).read_text())
    _er.check_manifest(manifest, args.manifest)
    check_entries(args.checkpoint, manifest)
    cfg, policy, pre, post = load_with_ensemble(args.checkpoint, args.device, coeff)

    print(f"체크포인트: {args.checkpoint}")
    print(f"chunk={cfg.chunk_size}  n_action_steps={cfg.n_action_steps}  "
          f"ensemble_coeff={cfg.temporal_ensemble_coeff}")

    out = {}
    failed = {}
    for entry in manifest:
        try:
            rows = rollout(entry, cfg, policy, pre, post, args.device,
                           args.episodes, args.max_frames, manifest)
            if not rows:
                raise ValueError("채점된 에피소드가 없다")
        except Exception as exc:
            logging.warning(f"{entry['repo_id']}: 건너뜀 ({type(exc).__name__}: {exc})")
            failed[entry["repo_id"]] = f"{type(exc).__name__}: {exc}"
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

    _er.stop_if_empty(out, failed)
    if args.out:
        _er.result_path(args.out, failed).write_text(json.dumps(
            {"checkpoint": args.checkpoint, "coeff": coeff,
             "chunk_size": cfg.chunk_size,
             "base_state": {e["repo_id"]: e.get("base_state", "vel") for e in manifest},
             **({"failed": failed} if failed else {}), "per_dataset": out}, indent=1, ensure_ascii=False))
        print(f"\n-> {_er.result_path(args.out, failed)}")
    _er.stop_if_partial(out, failed)


if __name__ == "__main__":
    main()
