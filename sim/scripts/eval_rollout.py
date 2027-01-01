#!/usr/bin/env python
"""학습 에피소드를 처음부터 끝까지 재생하며 정책이 같은 궤적을 그리는지 본다.

``eval_offline.py`` 는 한 프레임을 주고 그 자리의 청크만 채점한다. 그걸로는
"매 순간 그럴듯한가" 는 알아도 "에피소드를 끝까지 원하는 대로 가는가" 는 모른다.
이 스크립트는 실기 제어 루프와 같은 순서로 에피소드 전체를 돈다: 기록된 프레임 t 를
정책에 주고, 정책이 낸 청크에서 ``n_action_steps`` 만큼 실행했다 치고, 그만큼 건너뛴
프레임 t+n 을 다시 준다. 정책의 출력이 다음 관측에 영향을 주지 않으므로(기록된 영상을
쓰니까) 진짜 폐루프는 아니지만, **청크 이음매와 실행 주기가 실기와 같아진다.**

베이스는 여기서 특별히 중요하다. 팔은 절대 관절각이라 매 청크가 목표를 다시 찍지만,
베이스는 속도라 ``각도 = 속도 x dt`` 로 적분된다 -- 매 스텝의 작은 오차가 그대로 누적돼
최종 회전량이 어긋난다. 그래서 팔은 스텝별 오차로, 베이스는 **적분된 누적 각도/거리**로
채점한다. 후자가 "덜 갔다 / 과회전했다" 를 직접 재는 숫자다.

``--policy.n_action_steps`` 에 해당하는 실행 길이는 ``--exec`` 로 바꿀 수 있다.
체크포인트의 ``n_action_steps`` 가 기본값이고, chunk 30 과 chunk 10 을 비교할 때처럼
서로 다른 청크 길이를 **같은 실행 주기**로 맞춰 보려면 명시하면 된다.

사용법::

    uv run python scripts/eval_rollout.py \\
        --checkpoint /raid/kiro-ai/outputs/act/task03/checkpoints/last/pretrained_model \\
        --manifest configs/datasets/foundation_task03.json \\
        --episodes 8 --seed 0

    # 베이스 state 를 녹화값 대신 정책 자신의 실행 명령으로 만든다 (실기 조건)
    uv run python scripts/eval_rollout.py --checkpoint ... --manifest configs/datasets/foundation_task03_odom.json \
        --exec 30 --seed 0 --self-base

``--self-base`` 가 필요한 이유: 우리 데이터는 ``action[14:16] == state[14:16]`` 이 100% 라,
녹화된 state 를 그대로 주면 16D 정책은 실연자의 현재 속도를 받아 본다 -- 실기에서는 없는
정보다. 이 옵션은 매니페스트의 ``base_state`` 에 맞춰 베이스 2칸을 **이미 실행한 예측**에서
만든다: ``vel`` 이면 직전에 실행한 속도 명령, ``odom`` 이면 실행한 명령의 누적 적분,
``zero`` 면 0. 영상과 팔 state 는 여전히 녹화본이다.

    # chunk 30 vs chunk 10 을 같은 실행 주기(10)로 비교
    uv run python scripts/eval_rollout.py --checkpoint .../task03/... --exec 10 ...
    uv run python scripts/eval_rollout.py --checkpoint .../task03_chunk10/... --exec 10 ...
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

from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import (  # noqa: E402
    LeRobotDataset,
    LeRobotDatasetMetadata,
)

FPS = 30.0
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
GRIP = [6, 13]
BASE_X, BASE_TH = 14, 15


def _trained_modes(ckpt: str):
    """체크포인트가 학습될 때 쓴 (base_state, base_action) 을 사본 매니페스트에서 읽는다.

    ``train_multi.py`` 가 ``<output_dir>/multi_manifest.json`` 에 남긴다.
    체크포인트 경로는 ``<output_dir>/checkpoints/<step>/pretrained_model`` 이므로 세 단계 위다.
    허브에서 받은 사본은 같은 폴더에 있다 (``tm.trained_action_space`` 와 같은 자리들).
    없으면 ``None`` -- 사본을 남기기 전에 만든 체크포인트다.
    """
    here = Path(ckpt).resolve()
    for folder in (here, *here.parents[:4]):
        f = folder / "multi_manifest.json"
        if f.exists():
            try:
                e = json.loads(f.read_text())
            except (OSError, ValueError):
                return None
            if not e:
                return None
            return e[0].get("base_state", "vel"), e[0].get("base_action", "vel")
    return None


def check_trained_modes(ckpt: str, entry: dict) -> None:
    """채점 항목의 베이스 표현이 학습 때와 다르면 멈춘다. ``eval_rollout_ens.py`` 도 이 함수를 쓴다.

    사본 매니페스트가 없으면(구 체크포인트) 대조할 수 없으니 그렇다고 알리고 넘어간다.
    """
    trained = _trained_modes(ckpt)
    if trained is None:
        logging.warning(f"{entry['repo_id']}: 학습 매니페스트 사본(multi_manifest.json)을 못 읽어 "
                        f"베이스 표현이 학습 때와 같은지 확인하지 못했다")
        return
    tb, ta = trained
    eb, ea = entry.get("base_state", "vel"), entry.get("base_action", "vel")
    if (tb, ta) != (eb, ea):
        raise SystemExit(
            f"{entry['repo_id']}: 체크포인트는 base_state={tb!r} base_action={ta!r} 로 학습됐는데 "
            f"채점 매니페스트는 base_state={eb!r} base_action={ea!r} 이다. "
            f"표현이 다르면 조용히 틀린 수치가 나온다 (docs §50).")


def check_manifest(manifest: list[dict], path: str) -> None:
    """채점할 항목이 없거나 같은 데이터셋이 두 번 있으면 시작하기 전에 멈춘다.

    결과를 ``repo_id`` 로 담으므로 두 번째 항목이 첫 번째 결과를 덮는다. 에피소드 구간만 나눠
    같은 데이터셋을 두 번 적은 학습 매니페스트(``all11_tr_hot_tph*.json``)가 실제로 있다.
    """
    if not manifest:
        raise SystemExit(f"{path}: 채점할 데이터셋이 없다 (매니페스트가 비었다)")
    repos = [e["repo_id"] for e in manifest]
    dup = sorted({r for r in repos if repos.count(r) > 1})
    if dup:
        raise SystemExit(f"{path}: 같은 데이터셋이 두 번 있다 {dup} -- 앞 결과가 뒤 결과에 덮인다. "
                         f"항목을 하나로 합치거나 매니페스트를 나눠라")


def set_aside(path: str | None) -> None:
    """같은 이름의 지난 결과를 ``<이름>.prev`` 로 비켜 둔다. 이번 채점이 중간에 멈춰도 옛 값이 새 결과로 읽히지 않게."""
    if path and Path(path).exists():
        Path(path).replace(path + ".prev")
        logging.info(f"지난 결과를 {path}.prev 로 옮겼다")


def result_path(path: str, failed: dict[str, str]) -> Path:
    """일부가 실패했으면 ``<이름>.partial.json`` 에 쓴다.

    결과를 읽는 쪽(``eval_pool``·``judge_all11``·``judge_mae``)은 첫 데이터셋만 보거나 파일이 있는지만 봐서,
    제 이름으로 남기면 온전한 결과로 읽힌다.
    """
    return Path(path).with_suffix(".partial.json") if failed else Path(path)


def stop_if_empty(results: dict, failed: dict[str, str]) -> None:
    """채점된 데이터셋이 하나도 없으면 결과 파일을 쓰지 않고 종료 코드 1 로 끝낸다.

    빈 파일을 남기면 ``eval_pool.py`` 가 「이미 있는 결과」로 보고 다시 돌리지 않는다.
    """
    if not results:
        why = " · ".join(f"{r}: {m}" for r, m in failed.items())
        raise SystemExit(f"채점된 데이터셋이 하나도 없다 ({len(failed)}개 모두 실패) -- 결과 파일을 쓰지 않았다. {why}")


def stop_if_partial(results: dict, failed: dict[str, str]) -> None:
    """일부만 실패했으면 성공분을 저장한 **뒤에** 종료 코드 1 로 알린다."""
    if failed:
        why = " · ".join(f"{r}: {m}" for r, m in failed.items())
        raise SystemExit(f"{len(results) + len(failed)}개 중 {len(failed)}개 데이터셋을 채점하지 못했다 "
                         f"(나머지는 .partial.json 에 저장했다). {why}")


def _undiff_base(chunk, start, fps):
    """누적 위치로 학습한 정책의 출력을 속도로 되돌린다 (H10, train_multi.apply_base_action 의 역).

    학습 목표가 ``target[k] = odom[t+k] + vel[k]/fps`` 였으므로
    ``vel[k] = (target[k] - target[k-1]) * fps``, ``target[-1]`` 은 시작 오도메트리다.
    되돌린 뒤로는 기존 지표(속도 적분)가 그대로 성립한다.
    """
    out = chunk.copy()
    b = chunk[:, BASE_X:BASE_TH + 1]
    prev = np.concatenate([np.asarray(start, dtype=b.dtype)[None, :], b[:-1]])
    out[:, BASE_X:BASE_TH + 1] = (b - prev) * fps
    return out


def _tail_hold(P, T, fps, rot_thr=0.02, lin_thr=0.01):
    """정답 베이스가 멈춘 뒤 꼬리 구간의 누적 이동 (예측·정답). 꼬리가 없으면 0. (2호기 T6)

    단계 전환을 시간으로 넘기면 정책은 자기 동작을 끝낸 뒤 **제자리를 버텨야** 한다.

    **절대누적과 순누적을 둘 다 낸다 (1호기 §63).** ``tail_rot_pred`` 는 절댓값 합이라
    「제자리 떨림」과 「한 방향 표류」를 구분하지 못한다. 실측으로 이 둘이 실제로 갈렸다 --
    H10(action odom)은 절대 2.22° 인데 순 -0.19°, 부호 반전율 45% 로 **순수 진동**이었다.
    실기에서 떨림은 시끄럽지만 제자리이고, 표류는 다음 단계의 시작 자세를 망친다.
    ``tail_rot_net`` 이 작고 ``tail_rot_pred`` 가 크면 떨림, 둘 다 크면 표류다.
    """
    active = (np.abs(T[:, BASE_TH]) > rot_thr) | (np.abs(T[:, BASE_X]) > lin_thr)
    last = int(np.nonzero(active)[0].max()) + 1 if active.any() else 0
    tail_p, tail_t = P[last:], T[last:]
    th, x = tail_p[:, BASE_TH], tail_p[:, BASE_X]
    return {
        "tail_s": float(len(tail_p) / fps),
        "tail_rot_pred": float(np.degrees(np.abs(th).sum() / fps)),
        "tail_rot_true": float(np.degrees(np.abs(tail_t[:, BASE_TH]).sum() / fps)),
        "tail_fwd_pred": float(np.abs(x).sum() / fps),
        # 순누적(부호 유지) -- 표류 여부
        "tail_rot_net": float(np.degrees(th.sum() / fps)),
        "tail_fwd_net": float(x.sum() / fps),
        # 부호 반전율 -- 1 에 가까우면 떨림, 0 에 가까우면 한 방향
        "tail_flip": (float(np.mean(np.diff(np.sign(th)) != 0)) if len(th) > 1 else 0.0),
    }


# 점검용 교란 (2호기 T5, docs S2-13). 기본값은 전부 「끔」이라 평소 채점에는 영향이 없다.
#   image_mode  normal | freeze(에피소드 첫 프레임 영상 고정) | swap(다른 에피소드의 같은 시점 영상)
#   odom_*      --self-base 의 odom state 에만 적용: 헤딩 오프셋(도) · 누적 배율 · 실행 지연(프레임)
PROBE = {"image_mode": "normal", "odom_offset_deg": 0.0, "odom_scale": 1.0, "odom_delay": 0}
PROBE_OFF = dict(PROBE)


def score_pair(P, T, ep, fps):
    """예측 궤적 P 와 정답 T 한 쌍을 지표 한 줄로 만든다.

    ``eval_baseline.py`` 가 **같은 함수**를 부른다. 기준선을 따로 계산하면 정책 수치와
    미묘하게 다른 경로가 생기고, 그 어긋남이 정확히 §37 과 §50 에서 두 번 난 사고다.
    """
    # 베이스는 적분해서 "총 얼마나 돌았나 / 갔나" 로 본다.
    rot_p = float(np.degrees(P[:, BASE_TH].sum() / fps))
    rot_t = float(np.degrees(T[:, BASE_TH].sum() / fps))
    fwd_p = float(P[:, BASE_X].sum() / fps)
    fwd_t = float(T[:, BASE_X].sum() / fps)
    # 총 이동량도 같이 본다 -- 왕복 궤적은 순 변위가 0 이라 순 변위만 보면 못 잡는다.
    trot_p = float(np.degrees(np.abs(P[:, BASE_TH]).sum() / fps))
    trot_t = float(np.degrees(np.abs(T[:, BASE_TH]).sum() / fps))
    return {
        "episode": int(ep), "frames": int(len(P)),
        "arm_mae": float(np.abs(P[:, ARM] - T[:, ARM]).mean()),
        "grip_mae": float(np.abs(P[:, GRIP] - T[:, GRIP]).mean()),
        "rot_pred": rot_p, "rot_true": rot_t, "rot_err": rot_p - rot_t,
        "fwd_pred": fwd_p, "fwd_true": fwd_t, "fwd_err": fwd_p - fwd_t,
        "trot_pred": trot_p, "trot_true": trot_t,
        "base_step_mae": float(np.abs(P[:, [BASE_X, BASE_TH]] - T[:, [BASE_X, BASE_TH]]).mean()),
        # 끝난 뒤 유지 (2호기 T6, docs S2-14)
        **_tail_hold(P, T, fps),
    }


def choose_episodes(spans, n_episodes):
    """에피소드를 전 구간에 균등 분포시켜 고른다 -- 정책 채점과 기준선이 같은 집합을 봐야 한다."""
    keys = sorted(spans)
    idx = np.unique(np.linspace(0, len(keys) - 1, min(n_episodes, len(keys))).astype(int))
    return [keys[i] for i in idx]


@torch.no_grad()
def rollout(entry, cfg, policy, pre, post, device, n_episodes, exec_steps, seed, max_frames,
            skip_head=0, self_base=False, base_action="vel", cfg_dir=None, dump=None, action_space="joint"):
    kwargs = {}
    if entry.get("tolerance_s") is not None:
        kwargs["tolerance_s"] = float(entry["tolerance_s"])
    meta = LeRobotDatasetMetadata(entry["repo_id"], entry.get("root"))
    # 2라운드 ENV 단계 토큰 (§94.7) -- **정책 설정**으로 판정한다. 채점 매니페스트는
    # 학습 플래그를 안 들고 있으므로 매니페스트로 판정하면 키가 빠져 모델이 KeyError 로 죽는다.
    env_k = tm.policy_has_env_token(cfg)
    if env_k and not entry.get("task_onehot"):
        raise SystemExit(f"{entry['repo_id']}: 체크포인트가 ENV 단계 토큰({env_k}D)으로 학습됐는데 "
                         f"매니페스트 항목에 task_onehot 이 없다 -- 단계 번호를 알 수 없다")
    if env_k and int(entry["task_onehot"][1]) != env_k:
        raise SystemExit(f"{entry['repo_id']}: ENV 토큰 {env_k}D ≠ task_onehot K={entry['task_onehot'][1]}")
    fps = float(getattr(meta, "fps", FPS) or FPS)   # 하드코딩 30 대신 실제 fps
    ds = LeRobotDataset(entry["repo_id"], root=entry.get("root"),
                        delta_timestamps=resolve_delta_timestamps(cfg, meta), **kwargs)

    index_map = tm._index_map(entry)
    scale = tm._scale_map(entry)
    spans = _eo.episode_spans(ds, entry.get("episodes"))
    # linspace 로 전 구간에 균등 분포시킨다. 기존의 `[::len//k]` 는 몫이 내림이라
    # 뒤쪽 에피소드를 버렸다 -- 117개에서 8개를 뽑으면 14칸씩 뛰어 앞 112개만 쓰고,
    # 그 구간이 체계적으로 쉬웠다 (docs §35: 8ep 26.5% vs 나머지 34.0%).
    chosen = choose_episodes(spans, n_episodes)
    # 체크포인트가 **어떤 표현으로 학습됐는지**를 사본 매니페스트에서 읽어 대조한다.
    if cfg_dir:
        check_trained_modes(cfg_dir, entry)

    want = entry.get("base_action", "vel")
    if want != base_action:
        raise SystemExit(
            f"{entry['repo_id']}: 매니페스트 base_action={want!r} 인데 --base-action={base_action!r} 이다. "
            f"누적 목표를 속도로 채점하면 조용히 틀린다 -- --base-action {want} 를 주거나 매니페스트를 고쳐라.")
    if base_action == "odom" and not self_base:
        raise SystemExit(
            "--base-action odom 은 --self-base 와 함께만 쓴다. 녹화 state 경로는 정책이 보는 "
            "기준계(참 odom)와 역차분 시작점(예측 누적)이 달라 teacher forcing 이 된다 (docs §50).")
    mode = entry.get("base_state", "vel")
    # odometry_table 은 (누적, 에피소드 끝 index) 를 돌려준다 -- 여기서는 누적만 쓴다
    odom_table = tm.odometry_table(ds)[0] if (mode == "odom" and not self_base) else None

    rows = []
    ik_err = [0.0, 0.0]                 # rel_eef → 관절 IK 잔차 최대 (위치 m, 회전 rad)
    for ei, ep in enumerate(chosen):
        lo, hi = spans[ep]
        if max_frames:
            hi = min(hi, lo + max_frames)
        cam_keys, first_imgs = None, None
        if PROBE["image_mode"] == "freeze":
            first = ds[lo]
            cam_keys = [k for k in first if k.startswith("observation.images")]
            first_imgs = {k: first[k] for k in cam_keys}
        other_lo, other_hi = spans[chosen[(ei + 1) % len(chosen)]]

        pred_seq, true_seq = [], []
        t = lo
        while t < hi:
            item = ds[t]
            if PROBE["image_mode"] == "freeze":
                for k in cam_keys:
                    item[k] = first_imgs[k]
            elif PROBE["image_mode"] == "swap":
                other = ds[min(other_lo + (t - lo), other_hi - 1)]
                for k in [k for k in item if k.startswith("observation.images")]:
                    item[k] = other[k]
            if index_map:
                for key, order in index_map.items():
                    if key in item:
                        item[key] = item[key].index_select(-1, torch.as_tensor(order))
            if scale:
                for key, vec in scale.items():
                    if key in item:
                        item[key] = item[key] * torch.as_tensor(vec, dtype=item[key].dtype)

            # 상대 EEF 청크를 관절로 되돌릴 참조 = 질의 순간의 **녹화 관절** (원핫·베이스 처리 전, 학습의 q0 와 같은 자리)
            q_obs = item[tm.STATE_KEY].numpy().copy() if action_space == "rel_eef" else None
            state = item.get(tm.STATE_KEY)
            if state is not None and self_base:
                done = np.concatenate(pred_seq) if pred_seq else np.zeros((0, 16))
                if mode == "zero" or not len(done):
                    base = np.zeros(2)
                elif mode == "vel":
                    base = done[-1, [BASE_X, BASE_TH]]
                else:
                    # 하드코딩 FPS 가 아니라 데이터셋 fps 를 쓴다 (docs §53.9)
                    d = PROBE["odom_delay"]
                    seen = done[:len(done) - d] if d > 0 else done
                    base = seen[:, [BASE_X, BASE_TH]].sum(0) / fps * PROBE["odom_scale"]
                    base[1] += np.radians(PROBE["odom_offset_deg"])
                # 14D state(베이스 칸 없는 데이터셋, 새 task06)는 먼저 16D 로 0 패딩 -- 아래 대입이 빈 슬라이스에 쓰지 않게
                state = tm.apply_base_state(state, "zero") if state.shape[-1] < 16 else state.clone()
                # **마지막 축**에 써야 한다. ACT 는 state 가 (16,) 1차원이라 state[BASE] 가
                # 우연히 맞았지만, SmolVLA 는 observation_delta_indices=[0] 이라 (1,16) 2차원이고
                # state[14:16] 이 **첫 축**을 잘라 빈 텐서가 된다 (RuntimeError, docs §68).
                # train_multi.apply_base_state 는 처음부터 [..., BASE] 를 쓴다 -- 여기만 빠져 있었다.
                state[..., tm.BASE] = torch.as_tensor(base, dtype=state.dtype)
                item[tm.STATE_KEY] = state
            elif state is not None:
                odom = odom_table[int(item["index"])] if odom_table is not None else None
                item[tm.STATE_KEY] = tm.apply_base_state(state, mode, odom)
            if entry.get("task_onehot") and tm.STATE_KEY in item:
                # 단일 모델의 태스크 원-핫 (2호기 T7) -- 학습과 같은 함수로 붙인다
                item[tm.STATE_KEY] = tm.apply_task_onehot(item[tm.STATE_KEY], entry["task_onehot"])

            batch = {}
            for k, v in item.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.unsqueeze(0).to(device)
                elif isinstance(v, str):
                    batch[k] = [v]
            batch.pop("action", None)
            # 단계 원핫을 ENV 토큰으로 한 번 더 (§94.7). env_k 가 None 이면 아무것도 안 한다.
            if env_k and tm.STATE_KEY in batch:
                tm.apply_env_stage_token(batch, int(entry["task_onehot"][0]), env_k)

            noise = None
            if seed is not None:
                g = torch.Generator().manual_seed(seed + ep * 100003 + t)
                noise = torch.normal(
                    0.0, 1.0,
                    size=(1, cfg.chunk_size, getattr(cfg, "max_action_dim", 32)),
                    generator=g, dtype=torch.float32,
                ).to(device)
            # pre() 를 반드시 통과시켜야 한다. predict_action_chunk 는 정규화를
            # 하지 않으므로(modeling_act.py:124) 이걸 빼면 원단위 관측이 그대로
            # 모델에 들어간다 -- 팔 관절각은 rad, 영상은 0~1 이라 학습 분포와 어긋난다.
            processed = pre(batch)
            try:
                chunk = policy.predict_action_chunk(processed, noise=noise)
            except TypeError:                 # ACT 는 noise 인자를 받지 않는다
                chunk = policy.predict_action_chunk(processed)
            chunk = post(chunk)[0].float().cpu().numpy()
            # 위생: progress 학습 모델은 17D 를 낸다. 정답(item["action"]) 폭으로 자른다.
            chunk = chunk[:, :item["action"].shape[-1]]
            if action_space == "rel_eef":
                # 팔 12칸은 청크 시작 EEF 기준 [dp, rotvec] 이다 -- 관절로 되돌려야 아래 지표(관절 MAE)가 뜻을 갖는다
                chunk, e_p, e_r = tm.rel_chunk_to_joint(chunk, q_obs, return_err=True)
                ik_err[0], ik_err[1] = max(ik_err[0], e_p), max(ik_err[1], e_r)

            if base_action == "odom":
                # 정책이 낸 것은 누적 목표다. 직전까지 실행한 속도의 적분을 시작점으로 줘야
                # 청크 이음매에서 누적이 이어진다.
                done = np.concatenate(pred_seq) if pred_seq else None
                start = (done[:, BASE_X:BASE_TH + 1].sum(0) / fps
                         if done is not None and len(done) else np.zeros(2))
                chunk = _undiff_base(chunk, start, fps)

            take = min(exec_steps, chunk.shape[0], hi - t)
            pred_seq.append(chunk[:take])
            # 정답은 그 구간의 실제 action. delta_timestamps 때문에 item["action"] 은
            # 청크 모양이라, 프레임을 하나씩 읽는 대신 앞부분을 그대로 쓴다.
            true_seq.append(item["action"][:take].numpy())
            t += take

        P = np.concatenate(pred_seq)[: hi - lo]
        T = np.concatenate(true_seq)[: len(P)]

        # ⚠️ skip_head 는 회전 지표의 퇴화해를 **막지 못한다** (실측, docs §21).
        # 회전은 적분값이라 구간을 빼면 예측과 정답에서 똑같이 빠져 상쇄된다.
        # 퇴화해를 실제로 가르는 것은 exec 값이다 -- 에코 정책의 회전 오차가
        # exec=1 에서 0.00°, exec=10 에서 0.49°, exec=30 에서 4.31°(정답의 7.6%) 다.
        # 이 옵션은 팔/스텝별 지표를 볼 때만 의미가 있다.
        if skip_head and exec_steps > skip_head:
            keep = np.ones(len(P), dtype=bool)
            for st in range(0, len(P), exec_steps):
                keep[st : st + skip_head] = False
            if keep.sum() >= 10:
                P, T = P[keep], T[keep]

        row = score_pair(P, T, ep, fps)
        if dump is not None:
            # 베이스 두 칸만 남긴다. 평활·스트라이드 미분 같은 후처리를 GPU 없이
            # 오프라인으로 쓸어보려면 원본 명령열이 있어야 한다 (docs §55).
            dump.append({"episode": int(ep), "fps": fps,
                         "pred": P[:, [BASE_X, BASE_TH]].tolist(),
                         "true": T[:, [BASE_X, BASE_TH]].tolist()})
        rows.append(row)
    if action_space == "rel_eef":
        print(f"  {entry['repo_id']}: rel_eef → 관절 IK 잔차 최대 위치 {ik_err[0] * 1000:.2f} mm · 회전 "
              f"{np.degrees(ik_err[1]):.3f}°", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--exec", type=int, default=None, dest="exec_steps",
                    help="청크에서 실행할 스텝 수 (기본: 체크포인트의 n_action_steps)")
    ap.add_argument("--max-frames", type=int, default=None, help="에피소드당 상한")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--base-action", choices=("vel", "odom"), default="vel",
                    help="정책의 베이스 출력이 누적 위치(odom)면 차분해 속도로 되돌린다 (H10)")
    ap.add_argument("--skip-head", type=int, default=0,
                    help="각 청크의 앞 N 스텝을 채점에서 뺀다. ⚠️ 회전(적분) 지표의 퇴화해는 "
                         "이것으로 막히지 않는다 -- exec 를 키워야 한다 (docs §21)")
    ap.add_argument("--self-base", action="store_true",
                    help="베이스 state 를 녹화값이 아니라 정책이 실행한 명령에서 만든다 (실기 조건)")
    ap.add_argument("--image-mode", choices=("normal", "freeze", "swap"), default="normal",
                    help="점검용: 카메라 영상을 첫 프레임으로 고정하거나 다른 에피소드 영상으로 바꾼다")
    ap.add_argument("--odom-offset", type=float, default=0.0,
                    help="점검용: --self-base odom state 의 헤딩에 더할 오프셋(도)")
    ap.add_argument("--odom-scale", type=float, default=1.0,
                    help="점검용: --self-base odom state 의 누적값 배율 (오도메트리 오차 흉내)")
    ap.add_argument("--odom-delay", type=int, default=0,
                    help="점검용: --self-base odom state 가 최근 N 프레임의 실행을 모르게 한다 (지연 흉내)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dump-pred", default=None,
                    help="베이스 명령열(예측/정답)을 이 경로에 남긴다 -- 후처리를 GPU 없이 쓸어보려고")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    set_aside(args.out)
    set_aside(args.dump_pred)
    manifest = json.loads(Path(args.manifest).read_text())
    if args.datasets:
        missing = sorted(set(args.datasets) - {e["repo_id"] for e in manifest})
        if missing:
            raise SystemExit(f"{args.manifest}: --datasets 에 적은 {missing} 이 매니페스트에 없다")
        manifest = [e for e in manifest if e["repo_id"] in set(args.datasets)]
    check_manifest(manifest, args.manifest)
    # rel_eef·state_free 체크포인트를 받는다 -- 청크를 rel_chunk_to_joint 로 관절로 되돌려 채점한다.
    # state_free 도 배치에 state 를 그대로 넣는다: 정책 features 에 없어 normalizer 가 건너뛰고 모델은 값을 안 읽는다.
    cfg, policy, pre, post = _eo.load_policy(args.checkpoint, args.device, allow_rel_eef=True)
    action_space, state_free = tm.checkpoint_action_space(args.checkpoint, cfg, allow_rel_eef=True)
    exec_steps = args.exec_steps or getattr(cfg, "n_action_steps", None) or cfg.chunk_size

    print(f"체크포인트: {args.checkpoint}")
    print(f"chunk_size={cfg.chunk_size}  실행 {exec_steps} 스텝마다 재질의  seed={args.seed}"
          + (f"  청크 앞 {args.skip_head} 스텝 제외" if args.skip_head else "")
          + ("  베이스 state=자기 명령" if args.self_base else "  베이스 state=녹화값")
          + (f"  action_space={action_space} (관절로 되돌려 채점)" if action_space != "joint" else "")
          + ("  state_free" if state_free else ""))

    PROBE.update(image_mode=args.image_mode, odom_offset_deg=args.odom_offset,
                 odom_scale=args.odom_scale, odom_delay=args.odom_delay)
    if any(PROBE[k] != v for k, v in PROBE_OFF.items()):
        print(f"⚠️ 점검용 교란 켜짐: {PROBE}")

    allrows = {}
    dumps = {}
    failed = {}
    for entry in manifest:
        dump = [] if args.dump_pred else None
        try:
            rows = rollout(entry, cfg, policy, pre, post, args.device,
                           args.episodes, exec_steps, args.seed, args.max_frames,
                           args.skip_head, args.self_base, args.base_action,
                           args.checkpoint, dump, action_space)
            if not rows:
                raise ValueError("채점된 에피소드가 없다")
        except Exception as exc:
            logging.warning(f"{entry['repo_id']}: 건너뜀 ({type(exc).__name__}: {exc})")
            failed[entry["repo_id"]] = f"{type(exc).__name__}: {exc}"
            continue
        allrows[entry["repo_id"]] = rows
        if dump is not None:
            dumps[entry["repo_id"]] = dump

        print(f"\n=== {entry['repo_id']} ({len(rows)} 에피소드) ===")
        print(f"{'ep':>5}{'프레임':>7}{'팔MAE':>9}{'그리퍼':>9}"
              f"{'회전(예측/정답)':>20}{'오차':>8}{'전진(예측/정답)':>20}{'오차':>8}")
        for r in rows:
            print(f"{r['episode']:>5}{r['frames']:>7}{r['arm_mae']:>9.4f}{r['grip_mae']:>9.5f}"
                  f"{r['rot_pred']:>10.1f}/{r['rot_true']:>7.1f}°{r['rot_err']:>+8.1f}"
                  f"{r['fwd_pred']:>10.3f}/{r['fwd_true']:>7.3f}m{r['fwd_err']:>+8.3f}")

        a = np.array([r["arm_mae"] for r in rows])
        re_ = np.array([r["rot_err"] for r in rows])
        fe = np.array([r["fwd_err"] for r in rows])
        rt = np.array([r["rot_true"] for r in rows])
        ft = np.array([r["fwd_true"] for r in rows])
        tp = np.array([r["trot_pred"] for r in rows])
        tt = np.array([r["trot_true"] for r in rows])
        print(f"\n  팔 MAE          {a.mean():.4f} ± {a.std():.4f}")
        print(f"  회전 오차        {re_.mean():+.1f}° ± {re_.std():.1f}"
              f"   (절대 {np.abs(re_).mean():.1f}°, 정답 평균 {rt.mean():+.1f}°)")
        if np.abs(rt).mean() > 3:
            print(f"     -> 정답 대비 {np.abs(re_).mean()/np.abs(rt).mean()*100:.0f}% 오차")
        print(f"  전진 오차        {fe.mean():+.3f}m ± {fe.std():.3f}"
              f"   (절대 {np.abs(fe).mean():.3f}m, 정답 평균 {ft.mean():+.3f}m)")
        print(f"  총회전량        예측 {tp.mean():.1f}° / 정답 {tt.mean():.1f}°"
              f"   비율 {tp.mean()/max(tt.mean(),1e-9):.2f}")
        print("     (왕복 궤적은 순 회전이 0 이라 총회전량으로 봐야 한다)")

    stop_if_empty(allrows, failed)
    if args.out:
        result_path(args.out, failed).write_text(json.dumps(
            {"checkpoint": args.checkpoint, "chunk_size": cfg.chunk_size,
             "exec_steps": exec_steps, "self_base": args.self_base, "probe": dict(PROBE),
             "base_state": {e["repo_id"]: e.get("base_state", "vel") for e in manifest},
             **({"failed": failed} if failed else {}),
             "per_dataset": allrows}, indent=1, ensure_ascii=False))
    if args.dump_pred:
        result_path(args.dump_pred, failed).write_text(json.dumps(
            {"checkpoint": args.checkpoint, "self_base": args.self_base,
             "base_action": args.base_action, "per_dataset": dumps}))
        print(f"명령열 덤프 -> {result_path(args.dump_pred, failed)}")
    if args.out:
        print(f"\n-> {result_path(args.out, failed)}")
    stop_if_partial(allrows, failed)


if __name__ == "__main__":
    main()
