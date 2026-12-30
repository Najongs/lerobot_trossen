#!/usr/bin/env python
"""ACT 재질의 주기(exec)를 「재생 폐루프」 근사로 비교한다.

왜 필요한가 -- ``eval_rollout.py`` 는 팔 state 와 영상을 녹화에서 가져온다(teacher-forced).
그러면 정책이 느리거나 멈춰도 로봇은 시연대로 나아간 것으로 친다. 다른 프로젝트에서
이 방식이 **짧은 재질의 주기를 과대평가**하는 것이 관측됐다 -- SmolVLA 에서 teacher-forced
로는 commit 5 가 이겼지만 폐루프 근사에서는 완주가 16/36(commit 50) → 13/36(commit 5) 으로
뒤집혔다 (볼트 CLM-20260921-teacher-forced-favors-short-commit-uloa). 우리 exec=5 결론
(§75~78, S2-25) 도 teacher-forced 수치라 같은 검사를 거쳐야 한다.

모형 (lerobot_trossen/scripts/offline_eval/closedloop_eval.py 와 같은 규칙):
- 팔·그리퍼 state(0..13) = 직전에 실행한 액션. ``--clamp`` 로 관절별 한 스텝 이동을 제한한다.
- 베이스 state(14,15) = 0 (14D 학습 모델). 원-핫은 학습과 같은 함수로 붙인다.
- 영상 = 시연 에피소드에서 **현재 팔 state 와 가장 가까운 프레임**의 카메라 3장.
  창 [k-3, k+15] 안에서 정규화 거리 최소, ``--match-eps`` 안의 후보 중 가장 뒤 프레임.
  매칭 프레임 번호 k 가 곧 진행도다.
- 베이스 위치는 영상에 반영할 수 없다 → **베이스가 주로 움직이는 이동 단계(task01·03·06·10)
  에는 이 근사가 맞지 않는다.** 조작 단계(task02·04·05·07·08·09·11)용이다.

지표 (에피소드 평균):
- progress: 시간 예산(시연 길이 × ``--budget``) 끝의 k/(길이-1) · done: k 가 95% 에 닿은 비율
- t_done: 닿은 스텝/시연 길이 · stall: 30스텝 창에서 k 가 2 미만 전진한 비율
- off: 로봇 팔 state 와 매칭 프레임 팔 state 의 평균 거리(rad) -- 클수록 시연 경로 이탈
- seam: 청크 교체 직후 스텝의 팔 최대 이동(rad) · jerk · step_max

    uv run python scripts/closedloop_act.py \\
        --checkpoint /raid/kiro-ai/outputs/act/exp_all11_hot_s1000/checkpoints/120000/pretrained_model \\
        --manifest configs/datasets/all11_task02_ho_hot.json --exec 30 10 5 1 --out /raid/kiro-ai/eval/CL_task02.json
"""
import argparse
import importlib.util
import json
import logging
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("eval_offline", Path(__file__).with_name("eval_offline.py"))
_eo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eo)
tm = _eo.tm
_spec2 = importlib.util.spec_from_file_location("eval_rollout", Path(__file__).with_name("eval_rollout.py"))
_er = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(_er)

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
MATCH = ARM + [6, 13]


def _trained_progress(ckpt: Path) -> bool:
    """체크포인트 옆 ``multi_manifest.json`` 이 ``progress`` 로 학습됐다고 하는가.

    ``stage_start_check._trained_K`` 와 같은 부모 탐색 규칙. 사본이 없으면 False
    (옛 체크포인트·배포 디렉터리) -- 그때는 아래 폭 검사를 건너뛴다.
    """
    for d in (ckpt, *ckpt.resolve().parents[:4]):
        p = d / "multi_manifest.json"
        if p.exists():
            return bool(json.loads(p.read_text())[0].get("progress"))
    return False


def _remap(arr, key, index_map, scale):
    t = torch.as_tensor(arr)
    if index_map and key in index_map:
        t = t.index_select(-1, torch.as_tensor(index_map[key]))
    if scale and key in scale:
        t = t * torch.as_tensor(scale[key], dtype=t.dtype)
    return t.numpy()


@torch.no_grad()
def run_variant(entry, ds, spans, chosen, st_all, act_all, std, policy, pre, post, device,
                exec_steps, budget, clamp, match_eps, img_cache, perfect=False, lag=0, start_offset=0.0, seed=0,
                env_k=None):
    index_map, scale = tm._index_map(entry), tm._scale_map(entry)
    per = []
    for ep in chosen:
        lo, hi = spans[ep]
        L = hi - lo
        T = int(L * budget)
        s = st_all[lo].copy()
        if start_offset > 0:
            # 시작 자세 교란: 팔 12관절에 무작위 방향·L2 크기 start_offset(rad) 을 더한다.
            # 실기 측정(lerobot_trossen eval_motion_stats.py)의 「시작점 최근접 거리」 와 같은 단위.
            rng = np.random.default_rng(seed * 1000003 + int(ep))
            d = rng.standard_normal(len(ARM))
            s[ARM] = s[ARM] + d / np.linalg.norm(d) * start_offset
        s0 = s.copy()
        k, queue, since = 0, [], 0
        k_hist, exe, off, seams, arm_err = [], [], [], [], []
        n_inf = 0
        for _ in range(T):
            if not queue and perfect:
                # 검증용: 정책 대신 매칭 프레임의 시연 액션 청크 -- 하네스가 완주를 허용하는지
                ids = np.clip(np.arange(lo + k, lo + k + exec_steps), lo, hi - 1)
                queue = list(act_all[ids])
                n_inf += 1
                since = 0
            if not queue:
                idx = lo + k
                if idx not in img_cache:
                    item = ds[idx]
                    img_cache[idx] = {kk: v for kk, v in item.items() if kk.startswith("observation.images")}
                    if len(img_cache) > 3000:
                        img_cache.pop(next(iter(img_cache)))
                batch = {kk: v.unsqueeze(0).to(device) for kk, v in img_cache[idx].items()}
                state = torch.as_tensor(s, dtype=torch.float32)
                state = tm.apply_base_state(state, entry.get("base_state", "vel"), None)
                if entry.get("task_onehot"):
                    state = tm.apply_task_onehot(state, entry["task_onehot"])
                batch[tm.STATE_KEY] = state.unsqueeze(0).to(device)
                # 단계 원핫을 ENV 토큰으로 한 번 더 (§94.7). env_k 가 None 이면 아무것도 안 한다.
                if env_k:
                    tm.apply_env_stage_token(batch, int(entry["task_onehot"][0]), env_k)
                # pre() 를 반드시 통과시킨다 -- predict_action_chunk 는 정규화를 안 한다.
                chunk = post(policy.predict_action_chunk(pre(batch)))[0].float().cpu().numpy()
                # progress 학습 모델은 17D 를 낸다. 여기는 실행열이 그대로 state 로 되먹임되므로
                # (`s = exe[-1-lag]`) 자르지 않으면 state 가 17D → 원핫 뒤 28D 가 되어 깨진다.
                chunk = chunk[:, :16]
                queue = list(chunk[:exec_steps])
                n_inf += 1
                since = 0
            a = queue.pop(0).copy()
            if clamp > 0:
                a[ARM] = np.clip(a[ARM], s[ARM] - clamp, s[ARM] + clamp)
            if since == 0 and exe:
                seams.append(float(np.abs(a[ARM] - exe[-1][ARM]).max()))
            since += 1
            # 매칭 프레임의 시연 액션과 비교 (진행도에 정렬된 팔 오차)
            arm_err.append(float(np.abs(a[ARM] - act_all[lo + k][ARM]).mean()))
            exe.append(a)
            # 팔 state 는 명령을 ``lag`` 스텝 늦게 따라간다 (데이터 실측: state[t+2] ≈ action[t],
            # 오차 0.001~0.003 rad 로 lag=2 에서 뚜렷한 최소). lag=0 은 「즉시 도달」 근사.
            s = (exe[-1 - lag] if len(exe) > lag else s0).copy()
            s[14:16] = 0.0
            wlo, whi = max(0, k - 3), min(L - 1, k + 15)
            seg = st_all[lo + wlo: lo + whi + 1]
            dist = np.linalg.norm((seg[:, MATCH] - s[MATCH]) / std[MATCH], axis=1)
            k = wlo + int(np.nonzero(dist <= dist.min() + match_eps)[0].max())
            k_hist.append(k)
            off.append(float(np.linalg.norm(st_all[lo + k][ARM] - s[ARM])))
        kh = np.array(k_hist)
        done_at = np.nonzero(kh >= 0.95 * (L - 1))[0]
        x = np.array(exe)[:, ARM]
        adv = kh[30:] - kh[:-30] if len(kh) > 30 else np.array([0])
        per.append({
            "episode": int(ep), "len": int(L), "inferences": n_inf,
            "progress": float(kh[-1] / (L - 1)), "max_progress": float(kh.max() / (L - 1)),
            "done": bool(len(done_at)), "t_done": float(done_at[0] / L) if len(done_at) else float("nan"),
            "stall": float((adv < 2).mean()), "off": float(np.mean(off)),
            "arm_err": float(np.mean(arm_err)),
            "seam_mean": float(np.mean(seams)) if seams else 0.0,
            "seam_max": float(np.max(seams)) if seams else 0.0,
            "jerk": float(np.sqrt((np.diff(x, 2, axis=0) ** 2).mean())),
            "step_max": float(np.abs(np.diff(x, axis=0)).max()),
        })
    return per


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--exec", type=int, nargs="+", default=[30, 5], dest="execs")
    ap.add_argument("--episodes", type=int, default=12)
    ap.add_argument("--budget", type=float, default=1.5)
    ap.add_argument("--clamp", type=float, default=0.1, help="팔 관절 한 스텝 최대 이동(rad). 0 이면 끔")
    ap.add_argument("--match-eps", type=float, default=0.05)
    ap.add_argument("--start-offset", type=float, default=0.0,
                    help="시작 자세를 팔 12관절 L2 기준 이만큼(rad) 무작위로 옮긴다 -- 시작 자세 민감도")
    ap.add_argument("--lag", type=int, default=2, help="팔 state 가 실행 명령을 따라가는 지연(스텝). 데이터 실측 2")
    ap.add_argument("--perfect", action="store_true", help="검증용: 정책 대신 시연 액션 (하네스가 완주를 허용하는지)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    cfg, policy, pre, post = _eo.load_policy(args.checkpoint, args.device)
    # 「줬다」 가 아니라 「먹었다」: 매니페스트 사본이 progress 라고 하면 정책 출력이 실제로
    # 17D 인지 확인한다. 어긋나면 위의 chunk[:, :16] 이 조용히 틀린 열을 자른다.
    width = int(cfg.output_features[tm.ACTION_KEY].shape[0])
    if _trained_progress(Path(args.checkpoint)):
        if width != 17:
            raise SystemExit(f"매니페스트 사본이 progress=true 인데 정책 action 폭이 {width} 다 (17 이어야 한다)")
        print("progress 학습 모델: 청크 17번째 칸(p)을 버리고 16D 로 실행한다")
    elif width != 16:
        raise SystemExit(f"정책 action 폭이 {width} 인데 매니페스트 사본에 progress 표시가 없다")
    # 2라운드 ENV 단계 토큰 (§94.7) -- 정책 설정으로 판정한다.
    env_k = tm.policy_has_env_token(cfg)
    if env_k:
        print(f"env_stage_token 학습 모델: {tm.ENV_STATE_KEY} {env_k}D 를 같이 넣는다")
    manifest = json.loads(Path(args.manifest).read_text())
    if env_k:
        for e in manifest:
            if not e.get("task_onehot") or int(e["task_onehot"][1]) != env_k:
                raise SystemExit(f"{e['repo_id']}: ENV 토큰 {env_k}D 에 맞는 task_onehot 이 없다")
    out = {"checkpoint": args.checkpoint, "perfect": args.perfect, "lag": args.lag, "start_offset": args.start_offset, "budget": args.budget, "clamp": args.clamp,
           "match_eps": args.match_eps, "chunk_size": cfg.chunk_size, "results": {}}
    n_done = 0
    for entry in manifest:
        ds = LeRobotDataset(entry["repo_id"], root=entry.get("root"))
        spans = _eo.episode_spans(ds, entry.get("episodes"))
        chosen = _er.choose_episodes(spans, args.episodes)
        index_map, scale = tm._index_map(entry), tm._scale_map(entry)
        st_all = _remap(np.stack([np.asarray(x, dtype=np.float32) for x in ds.hf_dataset["observation.state"]]),
                        tm.STATE_KEY, index_map, scale)
        act_all = _remap(np.stack([np.asarray(x, dtype=np.float32) for x in ds.hf_dataset["action"]]),
                         "action", index_map, scale)
        std = st_all.std(0) + 1e-6
        img_cache = {}
        out["results"][entry["repo_id"]] = {}
        for ex in args.execs:
            t0 = time.time()
            per = run_variant(entry, ds, spans, chosen, st_all, act_all, std, policy, pre, post,
                              args.device, ex, args.budget, args.clamp, args.match_eps, img_cache, args.perfect, args.lag, args.start_offset,
                              env_k=env_k)
            agg = {kk: float(np.nanmean([p[kk] for p in per])) for kk in per[0] if kk != "episode"}
            out["results"][entry["repo_id"]][str(ex)] = {"agg": agg, "per_episode": per}
            print(f"{entry['repo_id']} exec={ex:>2}  done {agg['done']:.2f}  progress {agg['progress']:.3f}"
                  f"  stall {agg['stall']:.3f}  off {agg['off']:.3f}  arm_err {agg['arm_err']:.4f}"
                  f"  seam {agg['seam_mean']:.3f}/{agg['seam_max']:.3f}  ({len(per)}ep, {time.time()-t0:.0f}s)",
                  flush=True)
            n_done += 1
    if n_done == 0:
        raise SystemExit("채점한 데이터셋이 0개다 -- 조용히 성공으로 끝내지 않는다")
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
