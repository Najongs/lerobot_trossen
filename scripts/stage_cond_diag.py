"""단계 조건 진단 -- 11단계 단일 ACT 가 「지금 어느 단계인가」를 원핫·카메라·팔 state 중 무엇으로 정하나.

10/06 실기(lerobot_trossen `eval_najy_results_1006.md`)에서 M1 은 task05 자리(원핫 5/11)에서 task04 동작을 했다.
task05 의 시작은 task04 의 끝과 장면·자세가 거의 같다. 이 스크립트는 그 관찰을 **인접 단계 쌍 10개 전부**로 넓힌다.

쌍 (k, k+1) 마다 홀드아웃에서 두 묶음을 뽑는다 -- A = k+1 의 시작 프레임, B = k 의 끝 프레임 (실기에서 단계가 넘어가는 순간 양쪽).
같은 프레임에 입력 하나만 바꿔 action 청크(팔 12관절, rad)가 얼마나 변하는지 잰다:
  hot_swap   원핫 k+1 ↔ k (영상·state 고정)           -- 원핫이 하는 일의 크기
  hot_zero   원핫 k+1 ↔ 전부 0                         -- 원핫을 아예 빼면
  hot_far    원핫 k+1 ↔ 멀리 있는 단계                 -- 원핫 효과의 상한 참고값
  img_swap   영상 A ↔ B (state·원핫 고정)             -- 카메라가 하는 일
  state_swap state A ↔ B (영상·원핫 고정, 상대 움직임) -- 팔 자세가 하는 일
그리고 A 프레임의 정답 청크에 대한 오차를 원핫 정답(k+1)/직전(k)/0 으로 비교한다 -- 원핫이 틀렸을 때 **실제로 다른 행동**이 나오는지,
청크 끝 이동량 |a[-1]-s| 로 「정지」(task05 실기 증상)도 같이 본다.

채점이 아니라 진단이다 -- 문턱 없음. 수치는 시연 분포 안(홀드아웃)의 교란 응답이라 실기 성공률을 대변하지 않는다.
학습 매니페스트(`multi_manifest.json`)에 `task_onehot` 이 없는 체크포인트(원핫 없음 모델)는 hot_* 를 건너뛴다.
`env_stage_token` 으로 학습한 체크포인트(§94.7)는 원핫 교환 때 state 뒤 K 칸과 `observation.environment_state` 토큰을 **같이** 바꾼다.

사용 (trossen-ai-simulation 루트, lerobot 0.4.1):
  CUDA_VISIBLE_DEVICES=<uuid> HF_HUB_OFFLINE=1 uv run --no-sync python scripts/stage_cond_diag.py \
      --checkpoint /raid/kiro-ai/deploy/act_all11_hot_27D_120k_s1000/pretrained_model \
      --manifest-dir configs/datasets --out /raid/kiro-ai/eval/HOT_diag_s1000.json
  2호기처럼 데이터 루트가 다르면 --data-root <디렉터리> (그 아래 <repo 이름>/ 를 찾는다).
"""
import argparse
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")

_spec = importlib.util.spec_from_file_location("eval_offline", Path(__file__).with_name("eval_offline.py"))
_eo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_eo)
tm = _eo.tm

from lerobot.datasets.factory import resolve_delta_timestamps  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402

ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]  # 그리퍼(6·13) 제외
HO_GLOB = "all11_task*_ho_hot.json"


def _trained_onehot(ckpt: Path):
    """multi_manifest.json 에서 원핫 K 와 base_state 를 읽는다 -- 배포 사본은 체크포인트 옆,
    학습 런은 ``<output_dir>/multi_manifest.json`` (pretrained_model 에서 세 단계 위, eval_rollout 과 같다)."""
    for d in (ckpt, *ckpt.resolve().parents[:4]):
        p = d / "multi_manifest.json"
        if p.exists():
            m = json.loads(p.read_text())
            hot = m[0].get("task_onehot")
            return (int(hot[1]) if hot else None), m[0].get("base_state", "vel")
    return None, None


def load_side(entry, cfg, window, per_side):
    """홀드아웃 에피소드의 시작/끝 window 프레임에서 per_side 개를 고르게 뽑는다 → (items_start, items_end)."""
    meta = LeRobotDatasetMetadata(entry["repo_id"], entry.get("root"))
    ds = LeRobotDataset(entry["repo_id"], root=entry.get("root"), episodes=entry.get("episodes"),
                        delta_timestamps=resolve_delta_timestamps(cfg, meta))
    spans = _eo.episode_spans(ds, entry.get("episodes"))
    eps = sorted(spans)
    pick = [eps[i] for i in np.linspace(0, len(eps) - 1, min(per_side, len(eps))).round().astype(int)]
    per_ep = max(1, per_side // len(pick))
    start, end = [], []
    for ep in pick:
        lo, hi = spans[ep]
        w = min(window, hi - lo)
        for off in np.linspace(0, w - 1, per_ep).round().astype(int):
            start.append(ds[lo + int(off)])
            end.append(ds[hi - w + int(off)])
    return start[:per_side], end[:per_side], float(meta.fps)


def make_batch(items, states, device):
    """items 의 영상 + 주어진 state 로 배치. state 는 (N, 14|16) numpy -- 베이스 2칸은 0, 원핫은 나중에."""
    cams = [k for k in items[0] if k.startswith("observation.images")]
    b = {c: torch.stack([it[c] for it in items]).to(device) for c in cams}
    b["observation.state"] = torch.as_tensor(np.asarray(states), dtype=torch.float32)
    return b


def hot_state(st16, hot_idx, K):
    """(N,16) 14D+베이스0 state 에 원핫 K 칸을 붙인다. hot_idx None → 전부 0."""
    st = torch.as_tensor(st16, dtype=torch.float32).clone()
    st = tm.apply_base_state(st, "zero")   # 베이스 칸 0 (14D 데이터셋이면 16D 로 패딩)
    if K is None:
        return st
    extra = torch.zeros(st.shape[0], K)
    if hot_idx is not None:
        extra[:, hot_idx] = 1.0
    return torch.cat([st, extra], dim=-1)


@torch.no_grad()
def predict(policy, pre, post, items, st16, hot_idx, K, device, env_k=None, env_idx="same"):
    """``hot_idx`` 가 state 뒤 원핫과 ENV 토큰 **둘 다**를 정한다 (§94.7).

    「원핫 교환」(hot_swap·hot_zero·hot_far)의 뜻이 그것이다 -- 한쪽만 바꾸면 두 입력이
    서로 모순된 단계를 말하게 되고, 그것은 배포에서 일어나지 않는 교란이다.
    ``hot_idx=None`` (hot_zero) 은 ENV 토큰도 전부 0 이 된다. ``env_k`` 가 None 이면
    (ENV 없는 체크포인트) 아래 호출은 아무것도 하지 않는다.
    """
    b = make_batch(items, hot_state(st16, hot_idx, K), device)
    b["observation.state"] = b["observation.state"].to(device)
    # env_idx="same" 이면 ENV 토큰도 hot_idx(배포와 같은 교란). --swap-carrier state|env 는 한쪽만 바꿔
    # 「어느 입력이 단계를 나르나」 를 가른다(codex 지적: 2라운드의 핵심 질문을 분리) -- 배포에는 없는 교란.
    tm.apply_env_stage_token(b, hot_idx if env_idx == "same" else env_idx, env_k)
    out = post(policy.predict_action_chunk(pre(b)))
    return out.float().cpu().numpy()[:, :, ARM]  # (N, chunk, 12)


def l2(a, b):
    """프레임별: 청크 전 스텝의 관절 L2 평균 → (N,)"""
    return np.linalg.norm(a - b, axis=-1).mean(-1)


def stat(x):
    x = np.asarray(x)
    return {"median": float(np.median(x)), "p90": float(np.percentile(x, 90)), "n": int(len(x))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="pretrained_model 디렉터리")
    ap.add_argument("--manifest-dir", default="configs/datasets", help=f"{HO_GLOB} 가 있는 곳")
    ap.add_argument("--data-root", default=None, help="매니페스트 root 대신 <이 디렉터리>/<repo 이름> 을 쓴다 (2호기)")
    ap.add_argument("--window", type=int, default=45, help="에피소드 시작/끝에서 보는 프레임 수 (30fps 기준 1.5초)")
    ap.add_argument("--per-side", type=int, default=48, help="쌍마다 A·B 각각 프레임 수")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--swap-carrier", choices=("both", "state", "env"), default="both",
                    help="원핫 교환을 어느 입력에 거나: both(배포와 같음, 기본) · state(뒤 11칸만, ENV 는 정답) · env(ENV 토큰만, state 는 정답). ENV 체크포인트에서만 state/env 가능")
    ap.add_argument("--per-camera", action="store_true", help="영상 교환을 카메라 한 대씩 따로도 잰다 (img_swap:cam_high 등)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    K, base_mode = _trained_onehot(ckpt)
    cfg, policy, pre, post = _eo.load_policy(str(ckpt), args.device)
    state_dim = cfg.input_features["observation.state"].shape[0]
    # ENV 단계 토큰 여부는 **정책 설정**으로 판정한다 (홀드아웃 매니페스트엔 플래그가 없다).
    env_k = tm.policy_has_env_token(cfg)
    if env_k is not None and K is not None and env_k != K:
        raise SystemExit(f"체크포인트 ENV 토큰 {env_k}D ≠ 학습 원핫 K={K} -- 다른 런의 매니페스트 사본이다")
    if K is None and state_dim > 16:
        raise SystemExit(f"state {state_dim}D 인데 multi_manifest.json 에 task_onehot 이 없다 -- 사본 매니페스트를 체크포인트 옆에 두라")
    if K is not None and state_dim != 16 + K:
        raise SystemExit(f"state {state_dim}D ≠ 16+K({K}) -- 체크포인트와 매니페스트가 다른 런이다")
    if base_mode not in (None, "zero"):
        print(f"⚠️ 학습 base_state={base_mode!r} -- 이 진단은 베이스 칸을 0 으로 넣는다 (14D 모델용)")

    entries = {}
    for p in sorted(Path(args.manifest_dir).glob(HO_GLOB)):
        e = json.loads(p.read_text())[0]
        if args.data_root:
            e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
        entries[int(e["task_onehot"][0])] = e
    stages = sorted(entries)
    if stages != list(range(len(stages))):
        raise SystemExit(f"홀드아웃 매니페스트 단계 번호가 연속이 아니다: {stages}")
    print(f"체크포인트 {ckpt}  state {state_dim}D  원핫 K={K}  env_stage_token={env_k or '없음'}  "
          f"단계 {len(stages)}  window {args.window}  per-side {args.per_side}")

    sides = {}
    for k in stages:
        s, e, fps = load_side(entries[k], cfg, args.window, args.per_side)
        sides[k] = (s, e)
        print(f"  단계 {k + 1:2d} {entries[k]['repo_id'].split('/')[1]:45s} 홀드아웃 {len(entries[k]['episodes']):3d}ep  "
              f"시작 {len(s)} / 끝 {len(e)} 프레임  fps {fps:g}")

    dev = torch.device(args.device)
    if args.swap_carrier != "both" and env_k is None:
        raise SystemExit("--swap-carrier state|env 는 ENV 토큰이 있는 체크포인트에서만 뜻이 있다")
    P = lambda items, st, hot: predict(policy, pre, post, items, st, hot, K, dev, env_k)  # noqa: E731  (두 입력 같은 단계)
    def PS(items, st, correct, swapped):
        """교환 변형: --swap-carrier 에 따라 state 원핫 / ENV 토큰 / 둘 다에 swapped 를 넣고 나머지는 correct."""
        if args.swap_carrier == "both":
            return predict(policy, pre, post, items, st, swapped, K, dev, env_k)
        if args.swap_carrier == "state":
            return predict(policy, pre, post, items, st, swapped, K, dev, env_k, env_idx=correct)
        return predict(policy, pre, post, items, st, correct, K, dev, env_k, env_idx=swapped)
    results = []
    hdr = ("쌍      | hot_swap  hot_zero  hot_far | img_swap state_swap | gt오차 정답  직전   0   | 이동 gt  정답  직전")
    print("\n" + hdr)
    print("-" * len(hdr))
    for k in stages[:-1]:
        A, B = sides[k + 1][0], sides[k][1]
        n = min(len(A), len(B))
        A, B = A[:n], B[:n]
        stA = np.stack([it["observation.state"].numpy() for it in A])
        stB = np.stack([it["observation.state"].numpy() for it in B])
        gtA = np.stack([it["action"].numpy() for it in A])[:, :, ARM]
        gtB = np.stack([it["action"].numpy() for it in B])[:, :, ARM]
        far = (k + 1 + len(stages) // 2) % len(stages)
        r = {"pair": f"t{k + 1:02d}->t{k + 2:02d}", "k": k, "n": n}

        a_cur = P(A, stA, k + 1)                     # A 프레임, 정답 원핫
        b_cur = P(B, stB, k)                         # B 프레임, 정답 원핫
        if K is not None:
            a_prev, a_zero, a_far = PS(A, stA, k + 1, k), PS(A, stA, k + 1, None), PS(A, stA, k + 1, far)
            b_next = PS(B, stB, k, k + 1)
            r["hot_swap"] = stat(np.concatenate([l2(a_cur, a_prev), l2(b_cur, b_next)]))
            r["hot_zero"] = stat(l2(a_cur, a_zero))
            r["hot_far"] = stat(l2(a_cur, a_far))
            r["gt_err_A"] = {"correct": stat(l2(a_cur, gtA)), "prev": stat(l2(a_prev, gtA)), "zero": stat(l2(a_zero, gtA))}
            r["gt_err_B"] = {"correct": stat(l2(b_cur, gtB)), "next": stat(l2(b_next, gtB))}
            mv = lambda a, st: np.linalg.norm(a[:, -1] - st[:, ARM], axis=-1)  # noqa: E731
            r["move_A"] = {"gt": stat(mv(gtA, stA)), "correct": stat(mv(a_cur, stA)), "prev": stat(mv(a_prev, stA))}
        # 영상 교환: state 는 A 것, 영상만 B -- 원핫은 k+1 고정
        a_imgB = P(B, stA, k + 1)
        r["img_swap"] = stat(l2(a_cur, a_imgB))
        if args.per_camera:
            # 카메라 한 대씩만 B 것으로 바꾼 item (나머지는 A) -- 어느 카메라가 단계·동작을 나르나
            cams = [c for c in A[0] if c.startswith("observation.images")]
            for c in cams:
                mixed = [dict(ia, **{c: ib[c]}) for ia, ib in zip(A, B)]
                r[f"img_swap:{c.split('.')[-1]}"] = stat(l2(a_cur, P(mixed, stA, k + 1)))
        # state 교환: 영상은 A 것, state 만 B -- 청크를 각자 state 기준 상대 움직임으로 비교
        a_stB = P(A, stB, k + 1)
        r["state_swap"] = stat(l2(a_cur - stA[:, None, ARM], a_stB - stB[:, None, ARM]))
        results.append(r)
        if K is not None:
            print(f"{r['pair']} | {r['hot_swap']['median']:.3f}     {r['hot_zero']['median']:.3f}     {r['hot_far']['median']:.3f}  "
                  f"| {r['img_swap']['median']:.3f}    {r['state_swap']['median']:.3f}    "
                  f"| {r['gt_err_A']['correct']['median']:.3f} {r['gt_err_A']['prev']['median']:.3f} {r['gt_err_A']['zero']['median']:.3f} "
                  f"| {r['move_A']['gt']['median']:.3f} {r['move_A']['correct']['median']:.3f} {r['move_A']['prev']['median']:.3f}")
        else:
            print(f"{r['pair']} |   (원핫 없음)                 | {r['img_swap']['median']:.3f}    {r['state_swap']['median']:.3f}")

    if args.per_camera:
        print("\n카메라별 영상 교환 (청크 L2 중앙, rad) -- 어느 카메라가 동작을 정하나:")
        for r in results:
            print(f"  {r['pair']}  전체 {r['img_swap']['median']:.3f} | " + "  ".join(f"{k.split(':')[1]} {v['median']:.3f}" for k, v in r.items() if k.startswith("img_swap:")))
    if K is not None:
        print("\n원핫/영상 비 (중앙값 기준, 1 미만이면 카메라가 원핫보다 더 많이 정한다):")
        for r in results:
            ratio = r["hot_swap"]["median"] / max(r["img_swap"]["median"], 1e-9)
            d_prev = r["gt_err_A"]["prev"]["median"] - r["gt_err_A"]["correct"]["median"]
            print(f"  {r['pair']}  hot/img {ratio:.2f}   hot/state {r['hot_swap']['median'] / max(r['state_swap']['median'], 1e-9):.2f}"
                  f"   직전 원핫으로 바꿨을 때 gt 오차 증가 {d_prev:+.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"checkpoint": str(ckpt), "K": K, "swap_carrier": args.swap_carrier, "window": args.window,
                                              "per_side": args.per_side, "pairs": results}, indent=1, ensure_ascii=False))
        print(f"\n→ {args.out}")


if __name__ == "__main__":
    main()
