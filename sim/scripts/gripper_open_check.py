"""그리퍼 미개방의 원인 가르기 (D2, multi_server_setup 「1호기 → 2호기 작업 지시 (2026-10-07 밤)」).

D(`task02_hesitation_check.py`)는 처음 3 s 창이라 시연이 그 안에 그리퍼를 안 여는 ep 가 많았다. 여기서는 시연이 **실제로 여는 순간**에 맞춘다.
단계: 잡기 t02(튜브)·t06(비커, **task_index 0 에피소드만** -- ti1 은 이동만)·t08(비커 꺼내기), 대조로 놓기 t05·t11. 홀드아웃 전 에피소드.

  t_open     gt 그리퍼 action(action[6]=왼, [13]=오른)이 처음 ≥ OPEN(0.03) 인 프레임 -- 팔별. 한 번도 안 넘으면 그 팔 제외(개수 보고).
  teacher-forced: 시연 프레임 t 를 그대로 `pre()` 를 거쳐 넣는다 (`stage_start_check.predict_first` 재사용) -- 청크 하나.
  1 recall     t ∈ [t_open − WIN, t_open] (WIN=21, 1 s @21 Hz) 각 프레임의 예측 청크에서 같은 팔 그리퍼가 지평 안에 ≥ OPEN 에 닿는 비율.
  2 lead       창 안에서 처음으로 ≥ OPEN 을 낸 질의 프레임이 t_open 보다 몇 틱 앞인가 (팔·ep 별 → 중앙값; 끝까지 안 열면 「없음」, 개수 보고).
               참고로 open_offset = (질의 프레임 + 청크 안 첫 ≥OPEN 위치) − t_open 의 중앙값도 낸다 (예측한 개방 시각의 어긋남, 음수 = 이르게).
  3 false_pos  앞으로 CH 틱 동안 gt 그 팔이 < CLOSED(0.01) 인 (ep, t, 팔) 에서 무작위 N_FP(50)/단계 -- 예측이 ≥ OPEN 을 내는 비율.
  4 swap_recall 1 의 같은 프레임에서 **state 의 그리퍼 칸(state[6]·[13], 원시 단위, `pre()` 전)** 만 그 팔의 t_open+10 프레임 state 값으로
               바꿨을 때의 개방 재현율 -- 「그리퍼를 state 에서 복사하는 지름길」 시험.
  5 blank_recall (`--blank-images`) 1 의 같은 프레임에서 **세 카메라를 전부 0(검정)** 으로 바꿨을 때의 개방 재현율 -- recall 보다 떨어지면
               영상이 그리퍼를 정하는 것, 안 떨어지면 다른 관절·원핫·위상으로 외운 것 (codex 교차 검토 요청, multi_server_setup 10-08).
               state 마스크 런(`mask_state_dims`)의 「영상으로 배웠다」 판정용. 0 은 학습의 image_dropout 과 같은 가림 값이다.
               ⚠️ image_dropout 으로 학습한 모델에겐 「카메라 0」 이 **학습된 입력**이라 분포 밖 시험이 아니다(1호기 10-08) → 6 을 같이 본다.
  6 imgtime_recall (`--swap-img-time`) 1 의 같은 프레임에서 세 카메라를 **같은 ep 의 t_pre = t_open − PRE(42 틱 = 2 s) 프레임 영상**으로 바꿨을 때
               -- 「지금 장면이 개방 시점임」 을 영상이 알려 주는지(분포 안 교환). recall 보다 떨어지면 영상이 그리퍼 시점을 정한다.
  7 armswap_recall (`--swap-arm`) 1 의 같은 프레임에서 **팔 12칸 state(원시 단위, `pre()` 전)** 만 t_pre 프레임 값으로 바꿨을 때
               -- 그리퍼 state 를 가린 모델이 팔 자세로 지금 그리퍼 상태를 복원하는지(간접 경로). recall 보다 떨어지면 팔 자세가 실어 나른다.

문턱 두 가지 (`--thr`):
  fixed  지시 그대로 -- 개방 = gt ≥ 0.03, 예측도 ≥ 0.03. **t02 만 의미가 있다** -- 단계마다 여는 폭이 달라서(홀드아웃 gt 최대: t02 0.041 ·
         t05 0.031 · t06 오른 0.020 · t08 0.027/0.012 · t11 0.026) t06·t08·t11 은 0.03 을 한 번도 안 넘는다.
  rel    (기본) 팔·ep 마다 문턱 = 그 ep 그 팔 gt 최대의 REL(50%), 최대가 MIN_OPEN(0.01) 미만이면 「안 엶」. 예측도 같은 문턱.
         오검출 문턱은 단계·팔별 「여는 ep 들의 gt 최대 중앙값 × REL」.

판정 (한 줄, 지시문 그대로): teacher-forced 에서도 ≈0 → 학습 쪽 · teacher-forced 에선 열린다(recall ≥ 0.5) → 폐루프 · 교환으로만 열린다 → state 복사 지름길.

사용: HF_HUB_OFFLINE=1 python scripts/gripper_open_check.py --checkpoint <pretrained_model> --data-root <DR>/kiroaiseoul [--device cuda] --out <json>
"""
import argparse, glob, importlib.util, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch

warnings.filterwarnings("ignore")
_here = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("stage_start_check", _here / "stage_start_check.py")
ssc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ssc)
_eo, tm = ssc._eo, ssc.tm
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

STAGES = {1: "grasp", 5: "grasp", 7: "grasp", 4: "place", 10: "place"}   # 0-based: t02 t06 t08 / t05 t11
TI0_ONLY = {5}                                                             # t06: task_index 0 (잡기) 에피소드만
GRIP = {"L": 6, "R": 13}
ARM = ssc.ARM                   # 팔 12관절 (그리퍼 6·13 제외) -- --swap-arm 이 바꾸는 칸
OPEN, CLOSED = 0.03, 0.01
REL, MIN_OPEN = 0.5, 0.01
WIN = 21
SWAP_AFTER = 10
PRE = 42                        # 틱 -- 「개방 전」 비교 프레임 t_pre = t_open − PRE (2 s @21 Hz)
N_FP = 50


def episode_task_index(root):
    fs = sorted(glob.glob(str(Path(root) / "data" / "*" / "*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "task_index"]) for f in fs])
    return {int(e): sorted(set(int(x) for x in g)) for e, g in d.groupby("episode_index")["task_index"]}


def load_cpu(ckpt):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    cfg = PreTrainedConfig.from_pretrained(str(ckpt)); cfg.device = "cpu"
    tm.checkpoint_action_space(ckpt, cfg)  # rel_eef·state_free 체크포인트는 여기서 멈춘다
    policy = get_policy_class(cfg.type).from_pretrained(str(ckpt), config=cfg).to("cpu").eval()
    ov = {"device_processor": {"device": "cpu"}}
    pre, post = make_pre_post_processors(cfg, pretrained_path=str(ckpt), preprocessor_overrides=ov, postprocessor_overrides=ov)
    return cfg, policy, pre, post


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest-dir", default="configs/datasets")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0, help="오검출 표본 추출 시드")
    ap.add_argument("--thr", choices=("rel", "fixed"), default="rel")
    ap.add_argument("--blank-images", action="store_true", help="개방 창 프레임마다 세 카메라를 0 으로 바꾼 재현율(blank_recall)도 낸다")
    ap.add_argument("--swap-img-time", action="store_true", help="세 카메라를 같은 ep 의 t_open−PRE 프레임 영상으로 바꾼 재현율(imgtime_recall)")
    ap.add_argument("--swap-arm", action="store_true", help="팔 12칸 state 를 t_open−PRE 프레임 값으로 바꾼 재현율(armswap_recall)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint); K = ssc._trained_K(ckpt)
    cfg, policy, pre, post = load_cpu(ckpt) if args.device == "cpu" else _eo.load_policy(str(ckpt), args.device)
    dev = torch.device(args.device)
    if _eo.policy_has_lang(cfg, pre) is not None:
        raise SystemExit("언어 조건 모델은 이 도구 범위 밖이다 (ACT 원핫 전용)")
    env_k = tm.policy_has_env_token(cfg)
    CH = cfg.chunk_size
    rng = np.random.default_rng(args.seed)
    print(f"체크포인트 {ckpt}  K={K}  env={env_k}  chunk {CH}  문턱 {args.thr} ({'gt 최대×%.2f, 최소 %.2f' % (REL, MIN_OPEN) if args.thr == 'rel' else OPEN})  창 {WIN}  교환 t_open+{SWAP_AFTER}")

    def predict(item, k):
        return ssc.predict_first(policy, pre, post, item, K, k, dev, env_k)   # (CH, ≥16)

    results = {}
    for k, kind in STAGES.items():
        e = json.loads((Path(args.manifest_dir) / f"all11_task{k + 1:02d}_ho_hot.json").read_text())[0]
        if args.data_root:
            e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
        arrs = ssc.episode_arrays(e["root"])
        eps = list(e.get("episodes") or arrs)
        if k in TI0_ONLY:
            ti = episode_task_index(e["root"])
            eps = [ep for ep in eps if ti.get(int(ep)) == [0]]
        ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
        spans = _eo.episode_spans(ds, e.get("episodes"))
        cache = {}

        def item_at(ep, t):
            key = (ep, t)
            if key not in cache:
                cache[key] = ds[spans[ep][0] + t]
            return cache[key]

        rec, swp, blk, imt, arw, leads, offs, n_noopen, n_arms, rows = [], [], [], [], [], [], [], 0, 0, []
        fp_pool = []
        arm_max = {arm: [] for arm in GRIP}   # 단계·팔별 여는 ep 의 gt 최대 (rel 오검출 문턱)
        for ep in eps:
            ep = int(ep)
            if ep not in spans:
                continue
            S, A = arrs[ep]
            assert spans[ep][1] - spans[ep][0] == len(S), f"ep {ep}: span ≠ parquet 길이"
            for arm, g in GRIP.items():
                # 오검출 후보: 앞으로 CH 틱 동안 gt 가 닫힘
                closed = np.array([A[t:t + CH, g].max() < CLOSED for t in range(len(A) - CH)])
                fp_pool += [(ep, int(t), arm) for t in np.flatnonzero(closed)]
                n_arms += 1
                gmax = float(A[:, g].max())
                if args.thr == "rel":
                    thr = REL * gmax
                    if gmax < MIN_OPEN:
                        n_noopen += 1
                        continue
                    arm_max[arm].append(gmax)
                else:
                    thr = OPEN
                hit = np.flatnonzero(A[:, g] >= thr)
                if len(hit) == 0:
                    n_noopen += 1
                    continue
                t_open = int(hit[0])
                s_open = S[min(t_open + SWAP_AFTER, len(S) - 1), [6, 13]]
                r_hits, s_hits, b_hits, i_hits, a_hits, first, off = [], [], [], [], [], None, []
                t_pre = max(0, t_open - PRE)
                for t in range(max(0, t_open - WIN), t_open + 1):
                    it = item_at(ep, t)
                    p = predict(it, k)[:, g]
                    h = bool(p.max() >= thr); r_hits.append(h)
                    if h:
                        j = int(np.flatnonzero(p >= thr)[0]); off.append(t + j - t_open)
                        if first is None:
                            first = t
                    it2 = dict(it); st = it["observation.state"].clone()
                    st[6], st[13] = float(s_open[0]), float(s_open[1])
                    it2["observation.state"] = st
                    s_hits.append(bool(predict(it2, k)[:, g].max() >= thr))
                    if args.blank_images:
                        it3 = {c: (torch.zeros_like(v) if c.startswith("observation.images") else v) for c, v in it.items()}
                        b_hits.append(bool(predict(it3, k)[:, g].max() >= thr))
                    if args.swap_img_time:
                        ip = item_at(ep, t_pre)
                        it4 = {c: (ip[c] if c.startswith("observation.images") else v) for c, v in it.items()}
                        i_hits.append(bool(predict(it4, k)[:, g].max() >= thr))
                    if args.swap_arm:
                        st5 = it["observation.state"].clone(); st5[ARM] = torch.as_tensor(S[t_pre, ARM], dtype=st5.dtype)
                        it5 = dict(it); it5["observation.state"] = st5
                        a_hits.append(bool(predict(it5, k)[:, g].max() >= thr))
                rec += r_hits; swp += s_hits; blk += b_hits; imt += i_hits; arw += a_hits
                leads.append(None if first is None else t_open - first)
                if off:
                    offs.append(float(np.median(off)))
                rows.append(dict(ep=ep, arm=arm, t_open=t_open, thr=thr, recall=float(np.mean(r_hits)), swap_recall=float(np.mean(s_hits)),
                                 blank_recall=float(np.mean(b_hits)) if b_hits else None,
                                 imgtime_recall=float(np.mean(i_hits)) if i_hits else None, armswap_recall=float(np.mean(a_hits)) if a_hits else None,
                                 t_pre=t_pre, lead=leads[-1], gt_open_max=float(A[:, g].max())))
        pick = rng.choice(len(fp_pool), size=min(N_FP, len(fp_pool)), replace=False) if fp_pool else []
        fp_thr = {arm: (REL * float(np.median(v)) if v else None) if args.thr == "rel" else OPEN for arm, v in arm_max.items()}
        fp = []
        for i in pick:
            ep, t, arm = fp_pool[int(i)]
            if fp_thr[arm] is None:
                continue
            fp.append(bool(predict(item_at(ep, t), k)[:, GRIP[arm]].max() >= fp_thr[arm]))
        got = [x for x in leads if x is not None]
        summ = dict(kind=kind, n_ep=len(eps), n_arms=n_arms, n_noopen=n_noopen, n_open_arms=len(leads), n_frames=len(rec),
                    recall=float(np.mean(rec)) if rec else None, swap_recall=float(np.mean(swp)) if swp else None,
                    blank_recall=float(np.mean(blk)) if blk else None,
                    imgtime_recall=float(np.mean(imt)) if imt else None, armswap_recall=float(np.mean(arw)) if arw else None, lead_median=float(np.median(got)) if got else None, lead_none=int(sum(x is None for x in leads)),
                    open_offset_median=float(np.median(offs)) if offs else None,
                    false_pos=float(np.mean(fp)) if fp else None, n_fp=len(fp), fp_thr=fp_thr)
        results[f"t{k + 1:02d}"] = dict(summary=summ, arms=rows)
        f = lambda v, fmt: "-" if v is None else format(v, fmt)
        print(f"t{k + 1:02d} {kind:5s} | ep {len(eps):3d} 팔 {n_arms:3d} (안 엶 {n_noopen:3d}) | recall {f(summ['recall'], '.2f')} (n={len(rec)}) | "
              f"lead {f(summ['lead_median'], '.0f')} 틱 (없음 {summ['lead_none']}/{len(leads)}) | offset {f(summ['open_offset_median'], '+.0f')} | "
              f"FP {f(summ['false_pos'], '.2f')} (n={len(fp)}) | swap recall {f(summ['swap_recall'], '.2f')}"
              + (f" | blank recall {f(summ['blank_recall'], '.2f')}" if args.blank_images else "")
              + (f" | img@t_pre recall {f(summ['imgtime_recall'], '.2f')}" if args.swap_img_time else "")
              + (f" | arm@t_pre recall {f(summ['armswap_recall'], '.2f')}" if args.swap_arm else ""))

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(checkpoint=str(ckpt), thr_mode=args.thr, rel=REL, min_open=MIN_OPEN, open_thr=OPEN, closed_thr=CLOSED, win=WIN, swap_after=SWAP_AFTER,
                                                  chunk=int(CH), stages=results), indent=1))
        print(f"→ {args.out}")


if __name__ == "__main__":
    main()
