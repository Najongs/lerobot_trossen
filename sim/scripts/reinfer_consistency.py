"""재추론 일관성 — 청크 경계에서 연속 두 예측이 얼마나 어긋나는가 (실기 t02 「경계 튐」 의 오프라인 대용 후보, §94.46).

왜: 실기 10/11 t02 에서 J10·J14 는 청크 경계마다 0.26 rad 점프가 15~25회 나며 실패했고 B 는 튐 없이 거의 성공했다
(lerobot_trossen `exp/13_eval_najy_20261011/RESULT.md`). 청크 **안**의 떨림(`chunk_smooth_check`, §94.43)은 이를 가르지 못했고,
폐루프 근사(`closedloop_act`)는 t02 에서 발산한다. 남은 후보가 「같은 시연의 t 와 t+E 에서 뽑은 두 청크가 겹치는 구간에서
얼마나 다른가」 다 — 러너는 t 에서 뽑은 청크의 E 틱을 실행한 뒤 t+E 에서 다시 추론해 P_{t+E}[0] 으로 넘어간다.

  프레임   홀드아웃 `all11_task{NN}_ho_hot.json` 앞 N_EP ep × 동작 구간 25·50·75% 지점 t (chunk_smooth_check 와 같은 자리).
           두 번째 프레임은 t+E (시연 안에 있어야 함; 넘으면 그 자리는 건너뜀).
  청크     teacher-forced 첫 청크 P_t, P_{t+E} (전처리기 통과, 원핫은 그 단계). 다듬기는 하지 않는다 — 러너의 w 다듬기는 P[0] 을 그대로 두므로
           경계 양쪽 점 P_t[E-1]·P_{t+E}[0] 은 다듬기와 무관하다(w 가 가장자리 창을 줄여도 P[E-1] 은 바뀔 수 있으나 ≤ maxdiff 0.03).
  지표     same_time ‖P_t[E] − P_{t+E}[0]‖ 팔 12 L2 (rad) — **같은 절대 시점 t+E 를 두 청크가 다르게 말하는 양 = 경계 일관성** (codex 10/11)
           overlap  mean |P_t[E:E+L] − P_{t+E}[0:L]| 팔 12 (rad), L = min(CH−E, 남은 길이) — 겹침 구간 불일치 · overlap5 = 처음 5틱만
           head_err ‖P_{t+E}[0] − A[t+E]‖ — 새 청크 첫점의 오차 · drift ‖P_t[E-1] − A[t+E-1]‖ — 첫 청크가 E 틱 뒤 시연에서 뜬 양
           residual ‖(P_t[E-1]−A[t+E-1]) − (P_{t+E}[0]−A[t+E])‖ — 두 오차 벡터의 차 (jump 에서 시연 한 틱을 뺀 것)
           jump     ‖P_t[E-1] − P_{t+E}[0]‖ — 러너가 잇는 두 점의 거리. **대수적으로 jump_vec = e0 − e1 − (A[t+E]−A[t+E−1]) 라
                    장기 예측 오차(drift)가 지배한다 → 모델 간 채점에 쓰지 않는다(참고용)**. jump_ratio 는 행별 jump/jump_demo 의 중앙값
  한계     teacher-forced 라 두 번째 추론의 입력이 **시연** 관측이다. 실기에서는 P_t 를 실행해 도달한 관측이 들어가므로(J10 은 시연 속도의 58% 로
           따라가지 못했다) 이 값은 「시연 분포에서 예측 지평이 다른 두 청크의 일관성」이고 실제 경계 점프가 아니다. 최종 판정은 실기 프레임 재예측.
           실기 보고의 「경계 점프 15×·25×」 는 회수가 아니라 비(seam/rest, 팔 12 **L1 합**, lerobot_trossen eval_motion_stats.py) — 단위가 다르다.
           실기 러너의 w=3 다듬기는 P[E−1] 을 관절별 ≤0.03(L2 상한 ≈0.10) 바꿀 수 있다 — 여기서는 적용하지 않는다.
  가드     ACT 전용(cfg.type) · 매니페스트 task_onehot 의 단계 = --stage, K 일치 · 두 번째 프레임 t+E 가 t_last 를 넘으면 건너뛰고 (ep,q) 를 기록

사용: HF_HUB_OFFLINE=1 python scripts/reinfer_consistency.py --checkpoint <pretrained_model> --stage 2 --exec 60 [--out x.json]
결과 해석 전 실기 라벨(J10·J14 ✗ vs B)로 변별력을 먼저 확인한다 — 못 가르면 채점에 넣지 않는다.
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, torch

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("stage_start_check", Path(__file__).with_name("stage_start_check.py"))
ssc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ssc)
_eo, tm = ssc._eo, ssc.tm
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ARM = ssc.ARM
POINTS = (0.25, 0.50, 0.75)
N_EP = 12


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stage", type=int, required=True, help="1-based 단계")
    ap.add_argument("--exec", type=int, default=60, dest="E", help="재추론 간격(틱) = 러너 exec")
    ap.add_argument("--manifest-dir", default="configs/datasets")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint); K = ssc._trained_K(ckpt)
    cfg, policy, pre, post = _eo.load_policy(str(ckpt), args.device); dev = torch.device(args.device)
    env_k = tm.policy_has_env_token(cfg)
    sdim = int(cfg.input_features["observation.state"].shape[0]); CH = int(cfg.chunk_size); E = args.E
    if getattr(cfg, "type", "act") != "act":
        raise SystemExit(f"ACT 전용이다 (cfg.type={cfg.type}) — flow-matching 은 호출마다 잡음이 달라 불일치에 섞인다")
    if not 0 < E < CH:
        raise SystemExit(f"exec {E} 는 0 < exec < chunk {CH} 이어야 한다 (겹침 구간이 있어야 잰다)")
    k = args.stage - 1
    e = json.loads((Path(args.manifest_dir) / f"all11_task{args.stage:02d}_ho_hot.json").read_text())[0]
    oh = e.get("task_onehot")
    if K is not None:
        if not oh or int(oh[0]) != k or int(oh[1]) != K:
            raise SystemExit(f"매니페스트 task_onehot {oh} ≠ 단계 {k}/K {K}")
    if env_k is not None and (not oh or int(oh[1]) != env_k):
        raise SystemExit(f"ENV 토큰 {env_k}D 에 맞는 task_onehot 이 없다: {oh}")
    if e.get("base_state", "zero") != "zero":
        raise SystemExit(f"base_state {e.get('base_state')} 는 지원하지 않는다 (zero 만)")
    if args.data_root:
        e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
    arrs = ssc.episode_arrays(e["root"])
    ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
    spans = _eo.episode_spans(ds, e.get("episodes"))
    print(f"체크포인트 {ckpt}  K={K}  state {sdim}D  chunk {CH}  exec {E}  단계 t{args.stage:02d}  ep {min(N_EP, len(spans))}")

    def chunk(item):
        st = item["observation.state"]
        if K is not None or env_k is not None or sdim >= 16:
            st = tm.apply_base_state(st.clone(), "zero")
            if K is not None:
                st = tm.apply_task_onehot(st, (k, K))
        else:
            st = st[:sdim].clone()
        assert st.shape[0] == sdim, f"state {st.shape[0]} ≠ 모델 {sdim}"
        b = {c: item[c].unsqueeze(0).to(dev) for c in item if c.startswith("observation.images")}
        b["observation.state"] = st.unsqueeze(0).to(dev)
        tm.apply_env_stage_token(b, k, env_k)
        P = post(_eo.chunk_with_noise(policy, pre(b), None))[0].float().cpu().numpy()
        assert P.shape == (CH, 16) or P.shape == (CH, 17), f"청크 모양 {P.shape} ≠ ({CH}, 16|17)"
        assert np.isfinite(P).all(), "청크에 NaN/Inf"
        return P[:, :16]   # progress 모델(17D)은 p 칸을 버린다

    def get(lo, ep, t):
        item = ds[lo + t]
        assert int(item["episode_index"]) == int(ep) and int(item["frame_index"]) == t, \
            f"전역 인덱스 함정: ep {ep} t {t} → item ep {int(item['episode_index'])} frame {int(item['frame_index'])}"
        return item

    rows = []; skipped = []
    for ep in list(spans)[:N_EP]:
        lo, hi = spans[ep]; S, A = arrs[ep]
        n = len(A); assert n == hi - lo, f"ep {ep}: parquet 길이 {n} ≠ span {hi - lo}"
        t_on, t_last = tm.motion_bounds(S, A)
        if t_last <= t_on:
            continue
        for q in POINTS:
            t = int(t_on + q * (t_last - t_on))
            if t + E > t_last:        # 두 번째 프레임이 동작 구간 밖(정지 구간·시연 밖) — 「머물기」 청크가 섞인다
                skipped.append(dict(ep=int(ep), q=q, t=t))
                continue
            P0 = chunk(get(lo, ep, t)); P1 = chunk(get(lo, ep, t + E))
            L = min(CH - E, n - (t + E))
            e0 = P0[E - 1, ARM] - A[t + E - 1, ARM]; e1 = P1[0, ARM] - A[t + E, ARM]
            jump = float(np.linalg.norm(P0[E - 1, ARM] - P1[0, ARM]))
            jump_demo = float(np.linalg.norm(A[t + E - 1, ARM] - A[t + E, ARM]))
            rows.append(dict(ep=int(ep), t=t, q=q, L=int(L),
                             same_time=float(np.linalg.norm(P0[E, ARM] - P1[0, ARM])),
                             overlap=float(np.abs(P0[E:E + L, ARM] - P1[:L, ARM]).mean()),
                             overlap5=float(np.abs(P0[E:E + min(5, L), ARM] - P1[:min(5, L), ARM]).mean()),
                             head_err=float(np.linalg.norm(e1)), drift=float(np.linalg.norm(e0)),
                             residual=float(np.linalg.norm(e0 - e1)),
                             jump=jump, jump_demo=jump_demo, jump_ratio=jump / max(jump_demo, 1e-3)))

    if not rows:
        raise SystemExit("잰 자리가 없다 — exec 가 시연 길이보다 긴가")
    g = lambda key: np.array([r[key] for r in rows])
    summ = dict(n=len(rows), n_skipped=len(skipped))
    for key in ("same_time", "overlap", "overlap5", "head_err", "drift", "residual", "jump", "jump_demo", "jump_ratio"):
        summ[key] = float(np.median(g(key))); summ[key + "_p90"] = float(np.percentile(g(key), 90))
    print(f"n={summ['n']} (건너뜀 {len(skipped)})  same_time 중앙 {summ['same_time']:.3f} / p90 {summ['same_time_p90']:.3f} rad"
          f"   overlap {summ['overlap']:.3f} (처음 5틱 {summ['overlap5']:.3f})")
    print(f"head_err {summ['head_err']:.3f}  drift {summ['drift']:.3f}  residual {summ['residual']:.3f}"
          f"   [참고] jump {summ['jump']:.3f} / 시연 한 틱 {summ['jump_demo']:.3f} / 행별 비 중앙 {summ['jump_ratio']:.1f}×")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(dict(checkpoint=str(ckpt), stage=args.stage, chunk=CH, exec=E, state_dim=sdim,
                                                  repo_id=e["repo_id"], root=e.get("root"), episodes=e.get("episodes"),
                                                  n_ep=N_EP, points=POINTS, smoothing=None, skipped=skipped,
                                                  summary=summ, rows=rows), indent=1))
        print(f"→ {args.out}")


if __name__ == "__main__":
    main()
