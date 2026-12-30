"""진행도 채점 -- 17D(action 에 progress 칸) 모델이 홀드아웃 프레임에서 내는 p 가 라벨과 맞나 (계획 §2).

에피소드마다 (t_on, t_last) 를 **학습과 같은 함수** `train_multi.motion_bounds` 로 구하고 프레임 집합을 뽑는다:
  pre      = max(0, t_on − 10)           라벨 ≈ 0   (트림 선두 — 리셋 뒤 정지 관측과 가장 닮은 프레임)
  q        = t_on + q·(t_last − t_on)    q ∈ --points
  end      = n − 1                       라벨 1     (시연 끝 장면 — 완료 신호의 실제 조건)
  midstop  = 출발 뒤 2초 창(42프레임)에 팔 변위<0.05 ∧ 베이스<0.05 인 첫 창의 중심 (stage_timing.py 규칙, t02·06·08 에 많다)
예측은 청크 첫 스텝 p_first(= 배포에서 읽는 값)와 p_mean. 지표(단계별·전체):
  MAE_first · 재현율 P(p_first ≥ thr_done | 라벨 ≥ thr_done, {1.0, end}) · 오검출 P(p_first ≥ thr_done | 라벨 < thr_fp, {pre, q<0.9} ∪ midstop)
  midstop 따로 · 단조 비율(0.25 < 0.5 < 0.75 < 0.9 가 에피소드 안에서 성립)
홀드아웃은 분포 안이라 실기의 상한이다. 로봇 무접촉.

사용: CUDA_VISIBLE_DEVICES=<uuid> HF_HUB_OFFLINE=1 uv run --no-sync python scripts/progress_check.py \
        --checkpoint /raid/kiro-ai/outputs/act/exp_all11_tph_s1000/checkpoints/120000/pretrained_model --out /raid/kiro-ai/eval/PROG_tph_s1000_120k.json
     2호기: --data-root <디렉터리>
"""
import argparse, glob, importlib.util, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("eval_offline", Path(__file__).with_name("eval_offline.py"))
_eo = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_eo); tm = _eo.tm
_ssc = importlib.util.spec_from_file_location("stage_start_check", Path(__file__).with_name("stage_start_check.py"))
ssc = importlib.util.module_from_spec(_ssc); _ssc.loader.exec_module(ssc)
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
P_COL = 16
MIDSTOP_WIN = 42


def trained_flags(ckpt: Path):
    for d in (ckpt, *ckpt.resolve().parents[:4]):
        p = d / "multi_manifest.json"
        if p.exists():
            m = json.loads(p.read_text()); e = m[0]
            return {"progress": bool(e.get("progress")), "K": int(e["task_onehot"][1]) if e.get("task_onehot") else None, "entries": m}
    return None


def progress_start_by_task_index(entries, repo_id, root):
    """같은 repo 를 여러 항목으로 나눠 progress_start 를 달리 준 경우(새 task06: task_index 0 → 0.0, 1 → 0.41),
    학습 항목의 에피소드들이 어느 task_index 였는지 parquet 에서 읽어 {task_index: progress_start} 를 만든다.
    홀드아웃 에피소드는 학습 항목에 없으므로 task_index 로 같은 규칙을 적용한다 -- 학습 라벨과 같은 p 가 되게."""
    mine = [e for e in entries if e["repo_id"] == repo_id]
    if len(mine) <= 1 and not any(float(e.get("progress_start", 0) or 0) > 0 for e in mine):
        return {}
    fs = sorted(glob.glob(str(Path(root) / "data" / "*" / "*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "task_index"]) for f in fs]).drop_duplicates("episode_index").set_index("episode_index")["task_index"]
    out = {}
    for e in mine:
        ti = d.reindex(e["episodes"]).dropna().astype(int)
        if len(ti):
            dom = int(ti.mode().iloc[0]); out[dom] = float(e.get("progress_start", 0) or 0)
    return out, d.to_dict()


def midstop_frame(S, A, t_on, t_last):
    for t in range(t_on + MIDSTOP_WIN, t_last - MIDSTOP_WIN, 7):
        w = S[t - MIDSTOP_WIN:t, ARM]
        if np.sqrt(((w[-1] - w[0]) ** 2).sum()) < tm.MOVE_THR and (np.abs(A[t - MIDSTOP_WIN:t, 14:16]) < tm.MOVE_THR).all():
            return t - MIDSTOP_WIN // 2
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest-dir", default="configs/datasets")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--points", type=float, nargs="*", default=[0.0, 0.25, 0.5, 0.75, 0.9, 1.0])
    ap.add_argument("--thr-done", type=float, default=0.95)
    ap.add_argument("--thr-fp", type=float, default=0.8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = Path(args.checkpoint)
    fl = trained_flags(ckpt)
    if not fl or not fl["progress"]:
        raise SystemExit("multi_manifest.json 에 progress=true 가 없다 -- 진행도 칸이 없는 체크포인트")
    cfg, policy, pre, post = _eo.load_policy(str(ckpt), args.device); dev = torch.device(args.device)
    if cfg.output_features["action"].shape[0] != P_COL + 1:
        raise SystemExit(f"action {cfg.output_features['action'].shape[0]}D ≠ 17 -- 진행도 칸이 없다")
    K = fl["K"]
    # ENV 단계 토큰 여부는 **정책 설정**으로 판정한다 (홀드아웃 매니페스트엔 플래그가 없다).
    env_k = tm.policy_has_env_token(cfg)
    if env_k is not None and K is not None and env_k != K:
        raise SystemExit(f"체크포인트 ENV 토큰 {env_k}D ≠ 학습 원핫 K={K} -- 다른 런의 매니페스트 사본이다")
    print(f"체크포인트 {ckpt}  action 17D  K={K}  env_stage_token={env_k or '없음'}  points {args.points}  thr_done {args.thr_done}  thr_fp {args.thr_fp}")

    entries = {}
    for p in sorted(Path(args.manifest_dir).glob("all11_task*_ho_hot.json")):
        e = json.loads(p.read_text())[0]
        if args.data_root: e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
        entries[int(e["task_onehot"][0])] = e

    hdr = "단계 | ep | MAE first/mean | 재현율(라벨≥thr) | 오검출(라벨<fp) | midstop: n, p 중앙, 오검출 | 단조 | end 예측 중앙 | pre 예측 중앙"
    print(hdr); print("-" * len(hdr))
    allrows = {}; tot = {"mae": [], "rec": [], "fp": [], "mono": []}
    for k in sorted(entries):
        e = entries[k]; arrs = ssc.episode_arrays(e["root"])
        ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
        spans = _eo.episode_spans(ds, e.get("episodes"))
        rows = []
        psmap = progress_start_by_task_index(fl["entries"], e["repo_id"], e["root"])
        ps_by_ti, ep_ti = (psmap if psmap else ({}, {}))
        if ps_by_ti:
            print(f"  (progress_start by task_index: {ps_by_ti})")
        for ep, (lo, hi) in spans.items():
            S, A = arrs[ep]; n = len(S)
            t_on, t_last = tm.motion_bounds(S, A)
            if t_on >= n or t_last - t_on < 1:
                continue
            ps = ps_by_ti.get(int(ep_ti.get(ep, -1)), 0.0) if ps_by_ti else 0.0
            frames = {"pre": max(0, t_on - 10), "end": n - 1}
            for q in args.points:
                frames[f"q{q:.2f}"] = int(round(t_on + q * (t_last - t_on)))
            ms = midstop_frame(S, A, t_on, t_last)
            if ms is not None: frames["midstop"] = ms
            for kind, t in frames.items():
                t = min(max(t, 0), n - 1)
                item = ds[lo + t]
                chunk = ssc.predict_first(policy, pre, post, item, K, k, dev, env_k)  # (chunk, 17)
                tk = np.minimum(t + np.arange(chunk.shape[0]), n - 1)
                lab = ps + (1.0 - ps) * np.clip((tk - t_on) / (t_last - t_on), 0, 1)   # 학습 라벨과 같은 식 (progress_start 포함)
                rows.append({"ep": int(ep), "kind": kind, "t": int(t), "progress_start": ps, "label_first": float(lab[0]), "label_mean": float(lab.mean()),
                             "pred_first": float(np.clip(chunk[0, P_COL], -0.5, 1.5)), "pred_mean": float(np.clip(chunk[:, P_COL].mean(), -0.5, 1.5))})
        allrows[f"t{k+1:02d}"] = rows
        if not rows: continue
        pf = np.array([r["pred_first"] for r in rows]); lf = np.array([r["label_first"] for r in rows]); pm = np.array([r["pred_mean"] for r in rows]); lm = np.array([r["label_mean"] for r in rows])
        kinds = np.array([r["kind"] for r in rows])
        mae_f, mae_m = float(np.abs(pf - lf).mean()), float(np.abs(pm - lm).mean())
        pos = lf >= args.thr_done; rec = float((pf[pos] >= args.thr_done).mean()) if pos.any() else float("nan")
        neg = (lf < args.thr_fp); fp = float((pf[neg] >= args.thr_done).mean()) if neg.any() else float("nan")
        msm = kinds == "midstop"; ms_n = int(msm.sum()); ms_med = float(np.median(pf[msm])) if ms_n else float("nan"); ms_fp = float((pf[msm] >= args.thr_done).mean()) if ms_n else float("nan")
        mono = []
        for ep in {r["ep"] for r in rows}:
            seq = [r["pred_first"] for q in (0.25, 0.5, 0.75, 0.9) for r in rows if r["ep"] == ep and r["kind"] == f"q{q:.2f}"]
            if len(seq) == 4: mono.append(all(a < b for a, b in zip(seq, seq[1:])))
        mono_r = float(np.mean(mono)) if mono else float("nan")
        endm = float(np.median(pf[kinds == "end"])); prem = float(np.median(pf[kinds == "pre"]))
        tot["mae"].append(mae_f); tot["rec"].append(rec); tot["fp"].append(fp); tot["mono"].append(mono_r)
        print(f"t{k+1:02d} | {len(spans):3d} | {mae_f:.3f}/{mae_m:.3f} | {rec*100:5.1f}% | {fp*100:5.1f}% | {ms_n:3d}, {ms_med:.2f}, {ms_fp*100:4.0f}% | {mono_r*100:4.0f}% | {endm:.2f} | {prem:.2f}")
    print(f"전체 | MAE 중앙 {np.nanmedian(tot['mae']):.3f} | 재현율 중앙 {np.nanmedian(tot['rec'])*100:.0f}% (최소 {np.nanmin(tot['rec'])*100:.0f}%) | 오검출 중앙 {np.nanmedian(tot['fp'])*100:.1f}% (최대 {np.nanmax(tot['fp'])*100:.1f}%) | 단조 중앙 {np.nanmedian(tot['mono'])*100:.0f}%")
    if args.out:
        Path(args.out).write_text(json.dumps({"checkpoint": str(ckpt), "points": args.points, "thr_done": args.thr_done, "thr_fp": args.thr_fp, "stages": allrows}, indent=1))
        print(f"→ {args.out}")


if __name__ == "__main__":
    main()
