"""t11(선반에 비커 놓기) 첫 프레임 출발 분석 — 큐 J13 (multi_server_setup 「넷 한 표 받음 · 다음 큐」 10-08 23:15 UTC).

청크 100 60K 넷 모두 t11 h100 비가 0.34~0.58 로 문턱 근처다. J11(t03)과 같은 틀로 세 질문:
  ① 시연 t11 의 팔 출발 틱 — `motion_onsets` 팔 출발(첫 자세 대비 12관절 L2 > 0.05)과, 틱 간 팔 속도가 SUSTAIN(10)틱 연속
     V_THR 를 넘기 시작하는 틱. 그리고 0→99 팔 변위(|S[99]−S[0]|, 팔 12)의 에피소드 분산(중앙·p10·p90·CV).
  ② 첫 프레임 뒤 +0·+30·+60 에서 h100 비(|pred[99]−S[t]| / |S[t+99]−S[t]|, 팔 12)가 오르나 — 오르면 출발 지연, 안 오르면
     끝 자세(목표) 분산·방향 문제. 같은 프레임의 cos(pred, gt) 도 같이(방향).
  ③ 프레임 0 에서 h100 비 ≥0.5 인 ep(맞힘)와 아닌 ep(틀림)의 cam_high 가 다른가 — 24×32 회색 거리(묶음 안 vs 사이), 최근접이
     같은 묶음 비율, 육안 격자 PNG. 그리고 두 묶음의 시연 0→99 변위·팔 출발 틱 중앙(「시연 자체가 다른가」).

사용: HF_HUB_OFFLINE=1 python scripts/t11_start_check.py --checkpoint <pretrained_model> [--checkpoint …] --data-root <DR>/kiroaiseoul --out <dir>
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, torch

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("stage_start_check", Path(__file__).with_name("stage_start_check.py"))
ssc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ssc)
_eo, tm = ssc._eo, ssc.tm
_spec2 = importlib.util.spec_from_file_location("t03_turn_check", Path(__file__).with_name("t03_turn_check.py"))
t03 = importlib.util.module_from_spec(_spec2); _spec2.loader.exec_module(t03)
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

STAGE = 10           # t11, 0-based
ARM = ssc.ARM
H = 100
OFFSETS = (0, 30, 60)
V_THR = 0.005        # rad/틱, 팔 12 L2 속도
SUSTAIN = 10
CAM = "observation.images.cam_high"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="append", required=True)
    ap.add_argument("--manifest-dir", default="configs/datasets")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    e = json.loads((Path(args.manifest_dir) / f"all11_task{STAGE + 1:02d}_ho_hot.json").read_text())[0]
    if args.data_root:
        e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
    arrs = ssc.episode_arrays(e["root"])
    ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
    spans = _eo.episode_spans(ds, e.get("episodes"))
    eps = [int(x) for x in spans]

    # ① 시연
    demo = {}
    for ep in eps:
        S, A = arrs[ep]
        t_arm, _ = ssc.onset(S, A)
        v = np.linalg.norm(np.diff(S[:, ARM], axis=0), axis=1)
        run = np.convolve((v > V_THR).astype(int), np.ones(SUSTAIN, int), "valid")
        sus = int(np.argmax(run == SUSTAIN)) if (run == SUSTAIN).any() else -1
        d99 = float(np.linalg.norm(S[min(H - 1, len(S) - 1), ARM] - S[0, ARM]))
        demo[ep] = dict(onset_arm=int(t_arm), sustained=sus, disp0_99=d99, length=len(S))
    on = np.array([d["onset_arm"] for d in demo.values()]); su = np.array([d["sustained"] for d in demo.values()])
    dd = np.array([d["disp0_99"] for d in demo.values()])
    print(f"① 시연 t11 {len(eps)} ep — 팔 출발(motion_onsets) 중앙 {np.median(on):.0f} (p10 {np.percentile(on,10):.0f}, p90 {np.percentile(on,90):.0f}) · "
          f"속도 {SUSTAIN}틱 연속 시작 중앙 {np.median(su):.0f} (p10 {np.percentile(su,10):.0f}, p90 {np.percentile(su,90):.0f}) · "
          f"0→99 팔 변위 중앙 {np.median(dd):.2f} (p10 {np.percentile(dd,10):.2f}, p90 {np.percentile(dd,90):.2f}, CV {dd.std()/dd.mean():.2f})")

    feats = {ep: t03.small_gray(ds[spans[ep][0]][CAM]) for ep in eps}
    res = dict(demo=demo, models={})
    for ck in args.checkpoint:
        ck = Path(ck); K = ssc._trained_K(ck)
        cfg, policy, pre, post = _eo.load_policy(str(ck), args.device); dev = torch.device(args.device)
        env_k = tm.policy_has_env_token(cfg)
        assert cfg.chunk_size >= H, f"chunk {cfg.chunk_size} < {H}"
        rows = {}
        for ep in eps:
            lo, hi = spans[ep]; S, A = arrs[ep]; r = {}
            for off in OFFSETS:
                if off + H > hi - lo:
                    continue
                item = ds[lo + off]
                assert int(item["episode_index"]) == ep and int(item["frame_index"]) == off
                p = ssc.predict_first(policy, pre, post, item, K, STAGE, dev, env_k)
                pd = p[H - 1, ARM] - S[off, ARM]; gd = S[off + H - 1, ARM] - S[off, ARM]
                r[off] = dict(ratio=float(np.linalg.norm(pd) / (np.linalg.norm(gd) + 1e-9)),
                              cos=float(pd @ gd / (np.linalg.norm(pd) * np.linalg.norm(gd) + 1e-9)), gt=float(np.linalg.norm(gd)))
            rows[ep] = r
        ok0 = [ep for ep in eps if rows[ep][0]["ratio"] >= 0.5]; bad0 = [ep for ep in eps if rows[ep][0]["ratio"] < 0.5]
        name = ck.parent.parent.parent.name if ck.name == "pretrained_model" else ck.name
        line = " · ".join(f"+{o}: 비 {np.median([rows[ep][o]['ratio'] for ep in eps if o in rows[ep]]):.2f}"
                          f" (≥0.5 {np.mean([rows[ep][o]['ratio'] >= 0.5 for ep in eps if o in rows[ep]])*100:.0f}%,"
                          f" cos {np.median([rows[ep][o]['cos'] for ep in eps if o in rows[ep]]):+.2f})" for o in OFFSETS)
        print(f"② {name}: {line}")
        def mean_d(a, b):
            v = [np.linalg.norm(feats[i] - feats[j]) for i in a for j in b if i != j]
            return float(np.mean(v)) if v else float("nan")
        within = np.nanmean([mean_d(ok0, ok0), mean_d(bad0, bad0)]); between = mean_d(ok0, bad0)
        nn_same = np.mean([(ep in ok0) == (min([x for x in eps if x != ep], key=lambda x: np.linalg.norm(feats[ep] - feats[x])) in ok0) for ep in eps])
        g = lambda grp, k: float(np.median([demo[ep][k] for ep in grp])) if grp else float("nan")
        print(f"③ {name}: 프레임0 맞힘 {len(ok0)} / 틀림 {len(bad0)} — cam_high 묶음 안 {within:.2f} vs 사이 {between:.2f} · 최근접 같은 묶음 {nn_same*100:.0f}% · "
              f"시연 0→99 변위 맞힘 {g(ok0,'disp0_99'):.2f} vs 틀림 {g(bad0,'disp0_99'):.2f} · 팔 출발 틱 맞힘 {g(ok0,'onset_arm'):.0f} vs 틀림 {g(bad0,'onset_arm'):.0f}")
        res["models"][name] = dict(rows={str(k): v for k, v in rows.items()}, ok0=ok0, bad0=bad0, cam_within=within, cam_between=between,
                                   nn_same=float(nn_same))
        try:
            from PIL import Image
            def tile(ep):
                im = (ds[spans[ep][0]][CAM].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                return Image.fromarray(im).resize((160, 120))
            W = max(len(ok0), len(bad0), 1); gimg = Image.new("RGB", (160 * W, 240), (255, 255, 255))
            for i, ep in enumerate(ok0): gimg.paste(tile(ep), (160 * i, 0))
            for i, ep in enumerate(bad0): gimg.paste(tile(ep), (160 * i, 120))
            gimg.save(out / f"t11_frame0_grid_{name}.png")
        except Exception as ex:
            print("격자 생략:", ex)
    (out / "t11_start_check.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
