"""t03(제자리 회전) 첫 프레임 회전 방향 분석 — 큐 J11 (multi_server_setup 「루프 큐 추가」 10-08 17:20 UTC).

전 모델이 t03 첫 프레임에서 베이스 θ 부호를 25~38% 만 맞힌다(§94.33·§94.34). 세 질문:
  ① 시연의 베이스 출발 틱 — `motion_onsets` 의 베이스 출발이 중앙 2~4틱이라는데, 그게 잡음(한두 틱 튐)인지 실제로 바로 도는지.
     에피소드마다 θ 명령(action[15])이 |θ| ≥ THR 를 **처음 넘는 틱**과 **SUSTAIN(10)틱 연속 넘기 시작하는 틱**, 그리고 동작 전체 θ 부호.
  ② 첫 프레임에서 θ 부호를 맞힌 ep 와 틀린 ep 의 cam_high 가 다른가 — 프레임 0 cam_high 를 32×24 회색으로 줄여
     (a) 두 묶음 사이 평균 거리 vs 묶음 안 평균 거리, (b) 각 ep 의 최근접 이웃이 같은 묶음인 비율, (c) 육안용 격자 PNG.
  ③ 시작 뒤 0·10·20·30 프레임에서 예측 θ(앞 30스텝 평균) 부호가 시연 동작 θ 부호와 맞는가 — 출발 지연 문제인지 방향 문제인지.

사용: HF_HUB_OFFLINE=1 python scripts/t03_turn_check.py --checkpoint <pretrained_model> [--checkpoint …] --data-root <DR>/kiroaiseoul --out <dir>
"""
import argparse, importlib.util, json, warnings
from pathlib import Path
import numpy as np, torch

warnings.filterwarnings("ignore")
_spec = importlib.util.spec_from_file_location("stage_start_check", Path(__file__).with_name("stage_start_check.py"))
ssc = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(ssc)
_eo, tm = ssc._eo, ssc.tm
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

STAGE = 2            # t03, 0-based
THETA = 15           # action[15] = θ 명령
THR = 0.02           # θ 명령 「움직임」 문턱 (stage_start_check 의 부호 판정과 같은 값)
SUSTAIN = 10
OFFSETS = (0, 10, 20, 30)
CAM = "observation.images.cam_high"


def small_gray(img):
    """(3,H,W) float [0,1] → 24×32 회색 벡터."""
    x = img.float().mean(0, keepdim=True).unsqueeze(0)
    return torch.nn.functional.interpolate(x, size=(24, 32), mode="area")[0, 0].numpy().ravel()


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

    e = json.loads((Path(args.manifest_dir) / "all11_task03_ho_hot.json").read_text())[0]
    if args.data_root:
        e["root"] = str(Path(args.data_root) / e["repo_id"].split("/")[1])
    arrs = ssc.episode_arrays(e["root"])
    ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
    spans = _eo.episode_spans(ds, e.get("episodes"))
    eps = [int(x) for x in spans]

    # ① 시연 베이스 출발
    demo = {}
    for ep in eps:
        S, A = arrs[ep]; th = A[:, THETA]
        over = np.abs(th) >= THR
        first = int(np.argmax(over)) if over.any() else -1
        run = np.convolve(over.astype(int), np.ones(SUSTAIN, int), "valid")
        sus = int(np.argmax(run == SUSTAIN)) if (run == SUSTAIN).any() else -1
        t_arm, t_base = ssc.onset(S, A)
        seg = th[sus:sus + 60] if sus >= 0 else th
        demo[ep] = dict(first_over=first, sustained=sus, onset_base=int(t_base), sign=int(np.sign(seg.mean())),
                        theta_first5=[round(float(v), 3) for v in th[:5]], theta_total=float(th.sum()))
    fo = np.array([d["first_over"] for d in demo.values()]); su = np.array([d["sustained"] for d in demo.values()])
    signs = np.array([d["sign"] for d in demo.values()])
    print(f"① 시연 t03 {len(eps)} ep — θ 첫 |θ|≥{THR} 틱 중앙 {np.median(fo):.0f} (p10 {np.percentile(fo,10):.0f}, p90 {np.percentile(fo,90):.0f}) · "
          f"{SUSTAIN}틱 연속 시작 중앙 {np.median(su):.0f} (p10 {np.percentile(su,10):.0f}, p90 {np.percentile(su,90):.0f}) · "
          f"동작 θ 부호 −: {int((signs<0).sum())} / +: {int((signs>0).sum())}")

    # ② 프레임 0 cam_high
    feats = {ep: small_gray(ds[spans[ep][0]][CAM]) for ep in eps}
    res = dict(demo=demo, models={})
    for ck in args.checkpoint:
        ck = Path(ck); K = ssc._trained_K(ck)
        cfg, policy, pre, post = _eo.load_policy(str(ck), args.device); dev = torch.device(args.device)
        env_k = tm.policy_has_env_token(cfg)
        rows = {}
        for ep in eps:
            lo, hi = spans[ep]; r = {}
            for off in OFFSETS:
                if off >= hi - lo:
                    continue
                item = ds[lo + off]
                assert int(item["episode_index"]) == ep and int(item["frame_index"]) == off
                p = ssc.predict_first(policy, pre, post, item, K, STAGE, dev, env_k)
                th = float(p[:30, THETA].mean())
                r[off] = dict(theta=th, ok=bool(np.sign(th) == demo[ep]["sign"] and abs(th) > THR))
            rows[ep] = r
        ok0 = [ep for ep in eps if rows[ep][0]["ok"]]; bad0 = [ep for ep in eps if not rows[ep][0]["ok"]]
        # ② 묶음 거리
        def mean_d(a, b):
            ds_ = [np.linalg.norm(feats[i] - feats[j]) for i in a for j in b if i != j]
            return float(np.mean(ds_)) if ds_ else float("nan")
        within = np.nanmean([mean_d(ok0, ok0), mean_d(bad0, bad0)]); between = mean_d(ok0, bad0)
        nn_same = []
        for ep in eps:
            others = [x for x in eps if x != ep]
            nn = min(others, key=lambda x: np.linalg.norm(feats[ep] - feats[x]))
            nn_same.append((ep in ok0) == (nn in ok0))
        name = ck.parent.parent.parent.name if ck.name == "pretrained_model" else ck.name
        line = " · ".join(f"+{o}: {np.mean([rows[ep][o]['ok'] for ep in eps if o in rows[ep]])*100:.0f}%" for o in OFFSETS)
        print(f"③ {name} (chunk {cfg.chunk_size}) θ 부호 일치 {line}")
        print(f"② {name} 프레임0 맞힘 {len(ok0)} / 틀림 {len(bad0)} — cam_high 거리 묶음 안 {within:.2f} vs 사이 {between:.2f} · 최근접이 같은 묶음 {np.mean(nn_same)*100:.0f}%")
        res["models"][name] = dict(chunk=int(cfg.chunk_size), rows={str(k): v for k, v in rows.items()}, ok0=ok0, bad0=bad0,
                                   cam_within=within, cam_between=between, nn_same=float(np.mean(nn_same)))
        # ② 육안 격자 (맞힘 위 줄 / 틀림 아래 줄)
        try:
            from PIL import Image
            def tile(ep):
                im = (ds[spans[ep][0]][CAM].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8)
                return Image.fromarray(im).resize((160, 120))
            W = max(len(ok0), len(bad0), 1)
            g = Image.new("RGB", (160 * W, 240), (255, 255, 255))
            for i, ep in enumerate(ok0): g.paste(tile(ep), (160 * i, 0))
            for i, ep in enumerate(bad0): g.paste(tile(ep), (160 * i, 120))
            g.save(out / f"t03_frame0_grid_{name}.png")
        except Exception as ex:  # 격자는 보조 — 실패해도 숫자는 남긴다
            print("격자 생략:", ex)
    (out / "t03_turn_check.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
