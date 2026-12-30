#!/usr/bin/env python3
"""정지 시작 프레임에서 「기다렸다 출발」 을 한 청크 안에 담나 — 청크 길이별 출발 측정 (sim §94.31·§94.32).

시연은 시작 뒤 약 2 s(21 Hz 에서 40~56틱) 정지했다가 출발한다. 청크가 그 기다림보다 짧으면 시작 프레임의 정답이
「청크 내내 기다림」 이고, 실행해도 장면이 안 바뀌어 정지점에 갇힌다. 그래서 출발 판정은 첫 30스텝이 아니라
**청크 끝까지** 본다. 홀드아웃 에피소드의 **첫 프레임**(시연이 아직 서 있는 프레임) 하나씩:

  예측 팔 변위   |pred[h-1, 팔12] - s0|          (h = 30, 청크가 100 이상이면 100, 150 이상이면 150)
  시연 팔 변위   |S[h-1, 팔12] - S[0, 팔12]|     (시연이 실제로 프레임 0 에서 h 프레임 동안 간 거리 — 기다림 포함)
  베이스         예측 x·θ 명령 평균(청크 앞 h) vs 시연 action 평균(프레임 0..h-1)

단계별 한 줄: 「청크 끝 변위 / 시연 같은 지평 변위」 중앙과, 그 비가 0.5 미만인(= 청크 끝까지 가도 시연의 절반도
못 간) 에피소드 비율. 청크 30 모델은 h=30 만 나온다 — 시연도 그 지평에선 거의 0 이라 비는 뜻이 없고, 절대값만 본다.

`--anchor trim` 이면 프레임 0 대신 t* = max(0, t_on − TRIM_LEAD) 를 쓴다 — `trim_idle` 레시피는 프레임 0 을 학습하지 않으므로
그 레시피의 적합도는 t* 에서 잰다(codex 10/08). 프레임 0 측정은 그 레시피에선 「분포 밖 시작에서도 출발하나」 로만 읽는다.

사용: uv run --no-sync python scripts/start_chunk_check.py --checkpoint <pretrained_model> [--stages 4,5,8] [--anchor first|trim] [--out x.json]
원핫·ENV·언어 처리와 프레임 고르기는 stage_start_check 와 같은 함수를 쓴다. 로봇 무접촉.
"""
import argparse, importlib.util, json, sys
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ssc", HERE / "stage_start_check.py")
ssc = importlib.util.module_from_spec(spec); spec.loader.exec_module(ssc)
_eo, tm = ssc._eo, ssc.tm
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ARM, BASE = ssc.ARM, ssc.BASE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest-dir", default=str(HERE.parent / "configs/datasets"))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--stages", default=None, help="1-based 쉼표 목록 (기본 전부)")
    ap.add_argument("--anchor", choices=("first", "trim"), default="first", help="first = 프레임 0, trim = max(0, t_on − TRIM_LEAD)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ik-exec", type=int, default=60, help="rel_eef: IK 유지(로봇 어댑터 기준)를 실행 스텝 몇 개 안에서 세나 (실기 exec 60)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ckpt = Path(a.checkpoint); K = ssc._trained_K(ckpt)
    # rel_eef·state_free 체크포인트를 받는다 -- 예측 청크를 rel_chunk_to_joint 로 관절로 되돌려 잰다
    cfg, pol, pre, post = _eo.load_policy(str(ckpt), a.device, allow_rel_eef=True); dev = torch.device(a.device)
    space, sfree = tm.checkpoint_action_space(ckpt, cfg, allow_rel_eef=True)
    if _eo.policy_has_lang(cfg, pre) is not None:
        raise SystemExit("언어 조건 모델은 이 도구가 다루지 않는다 (stage_start_check 를 써라)")
    env_k = tm.policy_has_env_token(cfg); CH = int(cfg.chunk_size)
    # state_free 면 정책에 state feature 가 없다 -- 배치에는 원핫 붙인 state 를 그대로 넣는다(값은 안 읽힌다, ENV 토큰 모양 참조용)
    sd = None if sfree else int(cfg.input_features["observation.state"].shape[0])
    hs = [30] + ([100] if CH >= 100 else []) + ([150] if CH >= 150 else [])
    want = None if a.stages is None else {int(s) - 1 for s in a.stages.split(",")}
    entries = {}
    for p in sorted(Path(a.manifest_dir).glob("all11_task*_ho_hot.json")):
        e = json.loads(p.read_text())[0]
        if a.data_root: e["root"] = str(Path(a.data_root) / e["repo_id"].split("/")[1])
        k = int(e["task_onehot"][0])
        if want is None or k in want: entries[k] = e
    print(f"체크포인트 {ckpt}  K={K}  ENV={env_k}  chunk {CH}  state {sd}D  지평 {hs}  기준 프레임 {a.anchor}"
          + (f"  action_space={space} (관절로 되돌려 잰다)" if space != "joint" else "") + ("  state_free" if sfree else ""))
    ik_err = [0.0, 0.0]
    print("단계 | ep | 시연 출발 틱 중앙 | " + " | ".join(f"h{h}: 예측 팔 / 시연 팔 (비 중앙, 비<0.5 비율) · 베이스 θ 예측/시연" for h in hs))
    out = {"checkpoint": str(ckpt), "chunk": CH, "horizons": hs, "anchor": a.anchor, "stages": {}}
    for k in sorted(entries):
        e = entries[k]; arrs = ssc.episode_arrays(e["root"])
        ds = LeRobotDataset(e["repo_id"], root=e.get("root"), episodes=e.get("episodes"))
        rows = []
        for ep, (lo, hi) in _eo.episode_spans(ds, e.get("episodes")).items():
            S, A = arrs[ep]; t_arm, t_base = ssc.onset(S, A)
            t0 = 0 if a.anchor == "first" else max(0, tm.motion_bounds(S, A, tm.MOVE_THR)[0] - tm.TRIM_LEAD)
            item = ds[lo + t0]
            assert int(item["episode_index"]) == ep and int(item["frame_index"]) == t0, (int(item["episode_index"]), ep, int(item["frame_index"]), t0)
            S, A = S[t0:], A[t0:]; t_arm, t_base = max(0, t_arm - t0), max(0, t_base - t0); s0 = S[0]
            st = tm.apply_base_state(item["observation.state"], "zero")
            if K is not None:
                st = tm.apply_task_onehot(st, (k, K))
            elif sd == 14:
                st = st[:14]
            assert sd is None or st.shape[0] == sd, (st.shape, sd)
            b = {c: item[c].unsqueeze(0).to(dev) for c in item if c.startswith("observation.images")}
            b["observation.state"] = st.unsqueeze(0).to(dev)
            tm.apply_env_stage_token(b, k, env_k)
            with torch.no_grad():
                pred = post(_eo.chunk_with_noise(pol, pre(b), None))[0].float().cpu().numpy()
            if space == "rel_eef":
                # 참조 = 그 프레임의 녹화 관절 (원핫 전) -- 학습의 q0 와 같은 자리
                hold = {}
                pred, e_p, e_r = tm.rel_chunk_to_joint(pred[:, :16], item["observation.state"].numpy(), return_err=True, hold_from=hold)
                ik_err[0], ik_err[1] = max(ik_err[0], e_p), max(ik_err[1], e_r)
            r = dict(ep=int(ep), t0=int(t0), t_arm=int(t_arm), t_base=int(t_base))
            if space == "rel_eef":
                r["ik_hold_left"], r["ik_hold_right"] = hold["left"], hold["right"]
            for h in hs:
                j = min(h, len(S)) - 1
                r[f"p{h}"] = float(np.linalg.norm(pred[h - 1, ARM] - s0[ARM]))
                r[f"d{h}"] = float(np.linalg.norm(S[j, ARM] - s0[ARM]))
                r[f"pth{h}"] = float(pred[:h, BASE[1]].mean()); r[f"dth{h}"] = float(A[:j + 1, BASE[1]].mean())
                r[f"px{h}"] = float(pred[:h, BASE[0]].mean()); r[f"dx{h}"] = float(A[:j + 1, BASE[0]].mean())
            rows.append(r)
        md = lambda key: float(np.median([x[key] for x in rows]))
        parts = []
        for h in hs:
            rat = np.array([x[f"p{h}"] / (x[f"d{h}"] + 1e-9) for x in rows])
            ok = np.array([x[f"d{h}"] > 0.1 for x in rows])  # 시연이 그 지평 안에 팔을 거의 안 움직이면 비를 안 센다
            rs = f"{np.median(rat[ok]):.2f}, {100 * np.mean(rat[ok] < 0.5):.0f}%" if ok.any() else "  -  "
            parts.append(f"{md(f'p{h}'):.2f} / {md(f'd{h}'):.2f} ({rs}) · θ {md(f'pth{h}'):+.2f}/{md(f'dth{h}'):+.2f}")
        print(f"t{k + 1:02d} | {len(rows):3d} | {md('t_arm'):4.0f} | " + " | ".join(parts), flush=True)
        out["stages"][f"t{k + 1:02d}"] = rows
    if space == "rel_eef":
        print(f"rel_eef → 관절 IK 잔차 최대 위치 {ik_err[0] * 1000:.2f} mm · 회전 {np.degrees(ik_err[1]):.3f}°")
        out["ik_err_max"] = {"pos_m": ik_err[0], "rot_rad": ik_err[1]}
        # 실기 어댑터는 실행 스텝(n_action_steps)만 IK 로 풀고 첫 실패 스텝부터 그 팔·그리퍼를 청크 끝까지 멈춘다
        cnt = {t: sum(0 <= x[f"ik_hold_{s}"] < a.ik_exec for x in rows_ for s in ("left", "right")) for t, rows_ in out["stages"].items()}
        tot = sum(2 * len(v) for v in out["stages"].values())
        print(f"rel_eef → IK 유지(실행 {a.ik_exec} 스텝 안, 팔-청크) {sum(cnt.values())}/{tot} · "
              + " ".join(f"{t}:{c}" for t, c in cnt.items() if c))
        out["ik_hold"] = {"exec": a.ik_exec, "count": int(sum(cnt.values())), "total": tot, "by_stage": cnt}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1)); print(f"→ {a.out}")


if __name__ == "__main__":
    main()
