"""사용: uv run --no-sync python scripts/boundary_match.py  (CPU, 모델 없음, /raid 데이터 11개 전부)

단계 경계 일치 -- k 의 끝 자세 집합과 k+1 의 시작 자세 집합이 얼마나 겹치나 (팔 12관절, rad, 전 에피소드).
또 시연의 시작 정지 구간 길이(출발까지)와 끝 정지 여부. 모델 없음, 데이터만."""
import glob, json, sys
import numpy as np, pandas as pd

ROOT = "/raid/kiro-ai/lerobot/kiroaiseoul/"
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
NAMES = {int(json.load(open(p))[0]["task_onehot"][0]): json.load(open(p))[0]["repo_id"].split("/")[1]
         for p in sorted(glob.glob("/home/kiro-ai/NAJY/vla/lerobot_trossen/sim/configs/datasets/all11_task*_ho_hot.json"))}
REAL_HZ = 21.0
MOVE_THR = 0.05  # 시작 자세에서 12관절 L2 로 이 만큼 벗어나면 「출발」
BASE_THR = 0.05  # |x.vel| 또는 |theta.vel| 이 이 만큼이면 베이스 출발

def load(name):
    fs = sorted(glob.glob(ROOT + name + "/data/*/*.parquet"))
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "action"]) for f in fs])
    d = d.sort_values(["episode_index", "frame_index"])
    S = np.stack(d["observation.state"].values).astype(np.float32)
    A = np.stack(d["action"].values).astype(np.float32)
    ep = d["episode_index"].values
    out = {}
    for e in np.unique(ep):
        m = ep == e
        out[int(e)] = (S[m], A[m])
    return out

def nn_med(X, Y, exclude_self=False):
    D = np.sqrt(((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1))
    if exclude_self:
        np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(1)))

stats = {}
for k in sorted(NAMES):
    eps = load(NAMES[k])
    starts = np.stack([s[0, ARM] for s, _ in eps.values()])
    ends = np.stack([s[-1, ARM] for s, _ in eps.values()])
    onset_arm, onset_base, end_idle, n_frames = [], [], [], []
    for s, a in eps.values():
        d = np.sqrt(((s[:, ARM] - s[0, ARM]) ** 2).sum(-1))
        t = np.argmax(d > MOVE_THR) if (d > MOVE_THR).any() else len(d)
        onset_arm.append(t)
        b = (np.abs(a[:, 14]) > BASE_THR) | (np.abs(a[:, 15]) > BASE_THR)
        onset_base.append(int(np.argmax(b)) if b.any() else -1)
        last = s[-min(21, len(s)):, ARM]
        end_idle.append(float(np.sqrt(((last[-1] - last[0]) ** 2).sum())))
        n_frames.append(len(s))
    stats[k] = dict(starts=starts, ends=ends, onset_arm=np.array(onset_arm), onset_base=np.array(onset_base),
                    end_idle=np.array(end_idle), n=len(eps), frames=np.array(n_frames))

print("단계 | ep | 길이 중앙(초@21Hz) | 팔 출발까지 중앙(초) [p10,p90] | 베이스 출발까지 중앙(초) | 시작 자세 서로 NN 중앙 | 끝 자세 서로 NN 중앙 | 끝 1초 팔 이동 중앙")
for k in sorted(stats):
    s = stats[k]
    ob = s["onset_base"][s["onset_base"] >= 0]
    print(f"t{k+1:02d} {NAMES[k][:28]:28s} | {s['n']:3d} | {np.median(s['frames'])/REAL_HZ:5.1f} | "
          f"{np.median(s['onset_arm'])/REAL_HZ:4.1f} [{np.percentile(s['onset_arm'],10)/REAL_HZ:.1f},{np.percentile(s['onset_arm'],90)/REAL_HZ:.1f}] | "
          f"{(np.median(ob)/REAL_HZ if len(ob) else float('nan')):4.1f} ({len(ob)}/{s['n']} ep) | "
          f"{nn_med(s['starts'], s['starts'], True):.3f} | {nn_med(s['ends'], s['ends'], True):.3f} | {np.median(s['end_idle']):.3f}")

print("\n경계 | k+1 시작 → k 끝 집합 NN 중앙 (vs k+1 시작끼리) | k 끝 → k+1 시작 집합 NN 중앙 (vs k 끝끼리) | 판정")
for k in sorted(stats)[:-1]:
    a, b = stats[k], stats[k + 1]
    s_within = nn_med(b["starts"], b["starts"], True)
    e_within = nn_med(a["ends"], a["ends"], True)
    s2e = nn_med(b["starts"], a["ends"])
    e2s = nn_med(a["ends"], b["starts"])
    verdict = "겹침" if s2e <= 1.5 * s_within else ("부분" if s2e <= 3 * s_within else "분리")
    print(f"t{k+1:02d}→t{k+2:02d} | {s2e:.3f} (내부 {s_within:.3f}, ×{s2e/max(s_within,1e-6):.1f}) | {e2s:.3f} (내부 {e_within:.3f}, ×{e2s/max(e_within,1e-6):.1f}) | {verdict}")
