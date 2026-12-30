"""경계 리셋 목표 지정 -- 단계 k+1 의 실존 시작 자세 중, 밀집 영역에 있고 k 의 끝 자세 분포에서 가장 가까운 것.
봉우리(2-군집)별 대표 자세도 같이 보여 어느 봉우리를 고른 것인지 알 수 있게 한다. 팔 12관절(rad), 그리퍼·베이스 제외."""
import glob, json
import numpy as np, pandas as pd

ROOT = "/raid/kiro-ai/lerobot/kiroaiseoul/"
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
JN = ["L0", "L1", "L2", "L3", "L4", "L5", "R0", "R1", "R2", "R3", "R4", "R5"]
NAMES = {int(json.load(open(p))[0]["task_onehot"][0]): json.load(open(p))[0]["repo_id"].split("/")[1]
         for p in sorted(glob.glob("/home/kiro-ai/NAJY/vla/lerobot_trossen/sim/configs/datasets/all11_task*_ho_hot.json"))}
DENSE_R, DENSE_N = 0.3, 5
# 한 repo 에 두 행동이 섞인 데이터셋은 전체 과제(task_index)만 — export_chain_params.py 와 같은 표
STAGE_TASK_INDEX = {"task06_task06-2_pickup_beaker_and_move_to_refrigerator_14D_new_2": 0}

def ends(name):
    fs = sorted(glob.glob(ROOT + name + "/data/*/*.parquet"))
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "observation.state", "task_index"]) for f in fs]).sort_values(["episode_index", "frame_index"])
    want = STAGE_TASK_INDEX.get(name)
    if want is not None:
        d = d[d["task_index"] == want]
    f, l = d.groupby("episode_index").head(1), d.groupby("episode_index").tail(1)
    return (np.stack(f["observation.state"].values)[:, ARM].astype(np.float64), f["episode_index"].values,
            np.stack(l["observation.state"].values)[:, ARM].astype(np.float64))

def kmeans2(X, it=50, seed=0):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), 2, replace=False)]
    for _ in range(it):
        a = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.stack([X[a == i].mean(0) if (a == i).any() else C[i] for i in range(2)])
    return a, C

def medoid(X):
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); return int(D.sum(1).argmin())

def deg(v): return " ".join(f"{JN[j]}{np.degrees(v[j]):+4.0f}" for j in range(12))

S, SE, E = {}, {}, {}
for k in NAMES: S[k], SE[k], E[k] = ends(NAMES[k])

print("=== 단계별 시작 자세의 봉우리 (2-군집, 각 군집의 메도이드 = 실존 자세, deg) ===")
modes = {}
for k in sorted(S):
    a, C = kmeans2(S[k]); modes[k] = []
    for i in range(2):
        X = S[k][a == i]
        if len(X) == 0: continue
        m = medoid(X); modes[k].append((len(X), X[m]))
        print(f"t{k+1:02d} 봉우리{i+1} ({len(X):3d}ep, ep{SE[k][a==i][m]:3d}) | {deg(X[m])}")
    diff = np.abs(np.degrees(C[0] - C[1])); top = np.argsort(-diff)[:3]
    print(f"      두 봉우리의 차이: " + ", ".join(f"{JN[j]} {diff[j]:.0f}°" for j in top))

print("\n=== 경계별 지정 후보: k+1 실존 시작 자세 중 밀집(이웃≥5 @0.3) 이고 k 끝 자세 분포(전 ep)까지 평균 거리가 가장 작은 것 ===")
print("경계 | k 끝 자세 퍼짐(끝끼리 NN 중앙) | 지정 자세(ep, 이웃 수, 봉우리) | k 끝→지정: 평균 거리 / 중앙 끝에서 거리 / 관절별 최대 | 가장 큰 관절 이동 3개 | 다른 봉우리 최선은")
out = {}
for k in sorted(S)[:-1]:
    X = S[k + 1]; Ek = E[k]
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
    nb = (D < DENSE_R).sum(1)
    dense = nb >= DENSE_N
    if dense.sum() < 3: dense = nb >= max(1, np.percentile(nb, 75))
    a, _ = kmeans2(X)
    DE = np.sqrt(((Ek[:, None] - X[None]) ** 2).sum(-1))          # (n_end, n_start)
    mean_d = DE.mean(0); med_end = np.median(Ek, 0)
    cand = np.where(dense)[0]
    best = cand[np.argmin(mean_d[cand])]
    other = [i for i in cand if a[i] != a[best]]
    ob = other[np.argmin(mean_d[other])] if other else None
    dj = X[best] - med_end; top = np.argsort(-np.abs(dj))[:3]
    enn = np.sqrt(((Ek[:, None] - Ek[None]) ** 2).sum(-1)); np.fill_diagonal(enn, np.inf)
    print(f"t{k+1:02d}→t{k+2:02d} | {np.median(enn.min(1)):.3f} | ep{SE[k+1][best]:3d}, 이웃 {nb[best]:3d}, 봉우리{a[best]+1} | "
          f"{mean_d[best]:.3f} / {np.linalg.norm(dj):.3f} / {np.degrees(np.abs(dj).max()):.0f}° | "
          + ", ".join(f"{JN[j]} {np.degrees(dj[j]):+.0f}°" for j in top)
          + (f" | ep{SE[k+1][ob]} 평균 {mean_d[ob]:.3f} (이웃 {nb[ob]})" if ob is not None else " | (없음)"))
    out[f"t{k+2:02d}"] = {"from_stage": f"t{k+1:02d}", "episode": int(SE[k + 1][best]), "neighbors": int(nb[best]),
                          "pose_rad_arm12": [float(x) for x in X[best]], "mean_dist_from_prev_end": float(mean_d[best]),
                          "max_joint_delta_deg_from_median_prev_end": float(np.degrees(np.abs(dj).max()))}
print("\n=== 지정 자세 (deg) ===")
for k in sorted(out): print(f"{k} (ep{out[k]['episode']}) | {deg(np.array(out[k]['pose_rad_arm12']))}")
json.dump(out, open("configs/reset_poses_candidate.json", "w"), indent=1)
