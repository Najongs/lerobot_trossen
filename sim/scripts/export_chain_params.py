"""체인 러너용 단계 파라미터 내보내기 -- lerobot_trossen `configs/chain/stage_params.json` 의 원본.

단계마다: 시연 길이 p10/p50/p90(초, 21 Hz 환산) · 리셋 목표 시작 자세(실존·밀집 시연 첫 프레임, 팔 12관절 rad) ·
끝 자세 집합(M1 폴백 NN 용, 메도이드 N개) · 끝 자세 NN 허용값 ·
단계 kind(move/manip)와 러너의 거짓 완료 대책용 누적량 — 베이스 |∫x|·|∫θ|(10/07) 와 팔 12관절 누적 이동량(10/08).
데이터만 쓴다(모델 없음, CPU 수 초).

시작 자세 규칙 (§92): ① 실존·밀집(이웃≥5 @0.3 rad) ② 모델이 출발하는 봉우리 ③ 앞 단계 끝에서 전이 최소.
`reset_designate.py` 가 ①③ 으로 고른 `configs/reset_poses_candidate.json` 을 기본으로 하고, 출발 지도(§92.2)로 뒤집은 것은
아래 OVERRIDE 에 「왜」 와 함께 적는다. t01 은 앞 단계가 없어 후보 파일에 없다 → 큰 봉우리의 밀집 메도이드.

사용: uv run --no-sync python scripts/export_chain_params.py [--out configs/chain/stage_params.json] [--n-end 20]
"""
import argparse, glob, json, subprocess
from datetime import date
from pathlib import Path

import numpy as np, pandas as pd

ROOT = "/raid/kiro-ai/lerobot/kiroaiseoul/"
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
ARM_NAMES = [f"left_joint_{j}" for j in range(6)] + [f"right_joint_{j}" for j in range(6)]
REAL_HZ = 21.0
MOVE_THR = 0.05
DENSE_R, DENSE_N = 0.3, 5
MANIFEST_GLOB = "configs/datasets/all11_task*_ho_hot.json"
# 한 repo 에 두 행동이 섞인 데이터셋: 단계의 시작 자세·길이는 전체 과제(task_index) 에피소드만으로 잰다.
# task06 새 데이터셋: task_index 0 = 전체(잡기→이동, 141ep), 1 = 「Move to the front of the fridge」(팔 정지·베이스만, 96ep).
STAGE_TASK_INDEX = {"task06_task06-2_pickup_beaker_and_move_to_refrigerator_14D_new_2": 0}

# 출발 지도(§92.2)로 reset_designate 의 선택을 뒤집은 단계. 값은 「어느 봉우리를 쓰나」 를 정하는 기준 에피소드.
OVERRIDE = {
    "t05": {"mode_of_episode": 40, "why": "§92.2: 중립 봉우리(28ep)는 M1·M2 출발 0%/0%, 작업 자세 봉우리(46ep, 메도이드 ep40)는 75%/42%. 전이 비용은 1.22 vs 1.12 로 거의 같음"},
}


def load_eps(name):
    fs = sorted(glob.glob(ROOT + name + "/data/*/*.parquet"))
    cols = ["episode_index", "frame_index", "observation.state", "action", "task_index"]
    d = pd.concat([pd.read_parquet(f, columns=cols) for f in fs])
    d = d.sort_values(["episode_index", "frame_index"])
    want = STAGE_TASK_INDEX.get(name)
    out = {}
    for e, g in d.groupby("episode_index"):
        if want is not None and int(g["task_index"].iloc[0]) != want:
            continue
        out[int(e)] = (np.stack(g["observation.state"].values).astype(np.float64), np.stack(g["action"].values).astype(np.float64))
    return out


def kmeans2(X, it=50, seed=0):
    rng = np.random.default_rng(seed); C = X[rng.choice(len(X), 2, replace=False)]
    for _ in range(it):
        a = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        C = np.stack([X[a == i].mean(0) if (a == i).any() else C[i] for i in range(2)])
    return a, C


def medoid_idx(X):
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); return int(D.sum(1).argmin())


def dense_mask(X):
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
    return (D < DENSE_R).sum(1) >= DENSE_N, D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="configs/chain/stage_params.json")
    ap.add_argument("--candidates", default="configs/reset_poses_candidate.json")
    ap.add_argument("--n-end", type=int, default=20, help="끝 자세 집합으로 남길 메도이드 수 (k-medoids 대신 밀집 상위 N)")
    args = ap.parse_args()

    names = {}
    for p in sorted(Path(".").glob(MANIFEST_GLOB)):
        e = json.loads(p.read_text())[0]
        names[int(e["task_onehot"][0]) + 1] = (e["repo_id"].split("/")[1], e["task"])
    assert sorted(names) == list(range(1, 12)), names
    cand = json.loads(Path(args.candidates).read_text())
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    stages = {}
    for k in range(1, 12):
        name, instr = names[k]
        eps = load_eps(name)
        ep_ids = sorted(eps)
        starts = np.stack([eps[e][0][0, ARM] for e in ep_ids])
        ends = np.stack([eps[e][0][-1, ARM] for e in ep_ids])
        lengths = np.array([len(eps[e][0]) for e in ep_ids]) / REAL_HZ
        key = f"t{k:02d}"
        # --- 베이스 이동량 (로봇 PC 10/07 ⑤ 1756: 이동 단계가 팔 0.10 rad 출발 + 정지 NN 으로 거짓 완료) ---
        # 에피소드마다 명령 베이스 속도(action[14]=x.vel m/s, [15]=theta.vel rad/s)를 21 Hz 로 적분한 |∫x|·|∫θ|.
        # 러너는 kind=="move" 단계의 출발·완료를 이 중앙값 기준(비율은 러너 설정)으로 판정한다.
        base_fwd = np.array([abs(eps[e][1][:, 14].sum()) / REAL_HZ for e in ep_ids])
        base_rot = np.array([abs(eps[e][1][:, 15].sum()) / REAL_HZ for e in ep_ids])
        fwd_med, rot_med = float(np.median(base_fwd)), float(np.median(base_rot))
        fwd_p10, rot_p10 = float(np.percentile(base_fwd, 10)), float(np.percentile(base_rot, 10))
        # 이동 단계 = 시연의 **p10** 이 러너 출발 문턱(completion.py departure_base_fwd_m 0.10 / departure_base_rot_rad 0.17)을
        # 넘는 축이 하나라도 있는 단계. 중앙값이 아니라 p10 인 이유: task09(냉장고 닫기)는 중앙 ∫x 0.22 m 인데 p10 이 0 —
        # 시연의 1할 이상이 베이스를 안 움직이므로 이동을 요구하면 올바른 수행이 완료가 안 된다. 러너도 같은 규칙(p10)으로 축을 고른다.
        kind = "move" if (fwd_p10 >= 0.10 or rot_p10 >= 0.17) else "manip"
        # --- 팔 누적 이동량 (로봇 PC 10/08 1128: 조작 단계가 p≈1·정지 2.96 s 로 13.1 s 에 거짓 완료, 사람 판정 「붓기 안 함」) ---
        # 에피소드마다 명령 팔 12관절(action[ARM] — 그리퍼 6·13 과 베이스 14·15 제외)의 **틱 간 L2 를 전부 더한 것**:
        #   Σ_t ‖a_arm[t+1] − a_arm[t]‖₂  [rad].  21 Hz 환산은 하지 않는다(틱 합) — 비교 대상인 러너의 누적도 틱 합이다.
        # 베이스와 달리 적분(∫v)이 아니라 경로 길이라서 왕복도 센다. 조작은 왕복이 정상이라 순변위로는
        # 「했다」 와 「제자리로 돌아왔다」 를 못 가른다 — 1128 의 최대 순변위는 0.315 rad(inf-norm)인데
        # 경로는 추정 2.1~2.9 rad 이고 시연 중앙은 9.5 다.
        # 러너는 kind=="manip" 단계의 완료에 「측정 팔의 같은 누적 ≥ 비율 × 이 중앙값」 을 요구한다(비율은 러너 설정).
        # 명령 기준으로 재지만 러너는 측정(observation.state) 으로 잰다 — t04 중앙 9.48(측정) vs 9.51(명령) 로 거의 같다
        # (DGX 실측 10/08, 전 11단계에서 같은 경향). 즉 엔코더 잡음이 누적을 부풀리는 양은 무시 가능하다.
        arm_travel = np.array([np.linalg.norm(np.diff(eps[e][1][:, ARM], axis=0), axis=1).sum() for e in ep_ids])
        arm_med = float(np.median(arm_travel))

        # --- 시작 자세 ---
        dense, _ = dense_mask(starts)
        if key in OVERRIDE:
            a, _C = kmeans2(starts)
            ref = ep_ids.index(OVERRIDE[key]["mode_of_episode"])
            mode = a == a[ref]
            pool = np.where(mode & dense)[0]
            if len(pool) < 3: pool = np.where(mode)[0]
            # 봉우리 안에서 앞 단계 끝 집합(후보 파일의 from_stage)까지 평균 거리 최소
            prev = names.get(k - 1)
            if prev:
                prev_ends = np.stack([v[0][-1, ARM] for v in load_eps(prev[0]).values()])
                md = np.sqrt(((prev_ends[:, None] - starts[pool][None]) ** 2).sum(-1)).mean(0)
                pick = int(pool[np.argmin(md)])
            else:
                pick = int(pool[medoid_idx(starts[pool])])
            src = {"episode": ep_ids[pick], "rule": "override", "why": OVERRIDE[key]["why"]}
        elif key in cand:
            pick = ep_ids.index(cand[key]["episode"])
            src = {"episode": cand[key]["episode"], "rule": "reset_designate: 실존·밀집·앞 단계 끝에서 평균 거리 최소",
                   "neighbors": cand[key]["neighbors"], "mean_dist_from_prev_end": cand[key]["mean_dist_from_prev_end"]}
        else:  # t01: 앞 단계 없음 → 큰 봉우리의 밀집 메도이드
            a, _C = kmeans2(starts)
            big = int(np.argmax(np.bincount(a, minlength=2)))
            pool = np.where((a == big) & dense)[0]
            if len(pool) < 3: pool = np.where(a == big)[0]
            pick = int(pool[medoid_idx(starts[pool])])
            src = {"episode": ep_ids[pick], "rule": "앞 단계 없음: 큰 봉우리의 밀집 메도이드", "mode_size": int((a == big).sum())}
        start_pose = starts[pick]
        assert np.isfinite(start_pose).all() and len(start_pose) == 12

        # --- 끝 자세 집합: 밀집(이웃 수) 상위 N 개 실존 끝 자세 ---
        _, De = dense_mask(ends)
        nb = (De < DENSE_R).sum(1)
        top = np.argsort(-nb)[: args.n_end]
        end_set = ends[top]
        # 허용값: 끝 자세끼리 NN 중앙(§93.1) 의 1.5배, 최소 0.15
        nn_med = float(np.median(De.min(1)))
        end_tol = max(0.15, round(1.5 * nn_med, 3))

        stages[str(k)] = {
            "name": name, "instruction": instr, "n_episodes": len(ep_ids),
            "p10_s": round(float(np.percentile(lengths, 10)), 2), "p50_s": round(float(np.median(lengths)), 2),
            "p90_s": round(float(np.percentile(lengths, 90)), 2), "max_s": round(float(lengths.max()), 2),
            "start_pose_rad_arm12": [round(float(x), 5) for x in start_pose],
            # 로더(lerobot_trossen chain_params.py)는 start_pose_source 를 문자열로 요구 -- 사람이 읽는 한 줄. 구조화 정보는 detail 에
            "start_pose_source": f"ep{src['episode']} · {src['rule']}" + (f" · 이웃 {src['neighbors']}" if "neighbors" in src else "") + (f" · 앞 끝 평균거리 {src['mean_dist_from_prev_end']:.3f}" if "mean_dist_from_prev_end" in src else ""),
            "start_pose_detail": src,
            "end_poses_rad_arm12": [[round(float(x), 5) for x in row] for row in end_set],
            "end_pose_nn_median_rad": round(nn_med, 3), "end_pose_tol_rad": end_tol,
            # 이동 단계 판정용 (10/07): 시연 베이스 이동량의 중앙/p10/p90 (21 Hz 환산). manip 단계도 기록만 한다.
            "kind": kind,
            "base_fwd_total_m": {"median": round(fwd_med, 3), "p10": round(float(np.percentile(base_fwd, 10)), 3), "p90": round(float(np.percentile(base_fwd, 90)), 3)},
            "base_rot_total_rad": {"median": round(rot_med, 3), "p10": round(float(np.percentile(base_rot, 10)), 3), "p90": round(float(np.percentile(base_rot, 90)), 3)},
            # 조작 단계 완료 판정용 (10/08): 시연 팔 12관절 누적 이동량(틱 간 L2 의 합, rad)의 중앙/p10/p90. 이동 단계도 기록만 한다.
            "arm_travel_total_rad": {"median": round(arm_med, 3), "p10": round(float(np.percentile(arm_travel, 10)), 3), "p90": round(float(np.percentile(arm_travel, 90)), 3)},
        }
        print(f"{key} {name[:34]:34s} | ep {len(ep_ids):3d} | p10/p50/p90 {stages[str(k)]['p10_s']:5.1f}/{stages[str(k)]['p50_s']:5.1f}/{stages[str(k)]['p90_s']:5.1f} s"
              f" | 시작 ep{src['episode']:3d} ({src['rule'][:14]}) | 끝 NN {nn_med:.3f} → tol {end_tol}"
              f" | {kind:5s} ∫x {fwd_med:.2f} m ∫θ {np.degrees(rot_med):.0f}° | 팔누적 {arm_med:5.2f} rad (p10 {np.percentile(arm_travel, 10):5.2f})")

    out = {"schema_version": 1, "fps": int(REAL_HZ),
           "note": "시연 길이는 표기 30 fps 가 아니라 실제 ~21 Hz 로 환산(§90). 자세는 팔 12관절 rad, 그리퍼·베이스 제외.",
           "source": {"sim_repo": "Najongs/trossen-ai-simulation", "sim_commit": sha, "generated": str(date.today()),
                      "scripts": ["scripts/export_chain_params.py", "scripts/reset_designate.py", "scripts/stage_timing.py"],
                      "candidates_file": args.candidates, "move_thr_rad": MOVE_THR, "dense": {"radius_rad": DENSE_R, "min_neighbors": DENSE_N},
                      # 누적량 키의 정의를 파일 안에 적어 둔다 -- 나중에 「어느 노름이었나」 를 코드에서 되짚지 않도록.
                      "base_total_norm": "|∫v dt| (명령 x.vel·theta.vel, 21 Hz 환산, 축별 순적분)",
                      "arm_travel_norm": "Σ_t ‖Δaction[arm12]‖₂ (틱 간 L2 의 합 = 경로 길이, 21 Hz 환산 없음, 그리퍼·베이스 제외)"},
           "arm_joint_order": ARM_NAMES, "stages": stages}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"→ {args.out}")


if __name__ == "__main__":
    main()
