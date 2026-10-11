#!/usr/bin/env python
"""시연 데이터셋의 **에피소드 단위 품질 감사** -- 학습 성능을 깎는 저품질 에피소드 후보를 찾는다.

GPU 를 쓰지 않는다(``CUDA_VISIBLE_DEVICES`` 를 비우고 시작). 데이터셋 파일은 읽기만 한다.

1층(에피소드 통계, parquet 만): 길이·타임스탬프 간격·출발/마지막 동작 틱(``train_multi.motion_bounds``
그대로)·시작/끝 정지·중간 정지·팔 경로 길이·속도·저크·그리퍼 전환 수·베이스 명령 적분·
시작/끝 자세의 메도이드 거리·무동작 판정.
2층: 팔 12관절 동작 구간(t_on..t_last)을 길이 50 으로 리샘플해 기준 그룹 메도이드까지 DTW.

**시간 기준** -- 이 데이터셋들의 ``timestamp`` 는 ``frame_index / 30`` 합성값이다(11개 repo 전부
간격 std ~1e-7, 2026-10-10 실측). 실제 녹화 주기는 20~21 Hz 였다(sim
``docs/mobile_base_investigation.md`` §90). 그래서:
  - ``dur_s``·``hz_median``·``hz_cv`` 는 스펙대로 timestamp 에서 잰다 → 30 Hz·cv≈0 이 정상이다.
  - 틱→초 환산(``dur_s_21``·``idle_*_s``·``mid_pause_*``·2 s 창·베이스 적분)은 ``HZ = 21`` 로 한다
    (``stage_timing.py`` 와 같은 상수).
  - ``hz_cv`` 플래그는 p95 초과 **그리고** ``HZ_CV_FLOOR`` 초과일 때만 -- 안 그러면 부동소수 잡음
    5% 를 무작위로 찍는다.

**기준 그룹** -- 백분위 문턱·메도이드는 ``(repo, task_index)`` 별로 잡는다. task06 은 train 이 옛 16D
repo, holdout 이 14D repo 이고, 두 repo 모두 task_index 0/1 이 서로 다른 행동(쥐고 흔들기+이동 /
이동만)이라 한 태스크로 묶으면 짧은 행동이 전부 이상치가 된다.

사용::

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --no-sync python scripts/data_quality_audit.py \
        --tasks task04
    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --no-sync python scripts/data_quality_audit.py \
        --workers 16
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # 학습이 GPU 8장을 쓰고 있다 -- 이 감사는 CPU 전용

import argparse
import glob
import importlib.util
import json
import logging
import re
import warnings
from collections import defaultdict
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 라벨 정의(ARM·MOVE_THR·motion_bounds)는 학습과 같은 것을 써야 한다 -- data_audit.py:60-66 패턴.
_spec = importlib.util.spec_from_file_location(
    "train_multi", Path(__file__).with_name("train_multi.py")
)
tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm)

ARM = tm.ARM                # 팔 12관절 [0..5, 7..12]
MOVE_THR = tm.MOVE_THR      # 0.05
STATE_KEY = tm.STATE_KEY
ACTION_KEY = tm.ACTION_KEY
GRIP = {"L": 6, "R": 13}    # 그리퍼 칸 (action/state 공통)
BASE_COLS = [14, 15]        # 베이스 명령 x.vel·theta.vel -- 14D state 에는 없으므로 action 에서만 읽는다

HZ = 21.0                   # 실제 녹화 주기(§90). 틱→초 환산 전부 이것 하나
PAUSE_S = 2.0               # 중간 정지 최소 길이
PAUSE_W = int(round(PAUSE_S * HZ))  # 42틱 (stage_timing.py 와 같다)
NO_MOTION_MAX = 0.048       # 팔 12관절 첫 자세 대비 최대 L2 변위가 이 이하면 「팔 정지」(arm_still)
# no_motion = arm_still **그리고** 베이스 명령이 한 번도 MOVE_THR 를 안 넘음(base_moved=False).
# 팔 조건만 쓰면 베이스 전용 시연(t01·t03·t06 ti1·t10) 115개가 「시연 아님」 으로 찍힌다
# (2026-10-10 실측). 두 조건을 같이 쓰면 알려진 5개 + t08 ep250 만 남는다.
GRIP_CLOSE = 0.004          # 그리퍼 명령(m) 히스테리시스: 이 아래로 내려가면 「닫힘」
GRIP_OPEN = 0.008           # 이 위로 올라가면 「열림」 (영점 차 ~2e-4 는 무시된다)
RESAMPLE_N = 50             # DTW 리샘플 길이
DTW_BAND = 10               # Sakoe-Chiba 창 (리샘플 틱)
HZ_CV_FLOOR = 1e-3          # hz_cv 플래그 절대 하한 (합성 timestamp 의 부동소수 잡음 차단)
SHEET_FRAMES = 10
SHEET_CAP = 30              # 태스크당 콘택트시트 최대 장수
SHEET_CAM = "observation.images.cam_high"
THUMB = (192, 144)

# 이미 알려진 무동작 에피소드 (task, episode_index) -- 재현 여부를 요약에 적는다
KNOWN_NO_MOTION = {("task05", 0), ("task05", 1), ("task05", 5), ("task08", 121), ("task08", 130)}

FLAG_ORDER = ["no_motion", "dur_hi", "dur_lo", "pause_hi", "vel_spike", "dtw_hi",
              "end_far", "hz_cv_hi"]

DEFAULT_MANIFESTS = (["configs/datasets/all11_tr_hot.json"]
                     + sorted(glob.glob("configs/datasets/all11_task*_ho_hot.json")))


# ── 매니페스트 → 감사 대상 ──────────────────────────────────────────────────────────

def task_of(repo_tail: str) -> str:
    # 우리 repo 는 ``task04_…``, GIST 로컬 별칭은 ``task4-…``/``task10-…`` — 둘 다 taskNN(두 자리)으로 (10/11 GIST 감사)
    m = re.match(r"task(\d{1,2})(?=[_-])", repo_tail)
    if not m:
        raise SystemExit(f"{repo_tail}: repo 이름에서 taskNN 을 못 찾았다")
    return f"task{int(m.group(1)):02d}"


def collect_targets(manifests: list[str], tasks: set[str] | None) -> dict[str, dict]:
    """``{root: {"repo", "task", "eps": {ep: split}}}``. split 은 매니페스트 이름의 ``ho`` 토큰으로 정한다."""
    out: dict[str, dict] = {}
    for path in manifests:
        # "_hot"(원핫) 도 "_ho" 를 품으므로 토큰 단위로 본다: all11_task04_ho_hot → ho
        split = "ho" if "ho" in Path(path).stem.split("_") else "train"
        for e in tm.load_manifest(path):
            root = e["root"]
            tail = Path(root).name
            task = task_of(tail)
            if tasks and task not in tasks:
                continue
            eps = e.get("episodes")
            if eps is None or isinstance(eps, int):
                raise SystemExit(f"{path}: {tail} 의 episodes 가 리스트가 아니다 ({eps!r})")
            d = out.setdefault(root, {"repo": e["repo_id"], "task": task, "eps": {}})
            for ep in eps:
                ep = int(ep)
                prev = d["eps"].get(ep)
                d["eps"][ep] = split if prev in (None, split) else "train+ho"
                if prev not in (None, split):
                    logging.warning(f"{tail} ep{ep}: train 과 holdout 양쪽 매니페스트에 있다")
    return out


# ── 1층: 에피소드 통계 ─────────────────────────────────────────────────────────────

def _grip_transitions(g: np.ndarray) -> int:
    """히스테리시스 문턱으로 열림↔닫힘 전환 수를 센다 (양방향 각각 1)."""
    state = None
    n = 0
    for v in g:
        new = state
        if v > GRIP_OPEN:
            new = "open"
        elif v < GRIP_CLOSE:
            new = "closed"
        if state is not None and new != state:
            n += 1
        state = new
    return n


def _mid_pauses(arm: np.ndarray, base: np.ndarray, t_on: int, t_last: int) -> tuple[int, int]:
    """출발~마지막 동작 사이의 정지 구간 (개수, 총 틱).

    ``MOVE_THR`` 는 자세 **변위** 문턱이지 틱당 속도 문턱이 아니다 -- 그래서 ``stage_timing.py``
    처럼 창 단위로 본다: 길이 ``PAUSE_W`` 창 안에서 팔이 창 시작 자세에서 ``MOVE_THR`` 이상
    벗어나지 않고 베이스 명령도 창 전체에서 ``MOVE_THR`` 미만이면 그 창은 정지. 정지 창이 덮는
    프레임을 합쳐 연속 구간으로 센다 (각 구간은 자동으로 ≥ ``PAUSE_W`` 틱).
    """
    lo, hi = t_on, t_last + 1                     # 창은 [lo, hi) 안에 완전히 들어가야 한다
    n_win = hi - lo - PAUSE_W + 1
    if n_win <= 0:
        return 0, 0
    starts = np.arange(lo, lo + n_win)
    ref = arm[starts]
    max_dev = np.zeros(n_win)
    for k in range(1, PAUSE_W):
        max_dev = np.maximum(max_dev, np.sqrt(((arm[starts + k] - ref) ** 2).sum(-1)))
    bmax = pd.Series(np.abs(base).max(1)).rolling(PAUSE_W).max().to_numpy()
    base_still = bmax[starts + PAUSE_W - 1] < MOVE_THR
    still = (max_dev < MOVE_THR) & base_still
    cover = np.zeros(len(arm), dtype=bool)
    for s in starts[still]:
        cover[s:s + PAUSE_W] = True
    if not cover.any():
        return 0, 0
    edges = np.diff(np.concatenate([[0], cover.astype(int), [0]]))
    return int((edges == 1).sum()), int(cover.sum())


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) == 1:
        return np.repeat(x, n, axis=0)
    src = np.linspace(0, 1, len(x))
    dst = np.linspace(0, 1, n)
    return np.stack([np.interp(dst, src, x[:, j]) for j in range(x.shape[1])], axis=1)


def episode_stats(S: np.ndarray, A: np.ndarray, ts: np.ndarray) -> tuple[dict, dict]:
    n = len(S)
    arm = S[:, ARM]
    base = A[:, BASE_COLS]
    t_on, t_last = tm.motion_bounds(S, A)
    disp0 = np.sqrt(((arm - arm[0]) ** 2).sum(-1))
    arm_still = bool(disp0.max() <= NO_MOTION_MAX)
    base_moved = bool((np.abs(base) > MOVE_THR).any())
    dts = np.diff(ts)
    vel = np.sqrt((np.diff(arm, axis=0) ** 2).sum(-1)) if n > 1 else np.zeros(1)
    jerk = (np.sqrt((np.diff(arm, n=3, axis=0) ** 2).sum(-1)) if n > 3 else np.zeros(1))
    valid = t_on < n and t_last - t_on >= 1
    np_, ptot = _mid_pauses(arm, base, t_on, t_last) if valid else (0, 0)
    r = {
        "n_frames": n,
        "dur_s": float(ts[-1] - ts[0]) if n > 1 else 0.0,
        "dur_s_21": n / HZ,
        "hz_median": float(1.0 / np.median(dts)) if n > 1 else np.nan,
        "hz_cv": float(dts.std() / dts.mean()) if n > 1 else np.nan,
        "t_on": int(t_on),
        "t_last": int(t_last),
        "idle_start_s": min(t_on, n) / HZ,
        "idle_end_s": (n - 1 - t_last) / HZ if t_last >= 0 else n / HZ,
        "mid_pauses_n": np_,
        "mid_pause_total_s": ptot / HZ,
        "arm_path_len": float(np.abs(np.diff(arm, axis=0)).sum()),
        "arm_max_disp": float(disp0.max()),
        "arm_max_vel": float(vel.max()),
        "arm_vel_p99": float(np.percentile(vel, 99)),
        "arm_max_jerk": float(jerk.max()),
        "gripper_L_cycles": _grip_transitions(A[:, GRIP["L"]]),
        "gripper_R_cycles": _grip_transitions(A[:, GRIP["R"]]),
        "base_abs_int_x": float(np.abs(base[:, 0]).sum() / HZ),
        "base_abs_int_theta": float(np.abs(base[:, 1]).sum() / HZ),
        "arm_still": arm_still,
        "base_moved": base_moved,
        "no_motion": arm_still and not base_moved,
    }
    seg = arm[t_on:t_last + 1] if valid else arm
    extra = {"start": arm[0].copy(), "end": arm[-1].copy(), "traj": _resample(seg, RESAMPLE_N)}
    return r, extra


def audit_repo(job: tuple[str, dict]) -> tuple[list[dict], list[dict]]:
    root, tgt = job
    tail = Path(root).name
    info = json.loads((Path(root) / "meta" / "info.json").read_text())
    files = sorted(glob.glob(str(Path(root) / "data" / "**" / "*.parquet"), recursive=True))
    if not files:
        raise SystemExit(f"{root}: data parquet 이 없다")
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "timestamp",
                                                "task_index", STATE_KEY, ACTION_KEY])
                    for f in files])
    df = df[df["episode_index"].isin(list(tgt["eps"]))]
    df = df.sort_values(["episode_index", "frame_index"])
    missing = sorted(set(tgt["eps"]) - set(df["episode_index"].unique().tolist()))
    if missing:
        raise SystemExit(f"{tail}: 매니페스트의 에피소드가 데이터에 없다 {missing[:10]}")
    rows, extras = [], []
    for ep, g in df.groupby("episode_index"):
        ep = int(ep)
        S = np.stack(g[STATE_KEY].to_numpy()).astype(np.float64)
        A = np.stack(g[ACTION_KEY].to_numpy()).astype(np.float64)
        if S.shape[1] <= max(ARM) or A.shape[1] < 16:
            raise SystemExit(f"{tail} ep{ep}: state {S.shape[1]}D / action {A.shape[1]}D -- "
                             f"팔 12관절·베이스 명령 열이 없다")
        ti = g["task_index"].unique()
        r, x = episode_stats(S, A, g["timestamp"].to_numpy().astype(np.float64))
        rows.append({"task": tgt["task"], "repo": tail, "split": tgt["eps"][ep],
                     "episode_index": ep, "task_index": int(ti[0]) if len(ti) == 1 else -1,
                     "state_dim": S.shape[1], "fps_info": info["fps"], **r})
        extras.append(x)
    return rows, extras


# ── 2층: 메도이드·DTW ─────────────────────────────────────────────────────────────

def dtw_pairs(X: np.ndarray, Y: np.ndarray, band: int = DTW_BAND) -> np.ndarray:
    """(P,T,D) 쌍 배치의 DTW 거리 (L2 국소 비용, Sakoe-Chiba 창 ``band``)."""
    P, T, _ = X.shape
    xx = (X ** 2).sum(-1)
    yy = (Y ** 2).sum(-1)
    C = np.sqrt(np.maximum(xx[:, :, None] + yy[:, None, :]
                           - 2.0 * np.einsum("pid,pjd->pij", X, Y), 0.0))  # (P,T,T)
    D = np.full((P, T + 1, T + 1), np.inf)
    D[:, 0, 0] = 0.0
    for i in range(1, T + 1):
        for j in range(max(1, i - band), min(T, i + band) + 1):
            D[:, i, j] = C[:, i - 1, j - 1] + np.minimum(
                np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return D[:, T, T]


def dtw_matrix(trajs: np.ndarray, chunk: int = 4096) -> np.ndarray:
    n = len(trajs)
    iu, ju = np.triu_indices(n, k=1)
    out = np.zeros((n, n))
    for s in range(0, len(iu), chunk):
        a, b = iu[s:s + chunk], ju[s:s + chunk]
        d = dtw_pairs(trajs[a], trajs[b])
        out[a, b] = d
        out[b, a] = d
    return out


def _medoid(dist: np.ndarray, ok: np.ndarray) -> int:
    """``ok`` 행 중 ``ok`` 열과의 거리 합이 최소인 index (무동작 에피소드는 기준에서 뺀다)."""
    idx = np.nonzero(ok)[0] if ok.any() else np.arange(len(dist))
    sub = dist[np.ix_(idx, idx)]
    return int(idx[np.argmin(sub.sum(1))])


def _l2_matrix(P: np.ndarray) -> np.ndarray:
    return np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))


def layer2_and_flags(df: pd.DataFrame, extras: list[dict]) -> pd.DataFrame:
    df = df.copy()
    df["group"] = df["repo"] + ":ti" + df["task_index"].astype(str)
    for c in ("start_pose_dist", "end_pose_dist", "dtw_to_medoid", "dtw_pct"):
        df[c] = np.nan
    df["medoid_ep"] = -1
    flags: list[list[str]] = [[] for _ in range(len(df))]
    for grp, idx in df.groupby("group").groups.items():
        idx = np.asarray([df.index.get_loc(i) for i in idx])
        ok = ~df["no_motion"].to_numpy()[idx]
        starts = np.stack([extras[i]["start"] for i in idx])
        ends = np.stack([extras[i]["end"] for i in idx])
        trajs = np.stack([extras[i]["traj"] for i in idx])
        ms = _medoid(_l2_matrix(starts), ok)
        me = _medoid(_l2_matrix(ends), ok)
        D = dtw_matrix(trajs)
        mt = _medoid(D, ok)
        sub = df.iloc[idx]
        dtw = D[:, mt]
        df.iloc[idx, df.columns.get_loc("start_pose_dist")] = np.sqrt(((starts - starts[ms]) ** 2).sum(-1))
        df.iloc[idx, df.columns.get_loc("end_pose_dist")] = np.sqrt(((ends - ends[me]) ** 2).sum(-1))
        df.iloc[idx, df.columns.get_loc("dtw_to_medoid")] = dtw
        # 그룹 안 백분위: 자기 값 이하인 에피소드 비율
        df.iloc[idx, df.columns.get_loc("dtw_pct")] = 100.0 * (dtw[None, :] <= dtw[:, None]).mean(1)
        df.iloc[idx, df.columns.get_loc("medoid_ep")] = int(sub["episode_index"].iloc[mt])
        sub = df.iloc[idx]

        def pct(col, q):
            return float(np.percentile(sub[col].to_numpy(), q))

        rules = {
            "no_motion": sub["no_motion"].to_numpy(),
            "dur_hi": sub["n_frames"].to_numpy() > pct("n_frames", 95),
            "dur_lo": sub["n_frames"].to_numpy() < pct("n_frames", 5),
            "pause_hi": sub["mid_pause_total_s"].to_numpy() > pct("mid_pause_total_s", 95),
            "vel_spike": sub["arm_max_vel"].to_numpy() > pct("arm_max_vel", 99),
            "dtw_hi": sub["dtw_pct"].to_numpy() >= 90,
            "end_far": sub["end_pose_dist"].to_numpy() > pct("end_pose_dist", 95),
            "hz_cv_hi": ((sub["hz_cv"].to_numpy() > pct("hz_cv", 95))
                         & (sub["hz_cv"].to_numpy() > HZ_CV_FLOOR)),
        }
        for name in FLAG_ORDER:
            for k in np.nonzero(rules[name])[0]:
                flags[idx[k]].append(name)
    df["flags"] = [",".join(f) for f in flags]
    df["flag_n"] = [len(f) for f in flags]
    return df


# ── 콘택트시트 ────────────────────────────────────────────────────────────────────

def _episode_video(root: str, ep: int) -> tuple[Path, float, float]:
    files = sorted(glob.glob(str(Path(root) / "meta" / "episodes" / "**" / "*.parquet"),
                             recursive=True))
    p = f"videos/{SHEET_CAM}/"
    for f in files:
        m = pd.read_parquet(f, columns=["episode_index", p + "chunk_index", p + "file_index",
                                        p + "from_timestamp", p + "to_timestamp"])
        m = m[m["episode_index"] == ep]
        if len(m):
            r = m.iloc[0]
            path = (Path(root) / "videos" / SHEET_CAM / f"chunk-{int(r[p + 'chunk_index']):03d}"
                    / f"file-{int(r[p + 'file_index']):03d}.mp4")
            return path, float(r[p + "from_timestamp"]), float(r[p + "to_timestamp"])
    raise RuntimeError(f"{root} ep{ep}: 에피소드 메타에 영상 정보가 없다")


def make_sheet(job: dict) -> str:
    import av
    from PIL import Image, ImageDraw

    path, t0, t1 = _episode_video(job["root"], job["ep"])
    # to_timestamp 는 배타적 끝(= 다음 에피소드의 첫 프레임) -- 마지막 표본은 한 프레임 앞
    targets = list(np.linspace(t0, max(t0, t1 - 1.0 / job["fps"]), SHEET_FRAMES))
    thumbs = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        c.seek(int(t0 / tb), stream=s, backward=True, any_frame=False)
        k = 0
        for fr in c.decode(s):
            t = fr.pts * tb
            if t >= t1 - 1e-3:  # 같은 mp4 에 이어 붙은 다음 에피소드로 넘어가지 않는다
                break
            while k < len(targets) and t >= targets[k] - 1e-3:
                thumbs.append((t, fr.to_image().resize(THUMB)))
                k += 1
            if k >= len(targets):
                break
    if not thumbs:
        raise RuntimeError(f"{path}: {t0:.2f}s 이후 프레임을 못 읽었다")
    W, H = THUMB
    head = 34
    sheet = Image.new("RGB", (W * SHEET_FRAMES, H + head), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((6, 3), job["title"], fill=(0, 0, 0))
    d.text((6, 18), job["subtitle"], fill=(150, 0, 0))
    for i, (t, im) in enumerate(thumbs):
        sheet.paste(im, (i * W, head))
        # 영상 시각도 합성 1/fps 격자다 -- 초로 쓰면 21 Hz 환산 헤더와 어긋나므로 틱(프레임 번호)으로 쓴다
        d.text((i * W + 3, head + 3), f"f{round((t - t0) * job['fps'])}", fill=(255, 255, 0))
    out = Path(job["out"])
    sheet.save(out)
    return str(out)


def sheet_jobs(df: pd.DataFrame, out_dir: Path) -> list[dict]:
    jobs = []
    multi = df.groupby("task")["repo"].nunique()
    for task, g in df.groupby("task"):
        pick = g[(g["flag_n"] >= 2) | g["no_motion"]].copy()
        pick = pick.sort_values(["no_motion", "flag_n"], ascending=False).head(SHEET_CAP)
        for _, r in pick.iterrows():
            tag = task if multi[task] == 1 else f"{task}_{r['state_dim']}D"
            jobs.append({
                "root": r["root"], "ep": int(r["episode_index"]), "fps": float(r["fps_info"]),
                "out": str(out_dir / f"{tag}_ep{int(r['episode_index'])}.png"),
                "title": (f"{task} {r['repo']} ep{int(r['episode_index'])} [{r['split']}] "
                          f"ti{r['task_index']}  n={r['n_frames']} ({r['dur_s_21']:.1f}s@21Hz)"),
                "subtitle": f"flags({r['flag_n']}): {r['flags']}",
            })
    return jobs


# ── 요약 ─────────────────────────────────────────────────────────────────────────

SUMMARY_COLS = ["dur_s_21", "hz_median", "idle_start_s", "idle_end_s", "mid_pause_total_s",
                "arm_path_len", "arm_max_vel", "arm_vel_p99", "arm_max_jerk",
                "gripper_L_cycles", "gripper_R_cycles", "base_abs_int_x",
                "base_abs_int_theta", "start_pose_dist", "end_pose_dist", "dtw_to_medoid"]


def write_summary(df: pd.DataFrame, path: Path, manifests: list[str], n_sheets: int | None):
    L = ["# 데이터 품질 감사 (에피소드 단위)", "",
         f"- 매니페스트: {', '.join(Path(m).name for m in manifests)}",
         f"- 에피소드 {len(df)}개 · 기준 그룹 = (repo, task_index) · 틱→초 환산 {HZ:g} Hz",
         f"- timestamp 는 합성(1/30 간격)이라 hz_median≈30·hz_cv≈0 이 정상. hz_cv 플래그는 "
         f"> p95 이고 > {HZ_CV_FLOOR:g} 일 때만",
         f"- 플래그 규칙(그룹별): no_motion(팔 최대 변위 ≤ {NO_MOTION_MAX} 그리고 베이스 명령이 "
         f"한 번도 > {MOVE_THR} 아님) · dur_hi/lo(n_frames "
         f"> p95 / < p5) · pause_hi(mid_pause_total_s > p95) · vel_spike(arm_max_vel > p99) · "
         f"dtw_hi(dtw_pct ≥ 90) · end_far(end_pose_dist > p95) · hz_cv_hi",
         f"- 중간 정지: t_on..t_last 안에서 {PAUSE_W}틱({PAUSE_S:g} s) 창 동안 팔이 창 시작 자세에서 "
         f"{MOVE_THR} 이상 안 벗어나고 베이스 명령 < {MOVE_THR}",
         f"- 단위: arm_max_vel·arm_vel_p99 = rad/tick (12관절 L2), arm_max_jerk = rad/tick³, "
         f"base_abs_int_* = 명령 절대값 × s (action 14·15 기준), 그리퍼 전환 = action 6·13 히스테리시스 "
         f"(<{GRIP_CLOSE} 닫힘 / >{GRIP_OPEN} 열림)",
         f"- DTW: 동작 구간을 {RESAMPLE_N} 로 리샘플, 창 {DTW_BAND}, 메도이드는 무동작 제외",
         ""]
    if n_sheets is not None:
        L += [f"- 콘택트시트 {n_sheets}장 (`sheets/`, flag_n ≥ 2 또는 no_motion, 태스크당 최대 {SHEET_CAP})", ""]

    L += ["## 태스크별 한눈에", "",
          "| task | 에피소드(train/ho) | 그룹 | flag_n≥2 | no_motion | dur_s_21 p50 | hz 중앙 |",
          "|---|---|---|---|---|---|---|"]
    for task, g in df.groupby("task"):
        L.append(f"| {task} | {len(g)} ({(g['split'] == 'train').sum()}/{(g['split'] == 'ho').sum()}) | "
                 f"{g['group'].nunique()} | {(g['flag_n'] >= 2).sum()} | {int(g['no_motion'].sum())} | "
                 f"{g['dur_s_21'].median():.1f} | {g['hz_median'].median():.2f} |")
    L.append("")

    found = {(r.task, int(r.episode_index)) for r in df[df["no_motion"]].itertuples()}
    audited = {(r.task, int(r.episode_index)) for r in df.itertuples()}
    known_in = {k for k in KNOWN_NO_MOTION if k in audited}
    L += ["## 알려진 무동작 5개 재현", "",
          f"- 기대(감사 범위 안): {sorted(known_in)}",
          f"- 재현됨: {sorted(known_in & found)}",
          f"- 안 잡힘: {sorted(known_in - found)}",
          f"- 새로 잡힘: {sorted(found - KNOWN_NO_MOTION)}",
          f"- 참고: 팔 조건만(arm_still) 쓰면 {int(df['arm_still'].sum())}개 -- 그중 베이스가 움직인 "
          f"{int((df['arm_still'] & df['base_moved']).sum())}개는 베이스 전용 시연이라 no_motion 에서 뺐다 "
          f"(태스크별: " + ", ".join(f"{t} {int(v)}" for t, v in
                                   df[df['arm_still'] & df['base_moved']].groupby('task').size().items())
          + ")", ""]

    for task, g in df.groupby("task"):
        L += [f"## {task}", ""]
        for grp, gg in g.groupby("group"):
            L.append(f"- 그룹 `{grp}`: {len(gg)} ep, 메도이드 ep{int(gg['medoid_ep'].iloc[0])}")
        cnt = defaultdict(int)
        for f in g['flags']:
            for x in filter(None, f.split(",")):
                cnt[x] += 1
        L += [f"- 플래그 있는 에피소드 {(g['flag_n'] > 0).sum()} / {len(g)} · 종류: "
              + (", ".join(f"{k} {cnt[k]}" for k in FLAG_ORDER if cnt[k]) or "없음"),
              f"- flag_n 분포: " + ", ".join(f"{k}개 {v}" for k, v in
                                           g['flag_n'].value_counts().sort_index().items()), ""]
        L += ["| 지표 | p5 | p50 | p95 |", "|---|---|---|---|"]
        for c in SUMMARY_COLS:
            v = g[c].to_numpy(dtype=float)
            L.append(f"| {c} | " + " | ".join(f"{np.nanpercentile(v, q):.4g}" for q in (5, 50, 95)) + " |")
        L.append("")
        bad = g[g["flag_n"] >= 2].sort_values(["flag_n", "episode_index"], ascending=[False, True])
        L.append(f"**플래그 2개 이상 ({len(bad)})**")
        L.append("")
        if len(bad):
            L += ["| repo | ep | split | ti | flags | dur_s_21 | pause_s | max_vel | dtw_pct | end_dist |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
            for r in bad.itertuples():
                L.append(f"| {r.repo} | {r.episode_index} | {r.split} | {r.task_index} | {r.flags} | "
                         f"{r.dur_s_21:.1f} | {r.mid_pause_total_s:.1f} | {r.arm_max_vel:.3f} | "
                         f"{r.dtw_pct:.0f} | {r.end_pose_dist:.3f} |")
        else:
            L.append("없음")
        L.append("")
    path.write_text("\n".join(L) + "\n")


# ── main ────────────────────────────────────────────────────────────────────────

COLS = ["task", "repo", "split", "episode_index", "task_index", "state_dim", "group", "n_frames",
        "dur_s", "dur_s_21", "hz_median", "hz_cv", "t_on", "t_last", "idle_start_s", "idle_end_s",
        "mid_pauses_n", "mid_pause_total_s", "arm_path_len", "arm_max_disp", "arm_max_vel",
        "arm_vel_p99", "arm_max_jerk", "gripper_L_cycles", "gripper_R_cycles", "base_abs_int_x",
        "base_abs_int_theta", "start_pose_dist", "end_pose_dist", "dtw_to_medoid", "dtw_pct",
        "medoid_ep", "arm_still", "base_moved", "no_motion", "flags", "flag_n"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", action="append", default=None,
                    help="매니페스트 (여러 번). 기본: all11_tr_hot + all11_task*_ho_hot 전부")
    ap.add_argument("--out", default="/raid/kiro-ai/eval/DQ")
    ap.add_argument("--tasks", nargs="*", default=None, help="예: task04 task06")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-sheets", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    manifests = args.manifest or DEFAULT_MANIFESTS
    targets = collect_targets(manifests, set(args.tasks) if args.tasks else None)
    if not targets:
        raise SystemExit("감사할 데이터셋이 없다 (--tasks 확인)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx = get_context("fork")

    with ctx.Pool(min(args.workers, len(targets))) as pool:
        res = pool.map(audit_repo, list(targets.items()))
    rows, extras = [], []
    for root, (r, x) in zip(targets, res):
        for row in r:
            row["root"] = root
        rows += r
        extras += x
    df = pd.DataFrame(rows).reset_index(drop=True)
    logging.info(f"1층 완료: {len(df)} 에피소드, {len(targets)} repo")

    df = layer2_and_flags(df, extras)
    logging.info("2층(DTW)·플래그 완료")

    df.sort_values(["task", "repo", "episode_index"], inplace=True)
    for task, g in df.groupby("task"):
        g[COLS].to_csv(out / f"DQ_{task}.csv", index=False, float_format="%.6g")
    df[COLS].to_csv(out / "DQ_all.csv", index=False, float_format="%.6g")

    n_sheets = None
    if not args.no_sheets:
        sd = out / "sheets"
        sd.mkdir(exist_ok=True)
        for old in sd.glob("*.png"):  # 지난 실행의 시트가 섞이지 않게 (이 스크립트의 산출물만 있는 폴더)
            old.unlink()
        jobs = sheet_jobs(df, sd)
        with ctx.Pool(args.workers) as pool:
            done = pool.map(make_sheet, jobs, chunksize=1)
        n_sheets = len(done)
        logging.info(f"콘택트시트 {n_sheets}장 → {sd}")

    write_summary(df, out / "DQ_summary.md", manifests, n_sheets)
    logging.info(f"→ {out}/DQ_summary.md")


if __name__ == "__main__":
    main()
