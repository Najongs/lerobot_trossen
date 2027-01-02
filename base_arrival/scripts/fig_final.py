#!/usr/bin/env python3
"""논문에 넣을 그림 두 장(메소드 1 · 실험 1)의 후보 — 메소드 3종 · 실험 3종을 한 번에 그린다.

    uv run --with matplotlib --with numpy --with pillow --with opencv-python-headless python3 scripts/fig_final.py

출력: exp/19_base_arrival/figs/final/<이름>.png (긴 변 1600 픽셀, 아래에 캡션) 와
      exp/19_base_arrival/figs/final/nocap/<이름>.png (캡션 띠를 잘라 낸 판 — 논문에 붙일 때).

  method_v1_system    시스템 블록선도 — 정책·도착 판정·보정기가 베이스 명령을 어떻게 나눠 갖는가
  method_v2_scene     장면 도식 + 측정 원리 — 위에서 본 이동·도착 오차, 기준 영상의 랙 분리·아래 모서리(실제 측정 코드)
  method_v3_timeline  시간축 — 누가 팔·베이스를 모는가 + 대표 회차 1718 의 오도·잔차
  method_v4_combined  v1 + v2 를 한 장으로 — 위 블록선도·이동 도식, 아래 비전 측정 단계(높이 지도 → 랙 분리·모서리 검출 → 평면 투영·직선 맞춤)
  exp_v1_paired       20회차 전후 짝 비교 + 보정 수렴 경로
  exp_v2_frames       대표 회차 실제 사진(기준·정책 끝·보정 끝)에 측정 기준선 + 20회차 오차 분포
  exp_v3_dumbbell     회차별 전후(정책 끝 오차 순) + 회전 수

실험 그림은 21회 중 미수렴 1회(1721)를 뺀 20회로 그린다(EXCLUDE — 소유자 2026-12-12).
그림 안 글자는 최소로, 설명은 아래 캡션에 (소유자 2026-12-12). 원본·수치 출처는 fig_paper.py 와 같다:
잔차 = 랙 기준 cam_high RGB-D(보정에 쓴 센서, 독립 측정 아님) · θ·x = 바퀴 오도메트리 적분.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fig_paper as fp  # noqa: E402  (figkit 경로도 여기서 잡는다)
import figkit as fk  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

ROOT, LOGS = fp.ROOT, fp.LOGS
FIGS = os.path.join(ROOT, "..", "exp", "19_base_arrival", "figs")
OUT = os.path.join(FIGS, "final")
NOCAP = os.path.join(OUT, "nocap")
os.makedirs(NOCAP, exist_ok=True)

C_POLICY, C_FIX, C_BAND = fp.C_POLICY, fp.C_FIX, fp.C_BAND
C_REF = "#15803d"        # 기준 — 녹색
C_POLICY_T = "#b45309"   # 주황 글씨(흰 바탕 대비 4.5 이상)
WHITE_BOX = dict(facecolor="#ffffff", edgecolor="none", pad=2.5)
C_FIX_BG = "#eef3fd"     # 보정기 바탕
C_MEAS = "#bcd0f7"       # 보정 중 측정(정지) 구간
C_GREY = "#c9cdd2"       # 정책 구간 · 그 밖 회차
FS, FS_S = 12.5, 11.5    # 상자 글씨 · 보조 글씨 — 논문 폭으로 줄어도 읽히게 조금 크게
REP = "1718"             # 대표 회차
EXCLUDE = ("1721",)      # 집계에서 빼는 회차 — 5회 상한에서 −1.13°로 끝난 미수렴 1회 (소유자 2026-12-12 「20회로 맞추고」)
SRC = ("PC1 실기 2026-10-29 — 회차 1711–1735 의 21회 중 5회 상한에서 −1.13°로 끝난 미수렴 1회(1721)를 뺀 20회(코드 97b1a20)"
       " · 오차 = 보정에 쓴 랙 측정(cam_high RGB-D, 독립 측정 아님)")


def trials_used():
    """실험 그림에 쓰는 회차 — 표의 21회에서 EXCLUDE 를 뺀다. 표(csv)와 사진 그리드는 21회 그대로 둔다."""
    return [t for t in fp.load_trials() if t["run"] not in EXCLUDE]


def wrap(text, max_em=83.0):
    """캡션을 그림 폭에 맞춰 줄 나눈다 — 한글·전각은 1글자 폭, 그 밖은 0.56 으로 어림한다."""
    def em(s):
        return sum(1.0 if ord(c) > 0x2E7F else 0.56 for c in s)
    lines, cur = [], ""
    for word in text.split(" "):
        if cur and em(cur + " " + word) > max_em:
            lines.append(cur)
            cur = word
        else:
            cur = (cur + " " + word) if cur else word
    return lines + [cur]


def finish(fig, name, cap, cap_frac):
    """아래 캡션을 넣어 저장하고, 캡션 띠를 잘라 낸 판도 같이 남긴다.

    칸 자리는 「아래 cap_frac 이 캡션 띠」인 그림으로 적혀 있다. 캡션 줄 수에 맞춰 띠 높이만 다시 잡고
    (그림 높이가 그만큼 달라진다) 칸은 픽셀 크기 그대로 옮긴다."""
    lines = wrap(" ".join(cap.split()))
    dpi = fig.dpi
    h_old = fig.get_figheight() * dpi
    body = h_old * (1 - cap_frac)
    cap_px = len(lines) * 10 * 1.65 * dpi / 72 + 26
    h_new = round(body + cap_px)
    boxes = [(ax, ax.get_position(original=True)) for ax in fig.axes]
    fig.set_size_inches(fig.get_figwidth(), h_new / dpi)
    for ax, b in boxes:
        ax.set_position([b.x0, (cap_px + (b.y0 - cap_frac) * h_old) / h_new, b.width, b.height * h_old / h_new],
                        which="both")
    rend = fig.canvas.get_renderer()
    low = min(ax.get_tightbbox(rend).y0 for ax in fig.axes)
    assert low >= cap_px, f"{name}: 축 글자가 캡션 띠로 {cap_px - low:.0f} 픽셀 내려온다 — cap_frac 을 줄인다"
    fig.text(0.03, 9 / h_new, "\n".join(lines), fontsize=10, color=fk.MUTED, va="bottom", linespacing=1.65)
    p = fk.save(fig, os.path.join(OUT, name + ".png"))
    im = Image.open(p)
    w, h = im.size
    im.crop((0, 0, w, h - int(cap_px))).save(os.path.join(NOCAP, name + ".png"))


# ───────────────────────── 도식 도우미 ─────────────────────────
def block(ax, x0, x1, cy, text, h=8, edge=fk.INK, face=fk.PANEL, fs=FS, lw=1.6):
    import matplotlib.patches as mp
    ax.add_patch(mp.FancyBboxPatch((x0 + 0.45, cy - h / 2 + 0.45), x1 - x0 - 0.9, h - 0.9,
                                   boxstyle="round,pad=0.45", linewidth=lw,
                                   edgecolor=edge, facecolor=face, zorder=2))
    ax.text((x0 + x1) / 2, cy, text, ha="center", va="center", fontsize=fs,
            color=fk.INK, linespacing=1.45, zorder=3)


def arr(ax, p0, p1, color=fk.INK, ls="-", lw=1.7):
    ax.annotate("", xy=p1, xytext=p0, zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=color, linewidth=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=16))


def line(ax, pts, color=fk.INK, ls="-", lw=1.7):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round", zorder=4)


def label(ax, x, y, s, color=fk.MUTED, fs=FS_S, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=fs, color=color, zorder=5, **kw)


def tag(ax, s, x=0.0, y=1.0, **kw):
    """칸 왼쪽 위의 (a) (b) 글자."""
    kw.setdefault("va", "bottom")
    ax.text(x, y, s, transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=fk.INK, ha="left", **kw)


def show(ax, img, edge=fk.INK):
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(edge)
        s.set_linewidth(1.2)


# ───────────────────────── 측정 도우미 ─────────────────────────
def rack_debug():
    """기준 프레임에 실제 측정(rack_pose.py)과 같은 순서를 돌려, 그림에 쓸 중간값을 꺼낸다.

    rack_pose() 는 요약값만 돌려주므로 같은 단계를 여기서 한 번 더 밟는다 — 상수·함수는 그 모듈 것을 그대로 쓰고,
    끝에서 ψ 가 rack_pose() 와 같은지 확인한다."""
    import cv2
    import rack_pose as rp
    from depth_yaw import level_basis, points
    d = os.path.join(ROOT, "data", "refs_pc1_t01")
    gray = cv2.imread(os.path.join(d, "ref_gray.png"), 0)
    depth = np.load(os.path.join(d, "ref_depth_m.npy"))
    meta = json.load(open(os.path.join(d, "meta.json")))
    K, up = meta["K"], np.array(meta["up"], float)
    P = points(depth, K, 1)
    f, l = level_basis(up)
    h = P @ up
    ok = np.isfinite(h)
    hist, e = np.histogram(h[ok], bins=200)
    i = hist.argmax()
    h_tab = (e[i] + e[i + 1]) / 2
    rel = np.where(ok, h - h_tab, np.nan)
    with np.errstate(invalid="ignore"):
        mask = ((rel > rp.MIN_H) & (rel < rp.MAX_H) & (gray < rp.DARK)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    k = 1 + st[1:, cv2.CC_STAT_AREA].argmax()
    comp = lab == k
    x0, w = st[k, cv2.CC_STAT_LEFT], st[k, cv2.CC_STAT_WIDTH]
    fx, fy, cx, cy = K
    uv, E = [], []
    for u in range(int(x0 + rp.EDGE_TRIM * w), int(x0 + (1 - rp.EDGE_TRIM) * w)):
        col = np.nonzero(comp[:, u])[0]
        if not len(col):
            continue
        v = col.max()
        while v + 1 < gray.shape[0] and gray[v + 1, u] < rp.DARK:
            v += 1
        ray = np.array([(u - cx) / fx, (v + 0.5 - cy) / fy, 1.0])
        X = ray * (h_tab / (ray @ up))
        uv.append((u, v + 0.5))
        E.append((X @ f, X @ l))
    uv, E = np.array(uv), np.array(E)
    dvec, keep = rp._line(E)
    psi = float(np.degrees(np.arctan2(dvec[1], dvec[0])))
    ref = rp.rack_pose(gray, depth, K, up)
    assert ref["ok"] and abs(rp._wrap180(psi - ref["psi_deg"])) < 1e-6, (psi, ref)
    # 랙 덩어리 점을 책상 평면에 내린 발자국(위에서 본 모양) — 설명용 바탕
    foot = np.c_[P[comp] @ f, P[comp] @ l]
    foot = foot[np.isfinite(foot).all(1)]
    return dict(gray=gray, comp=comp, uv=uv, E=E, keep=keep, d=dvec, psi=psi, foot=foot, ref=ref, rel=rel)


def cells_rgb(run):
    """그리드에서 그 회차의 [기준, 정책 끝, 보정 끝] 실제 사진(컬러, 위 글자 띠 제거).

    기준은 teach 때 흑백으로만 저장돼 회색이다 — 컬러 기준이 필요하면 PC1 에서 다시 찍어야 한다."""
    a = np.asarray(Image.open(os.path.join(FIGS, "results_1029_pc1_grid.jpg")).convert("RGB"))
    i = [t["run"] for t in fp.load_trials()].index(run)
    row = a[i * 240:(i + 1) * 240]
    return [row[26:, j * 320:(j + 1) * 320] for j in range(3)]


def image_edge(img):
    """축소 프레임(깊이 없음)에서 랙 아래 모서리를 어두운 픽셀로 다시 맞춘다 — 설명용 선.

    실제 측정은 depth 로 책상 평면에 투영한 직선이다(rack_pose.py). 돌려주는 것: (기울기, 절편, 왼쪽 열, 오른쪽 열)."""
    m = np.zeros(img.shape, bool)
    m[20:140, 60:260] = img[20:140, 60:260] < 70
    counts = m.sum(axis=0)
    runs, start = [], None
    for x in range(img.shape[1] + 1):
        on = x < img.shape[1] and counts[x] > 5
        if on and start is None:
            start = x
        if not on and start is not None:
            runs.append((start, x - 1))
            start = None

    def bottoms(r):
        return np.array([np.nonzero(m[:, x])[0].max() for x in range(r[0], r[1] + 1)], float)

    runs = [r for r in runs if bottoms(r).max() < 139]      # ROI 아래 경계에 닿은 덩어리는 책상 뒤 틈
    c0, c1 = max(runs, key=lambda r: counts[r[0]:r[1] + 1].sum())
    xs = np.arange(c0, c1 + 1, dtype=float)
    ys = bottoms((c0, c1))
    good = np.abs(ys - np.median(ys)) < 12
    k, b = np.polyfit(xs[good], ys[good], 1)
    return k, b, c0, c1


def draw_edge(ax, img, color, k_ref=0.0):
    """프레임 위에 그 프레임의 랙 아래 모서리(색 실선)와 기준 방향(검은 점선)을 긋는다.

    기준 방향 = 기준 프레임에서 같은 방법으로 맞춘 모서리의 기울기 k_ref. color 가 None 이면 점선만(기준 프레임 자신)."""
    k, b, c0, c1 = image_edge(img)
    x0, x1 = c0 - 62, c1 + 62
    xm = (x0 + x1) / 2
    ym = k * xm + b
    if color is not None:
        ax.plot([x0, x1], [k * x0 + b, k * x1 + b], color=color, linewidth=3.4, solid_capstyle="round")
    ax.plot([x0, x1], [ym + k_ref * (x0 - xm), ym + k_ref * (x1 - xm)], color=fk.INK, linewidth=1.8,
            linestyle=(0, (4, 2.5)))


def ref_slope():
    """기준 프레임(그리드의 축소판)에서 맞춘 랙 아래 모서리의 영상 기울기."""
    return image_edge(cells_rgb(REP)[0].astype(np.float32).mean(-1))[0]


# ───────────────────────── 메소드 v1 — 시스템 블록선도 ─────────────────────────
def draw_system(ax, layout="wide"):
    """블록선도 본체 — 정책·보정기·도착 판정이 베이스 명령을 나눠 갖는 모양. 좌표는 16 픽셀 = 1 칸.

    wide 100 × 40.5 칸(그림 폭 전체) · compact 62 × 40.5 칸(폭만 좁힘) · tight 67 × 30.5 칸(상자를 낮추고 줄 사이를 좁힌 판)."""
    import matplotlib.patches as mp
    tall = dict(ymax=40.5, yA=34, hA=10, yL=24, yC=16, hC=7.4, pan_y=(10.6, 10.8), yB=20, hB=10, yG=5.5, hG=7.4,
                y_corr=8.2, y_odo=2.6, policy="모방학습 정책\n(ACT)")
    g = {
        "wide": dict(tall, xmax=100, in0=3, pol=(15, 37), arm=(80, 97), l_in=8.6, l_arm=58.5, vx=26, l_bv=44.5,
                     sw_c=64, sw_n=72, pan=(17.5, 44), meas=(20, 41), turn=(47, 59.5), l_rgbd=9.6, l_corr=39.5,
                     gate=(59, 77), gx=68, odo=88.5, l_odo=88.5),
        "compact": dict(tall, xmax=62, in0=0.7, pol=(9, 26), arm=(49, 61), l_in=4.45, l_arm=37.5, vx=17.5, l_bv=27.5,
                        sw_c=38.5, sw_n=44.5, pan=(6, 31.5), meas=(7.5, 25.5), turn=(28.5, 36), l_rgbd=3.9,
                        l_corr=21.5, gate=(33, 47), gx=41.5, odo=55, l_odo=54.3),
        "tight": dict(ymax=30.5, yA=25, hA=6.4, yL=18.5, yC=12.5, hC=6.4, pan_y=(8.0, 9.0), yB=15.5, hB=7.4, yG=3.9,
                      hG=6.2, y_corr=5.7, y_odo=1.7, policy="모방학습 정책 (ACT)",
                      xmax=67, in0=0.7, pol=(9, 27.5), arm=(54, 66), l_in=4.45, l_arm=40.7, vx=18, l_bv=28.5,
                      sw_c=38.5, sw_n=44.5, pan=(6, 31.5), meas=(7.5, 25.5), turn=(28.5, 36), l_rgbd=3.9,
                      l_corr=21.5, gate=(33, 47), gx=41.5, odo=60, l_odo=59.3),
    }[layout]
    ax.set_xlim(0, g["xmax"])
    ax.set_ylim(0, g["ymax"])
    ax.set_aspect("equal")
    ax.axis("off")
    sc, sn = g["sw_c"], g["sw_n"]
    yA, yL, yC, yB, yG = g["yA"], g["yL"], g["yC"], g["yB"], g["yG"]

    # 정책 → 팔
    arr(ax, (g["in0"], yA), (g["pol"][0], yA))
    label(ax, g["l_in"], yA + 1.6, "영상 · 관절")
    block(ax, *g["pol"], yA, g["policy"], h=g["hA"])
    arr(ax, (g["pol"][1], yA), (g["arm"][0], yA))
    label(ax, g["l_arm"], yA + 1.6, "팔 관절 목표")
    block(ax, *g["arm"], yA, "양팔", h=g["hA"])

    # 정책 → 스위치 위 접점 (베이스 속도, 개방루프)
    line(ax, [(g["vx"], yA - g["hA"] / 2), (g["vx"], yL), (sc - 0.6, yL)])
    label(ax, g["l_bv"], yL + 1.6, "베이스 속도")

    # 보정기 (제안) — 측정 → 회전 → 스위치 아래 접점
    ax.add_patch(mp.FancyBboxPatch((g["pan"][0], g["pan_y"][0]), g["pan"][1], g["pan_y"][1], boxstyle="round,pad=0.5",
                                   linewidth=0, facecolor=C_FIX_BG, zorder=1))
    arr(ax, (g["in0"], yC), (g["meas"][0], yC), color=C_FIX)
    label(ax, g["l_rgbd"], yC + 1.6, "RGB-D")
    block(ax, *g["meas"], yC, "랙 방향 잔차 측정", h=g["hC"], edge=C_FIX, face="#ffffff")
    arr(ax, (g["meas"][1], yC), (g["turn"][0], yC), color=C_FIX)
    block(ax, *g["turn"], yC, "회전", h=g["hC"], edge=C_FIX, face="#ffffff")
    line(ax, [(g["turn"][1], yC), (sc - 0.6, yC)], color=C_FIX)
    label(ax, g["l_corr"], g["y_corr"], "보정기", color=C_FIX)

    # 스위치
    for x, y, c in ((sc, yL, fk.INK), (sc, yC, C_FIX), (sn, yB, fk.INK)):
        ax.add_patch(mp.Circle((x, y), 0.62, facecolor="#ffffff", edgecolor=c, linewidth=1.7, zorder=6))
    line(ax, [(sn - 0.5, yB + 0.25), (sc + 0.55, yL - 0.28)], lw=2.6)
    lo0, lo1 = (sc + 0.55, yC + 0.28), (sn - 0.5, yB - 0.25)          # 점선 지렛대(보정기 쪽)
    line(ax, [lo1, lo0], color=C_FIX, ls=(0, (3, 2.2)), lw=2.0)
    arr(ax, (sn + 0.62, yB), (g["arm"][0], yB))
    block(ax, *g["arm"], yB, "베이스", h=g["hB"])

    # 도착 판정 — 바퀴 오도메트리로 스위치를 넘긴다
    line(ax, [(g["odo"], yB - g["hB"] / 2), (g["odo"], yG)])
    arr(ax, (g["odo"], yG), (g["gate"][1], yG))
    label(ax, g["l_odo"], g["y_odo"], "바퀴 오도메트리")
    block(ax, *g["gate"], yG, "도착 판정", h=g["hG"])
    ys = lo0[1] + (lo1[1] - lo0[1]) * (g["gx"] - lo0[0]) / (lo1[0] - lo0[0])      # 점선 지렛대의 그 자리 높이
    arr(ax, (g["gx"], yG + g["hG"] / 2), (g["gx"], ys - 0.55), ls=(0, (3, 2.2)))
    return g


def draw_system_lanes(ax):
    """블록선도(다듬은 판) — 66 × 21.2 칸(16 픽셀 = 1 칸).

    위 줄은 팔, 가운데 줄은 베이스 명령. 파란 바탕이 제안하는 도달 보정 층 — 도착 판정이 스위치를 넘기면
    베이스 명령이 정책에서 보정기(측정 → 회전)로 바뀐다. 돌려주는 것: 측정 상자 아래 가운데 좌표."""
    import matplotlib.patches as mp
    EDGE, FACE, LW = "#3b4046", "#f1f3f5", 1.3
    ax.set_xlim(0, 66)
    ax.set_ylim(0, 21.2)
    ax.set_aspect("equal")
    ax.axis("off")

    def box(x0, x1, y0, y1, text, edge=EDGE, face=FACE, lw=LW):
        ax.add_patch(mp.FancyBboxPatch((x0 + 0.3, y0 + 0.3), x1 - x0 - 0.6, y1 - y0 - 0.6,
                                       boxstyle="round,pad=0.3,rounding_size=0.95", linewidth=lw,
                                       edgecolor=edge, facecolor=face, zorder=2))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha="center", va="center", fontsize=FS, color=fk.INK,
                linespacing=1.4, zorder=3)

    def go(p0, p1, color=EDGE, ls="-"):
        ax.annotate("", xy=p1, xytext=p0, zorder=4,
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.4, linestyle=ls,
                                    shrinkA=0, shrinkB=0, mutation_scale=13))

    def wire(pts, color=EDGE, ls="-", lw=1.4):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=lw, linestyle=ls, solid_capstyle="round",
                solid_joinstyle="round", zorder=4)

    yARM, yBASE, yFIX = 17.6, 13.4, 4.9                   # 팔 줄 · 정책의 베이스 속도 줄 · 보정기 줄
    # 제안하는 보정 층 — ㄴ 모양 바탕(보정기 + 도착 판정 + 스위치)
    for x0, x1, y0, y1 in ((7, 52, 1.6, 9.8), (39.6, 52, 1.6, 15.4)):
        ax.add_patch(mp.FancyBboxPatch((x0 + 0.5, y0 + 0.5), x1 - x0 - 1, y1 - y0 - 1,
                                       boxstyle="round,pad=0.5,rounding_size=1.2", linewidth=0,
                                       facecolor="#e9f0fd", zorder=1))
    label(ax, 8.4, 8.55, "도달 보정 층", color=C_FIX, ha="left")

    # 정책 — 팔 관절 목표와 베이스 속도를 함께 낸다
    go((0.7, 15.3), (9, 15.3))
    label(ax, 4.7, 16.8, "영상 · 관절")
    box(9, 23, 10.8, 19.8, "모방학습 정책\n(ACT)")
    go((23, yARM), (54, yARM))
    label(ax, 38.5, yARM + 1.5, "팔 관절 목표")
    box(54, 65, 15.4, 19.8, "양팔")
    wire([(23, yBASE), (40.65, yBASE)])
    label(ax, 30.5, yBASE + 1.5, "베이스 속도")

    # 보정기 — 정지한 채 랙 방향 잔차를 재고, 그만큼 회전
    go((0.7, yFIX), (9, yFIX), color=C_FIX)
    label(ax, 4.5, yFIX + 1.5, "RGB-D")
    box(9, 27, 2.7, 7.1, "랙 방향 잔차 측정", edge=C_FIX, face="#ffffff", lw=1.5)
    go((27, yFIX), (30, yFIX), color=C_FIX)
    box(30, 37, 2.7, 7.1, "회전", edge=C_FIX, face="#ffffff", lw=1.5)
    wire([(37, yFIX), (38.4, yFIX), (38.4, 10.6), (40.65, 10.6)], color=C_FIX)

    # 스위치 — 위 접점 = 정책, 아래 접점 = 보정기
    pole, tA, tB = (46.6, 12.0), (41.2, yBASE), (41.2, 10.6)
    wire([(pole[0] - 0.45, pole[1] + 0.1), (tA[0] + 0.5, tA[1] - 0.12)], lw=2.3)
    wire([(pole[0] - 0.45, pole[1] - 0.1), (tB[0] + 0.5, tB[1] + 0.12)], color=C_FIX, ls=(0, (2.6, 2.0)), lw=1.8)
    for (x, y), c in ((tA, EDGE), (tB, C_FIX), (pole, EDGE)):
        ax.add_patch(mp.Circle((x, y), 0.5, facecolor="#ffffff", edgecolor=c, linewidth=1.5, zorder=6))
    go((pole[0] + 0.5, pole[1]), (54, pole[1]))
    box(54, 65, 9.7, 14.3, "베이스")

    # 도착 판정 — 바퀴 오도메트리 적분이 시연 끝점 분포에 들면 스위치를 넘긴다
    wire([(59.5, 9.7), (59.5, yFIX)])
    go((59.5, yFIX), (51, yFIX))
    label(ax, 59.3, 3.0, "바퀴 오도메트리")
    box(41.2, 51, 2.7, 7.1, "도착 판정", edge=C_FIX, face="#ffffff", lw=1.5)
    go((44.6, 7.1), (44.6, 11.2), color=C_FIX, ls=(0, (2.6, 2.0)))
    return (13.0, 2.7)


def method_v1_system():
    fig = fk.figure(1600, 800)
    draw_system(fig.add_axes([0, 0.19, 1, 0.81]), "wide")
    finish(fig, "method_v1_system",
           "그림 M-1. 보정 층의 자리 — 정책(ACT)은 팔 관절 목표와 베이스 속도를 함께 내고, 베이스 속도는 되먹임 없이 그대로 나간다(개방루프). 도착 판정은 바퀴 오도메트리 적분이 "
           "시연 100회 끝점 분포(회전 78.7±2.3° · 전진 1.62±0.10 m) 안에 들면 스위치를 아래로 넘긴다. 그 틱부터 베이스 명령만 보정기(파랑)가 낸다 — 정지한 채 cam_high RGB-D 로 "
           "랙 방향 잔차를 재고, 그만큼 회전하고, 다시 잰다(|잔차| ≤ 1° 또는 5회에 끝). 팔은 처음부터 끝까지 정책이 제어한다. 대상: Trossen Mobile AI(캐스터 지지 차동구동).",
           0.19)


# ───────────────────────── 메소드 v2 — 장면 도식 + 측정 원리 ─────────────────────────
def robot(ax, x, y, heading, color, ls="-", lw=2.0, face="none", L=0.62, W=0.48, z=5):
    """위에서 본 베이스 — 둥근 사각형 + 앞쪽 표시."""
    import matplotlib.patches as mp
    from matplotlib.transforms import Affine2D
    tr = Affine2D().rotate_deg(heading).translate(x, y) + ax.transData
    ax.add_patch(mp.FancyBboxPatch((-L / 2 + 0.05, -W / 2 + 0.05), L - 0.1, W - 0.1, boxstyle="round,pad=0.05",
                                   linewidth=lw, linestyle=ls, edgecolor=color, facecolor=face,
                                   transform=tr, zorder=z))
    ax.add_patch(mp.Polygon([(L / 2 - 0.13, -0.09), (L / 2 - 0.02, 0), (L / 2 - 0.13, 0.09)], closed=True,
                            facecolor=color, edgecolor=color, linewidth=1, transform=tr, zorder=z + 1))


def draw_scene(a, dist=1.6, r_arc=0.575, xlim=(-0.95, 1.78), ylim=(-0.45, 2.72), start=True):
    """위에서 본 이동과 도착 오차 (도식 — 오차 각은 키워 그렸다). 시작이 아래, 책상이 위.

    dist 는 그림에 그리는 전진 거리(m). 1.6 이 실제 값이고, 줄이면 세로로 짧은 판이 된다(축척 아님).
    start=False 면 시작 자세·회전 호를 빼고 도착 자리와 들어오는 화살표만 그린다."""
    import matplotlib.patches as mp

    def unit(th):
        return np.array([np.cos(np.radians(th)), np.sin(np.radians(th))])

    th_ref, e_draw = 90.0, 20.0                           # 목표 방향(책상 정면) · 그림에서 키운 오차 각
    th_pol = th_ref - e_draw
    S = np.zeros(2)
    Pt = dist * unit(th_pol)
    rack = Pt + np.array([0.0, 0.86])
    a.set_xlim(*xlim)
    a.set_ylim(*ylim)
    a.set_aspect("equal")
    a.axis("off")
    # 책상 · 랙
    a.add_patch(mp.Rectangle((Pt[0] - 0.80, Pt[1] + 0.40), 1.6, 0.70, facecolor=fk.PANEL, edgecolor=fk.INK,
                             linewidth=1.5, zorder=1))
    a.add_patch(mp.Rectangle((rack[0] - 0.085, rack[1] - 0.055), 0.17, 0.11, facecolor=fk.INK, edgecolor=fk.INK,
                             zorder=3))
    label(a, rack[0] - 0.14, rack[1], "랙", ha="right", color=fk.INK)
    # 시작 자세 · 이동 경로
    u = unit(th_pol)
    if start:
        robot(a, *S, 0, fk.MUTED, ls=(0, (4, 3)), lw=1.6)
        label(a, -0.62, 0.0, "시작")
        a.add_patch(mp.Arc(S, 2 * r_arc, 2 * r_arc, theta1=0, theta2=th_pol, color=fk.INK, linewidth=1.6, zorder=4))
        tip = r_arc * u
        arr(a, tip + 0.02 * np.array([u[1], -u[0]]), tip, lw=1.6)
        arr(a, (r_arc + 0.085) * u, Pt - 0.40 * u, lw=1.6)
    else:
        arr(a, Pt - 0.74 * u, Pt - 0.40 * u, lw=1.6)
    # 도착 자세 — 정책 끝(주황) · 보정 끝(파랑)
    robot(a, *Pt, th_pol, C_POLICY, lw=2.4)
    robot(a, *Pt, th_ref, C_FIX, lw=2.4)
    for th, c, ln in ((th_pol, C_POLICY, 1.0), (th_ref, C_FIX, 0.78)):
        line(a, [Pt + 0.33 * unit(th), Pt + ln * unit(th)], color=c, ls=(0, (3, 2.2)), lw=1.8)
    a.add_patch(mp.Arc(Pt, 1.16, 1.16, theta1=th_pol, theta2=th_ref, color=fk.INK, linewidth=1.6, zorder=6))
    pe = Pt + 0.71 * unit((th_pol + th_ref) / 2)
    label(a, pe[0], pe[1], "e", color=fk.INK, fs=13, style="italic")
    label(a, Pt[0] + 0.50, Pt[1] - 0.20, "정책 끝", color=C_POLICY_T, ha="left")
    label(a, Pt[0] - 0.42, Pt[1] + 0.06, "보정 끝", color=C_FIX, ha="right")


REF_WIN = (140, 460, 118, 332)                            # 기준 영상의 랙 둘레 창 — 축소 프레임(320×214)과 같은 비


def draw_ref(b, dbg):
    """기준 영상 — 실제 측정 코드가 잡은 랙 덩어리(녹색 테두리)와 아래 모서리 점(녹색 점)."""
    show(b, dbg["gray"])
    b.contour(dbg["comp"].astype(float), levels=[0.5], colors=[C_REF], linewidths=1.6)
    b.plot(dbg["uv"][:, 0], dbg["uv"][:, 1], ".", color="#ffffff", markersize=5.5)
    b.plot(dbg["uv"][:, 0], dbg["uv"][:, 1], ".", color=C_REF, markersize=3.2)
    b.set_xlim(REF_WIN[0], REF_WIN[1])
    b.set_ylim(REF_WIN[3], REF_WIN[2])


def draw_frame(ax, rgb, color, k_ref=0.0):
    """실제 사진(컬러) 위에 그 프레임의 랙 아래 모서리(색 실선)와 기준 방향(검은 점선)을 긋는다."""
    show(ax, rgb)
    draw_edge(ax, rgb.astype(np.float32).mean(-1), color, k_ref)
    ax.set_xlim(0, rgb.shape[1] - 1)
    ax.set_ylim(rgb.shape[0] - 1, 0)


def draw_fit(c, dbg, half_cm, lo_cm, hi_cm):
    """아래 모서리 점을 책상 평면에 내린 것(녹색 점)과 맞춘 직선 — 위에서 본 모양. 회색은 랙 덩어리 점."""
    E, keep, dv = dbg["E"], dbg["keep"], dbg["d"]
    c.plot(-dbg["foot"][::7, 1] * 100, dbg["foot"][::7, 0] * 100, ".", color="#c3c7cb", markersize=2.5, zorder=1)
    c.plot(-E[keep, 1] * 100, E[keep, 0] * 100, "o", color=C_REF, markersize=4.5, zorder=3)
    c0 = E[keep].mean(0)
    p0, p1 = c0 - 0.085 * dv, c0 + 0.085 * dv
    c.plot([-p0[1] * 100, -p1[1] * 100], [p0[0] * 100, p1[0] * 100], color=C_REF, linewidth=2.2, zorder=2)
    c.set_aspect("equal")
    c.set_xlim(-c0[1] * 100 - half_cm, -c0[1] * 100 + half_cm)
    c.set_ylim(c0[0] * 100 + lo_cm, c0[0] * 100 + hi_cm)
    c.set_xlabel("오른쪽 (cm)")
    c.set_ylabel("앞 (cm)")
    c.grid(True, color=fk.GRID, linewidth=0.8)
    c.set_axisbelow(True)


def method_v2_scene():
    fig = fk.figure(1600, 900)
    rep = {t["run"]: t for t in fp.load_trials()}[REP]

    a = fig.add_axes([0.015, 0.185, 0.375, 0.775])       # 600 × 697 픽셀
    draw_scene(a)
    tag(a, "(a)", y=0.955)

    dbg = rack_debug()
    b = fig.add_axes([0.41, 0.585, 0.281, 0.375])         # 450 × 337 픽셀
    draw_ref(b, dbg)
    b.set_xlim(150, 450)
    b.set_ylim(335, 110)
    tag(b, "(b)", x=0.025, y=0.97, va="top", bbox=WHITE_BOX)

    c = fig.add_axes([0.765, 0.64, 0.22, 0.32])
    draw_fit(c, dbg, 10.5, -3.5, 13.7)
    tag(c, "(c)", x=0.04, y=0.96, va="top")

    # ── (d)(e) 정책 끝 · 보정 끝 실제 사진 — 기준 방향(검은 점선) 대 지금의 아래 모서리 ──
    _, pol, fin = cells_rgb(REP)
    for k, (img, col, t) in enumerate(((pol, C_POLICY, "(d)"), (fin, C_FIX, "(e)"))):
        ax = fig.add_axes([0.41 + k * 0.294, 0.195, 0.281, 0.334])    # 450 × 301 픽셀
        draw_frame(ax, img, col, ref_slope())
        tag(ax, t, x=0.025, y=0.97, va="top", bbox=WHITE_BOX)

    finish(fig, "method_v2_scene",
           "그림 M-2. 방법 — (a) 정책이 베이스를 개방루프로 몰아 약 79° 돌고 1.6 m 전진한다. 바퀴 오도메트리로 도착을 판정한 자리(주황)에는 방향 오차 e 가 남고, 보정기가 제자리 회전으로 닫는다(파랑). "
           "위에서 본 도식이며 e 는 키워 그렸다(실측 2~10°). (b) 기준 영상에서 랙을 「책상 평면 위 높이 + 어두운 밝기」로 분리한 덩어리(녹색 테두리)와 아래 모서리 점(녹색 점) — 실제 측정 코드의 출력. "
           f"(c) 그 모서리 점을 책상 평면에 내려 맞춘 직선(위에서 본 모양, 회색은 랙 덩어리 점). 이 직선의 방향을 기준 영상의 것과 견준 각이 잔차 e 다. (d) 정책 끝({rep['policy']:+.2f}°)과 (e) 보정 끝({rep['final']:+.2f}°)의 실제 사진 — "
           f"검은 점선은 기준 방향, 색 실선은 그 프레임의 랙 아래 모서리. 회차 {REP}, PC1 실기 2026-10-29 · (d)(e)의 선은 축소 영상에서 다시 맞춘 설명용(각도 값은 depth 측정).",
           0.165)


# ───────────────────────── 메소드 v4 — 블록선도 + 장면·실제 사진 (v1 + v2) ─────────────────────────
def method_v4_combined():
    import matplotlib
    fig = fk.figure(1600, 910)

    a = fig.add_axes([0.006, 0.6066, 0.66, 0.3725])       # 1056 × 339 픽셀 = 66 × 21.2 칸
    mx, my = draw_system_lanes(a)
    tag(a, "(a)", x=0.004, y=1.0, va="top")
    # 「랙 방향 잔차 측정」 상자의 속 = 아래 줄 (c)(d)(e)
    arr(a, (mx, my), (mx, 0.3), color=C_FIX, ls=(0, (2.6, 2.0)), lw=1.4)

    b = fig.add_axes([0.715, 0.6066, 0.2625, 0.3725])     # 420 × 339 픽셀
    draw_scene(b, dist=1.35, xlim=(-0.70, 1.66), ylim=(0.53, 2.435), start=False)   # 도착 자리만
    tag(b, "(b)", x=0.0, y=1.0, va="top")

    dbg = rack_debug()
    X, W, GAP, Y, H = 0.004, 0.325, 0.0085, 0.157, 0.3824  # 칸 520 × 348 픽셀
    steps = ("책상 평면 위로 솟은 픽셀 (depth)", "랙 분리 · 아래 모서리 검출", "책상 평면에 투영 · 직선 맞춤")
    cellax = []
    for k, (t, text) in enumerate(zip(("(c)", "(d)", "(e)"), steps)):
        ax = fig.add_axes([X + k * (W + GAP), Y, W, H])
        tag(ax, t, x=0.0, y=1.025)
        ax.text(0.088, 1.025, text, transform=ax.transAxes, fontsize=FS_S, color=fk.INK, ha="left", va="bottom")
        cellax.append(ax)
    # (c) depth 조건 — 책상 평면 위 MIN_H~MAX_H 인 픽셀을 기준 영상 위에 파랗게 칠한다(측정 코드의 첫 조건 그대로)
    import rack_pose as rp
    c = cellax[0]
    with np.errstate(invalid="ignore"):
        high = (dbg["rel"] > rp.MIN_H) & (dbg["rel"] < rp.MAX_H)
    base = np.stack([dbg["gray"]] * 3, -1).astype(np.float32)
    tint = np.array(matplotlib.colors.to_rgb(C_FIX), np.float32) * 255
    base[high] = 0.45 * base[high] + 0.55 * tint
    show(c, base.astype(np.uint8))
    c.set_xlim(REF_WIN[0], REF_WIN[1])
    c.set_ylim(REF_WIN[3], REF_WIN[2])
    # (d) 높이 + 어두운 밝기로 분리한 랙 덩어리(녹색 테두리)와 열마다 찾은 아래 모서리 점
    draw_ref(cellax[1], dbg)
    # (e) 모서리 점을 책상 평면에 내려 맞춘 직선
    cellax[2].axis("off")
    x2 = X + 2 * (W + GAP)
    e = fig.add_axes([x2 + 0.042, Y + 0.0709, W - 0.046, H - 0.0709])
    draw_fit(e, dbg, 13.0, -3.5, 12.6)

    finish(fig, "method_v4_combined",
           "그림 M. 방법 — (a) 정책(ACT)은 팔 관절 목표와 베이스 속도를 함께 내고, 베이스 속도는 되먹임 없이 그대로 나간다(개방루프). 도착 판정은 바퀴 오도메트리 적분이 시연 100회 끝점 분포"
           "(회전 78.7±2.3° · 전진 1.62±0.10 m) 안에 들면 스위치를 넘기고, 그 틱부터 베이스 명령만 보정기가 낸다(파란 바탕이 제안하는 도달 보정 층). 팔은 끝까지 정책이 제어한다. "
           "(b) 도착 자리를 위에서 본 도식 — 약 79° 돌고 1.6 m 전진해 도착을 판정한 자리(주황)에 방향 오차 e 가 남고, 보정기가 제자리 회전으로 닫는다(파랑). e 는 키워 그렸다(실측 2~10°). "
           "(c)~(e) 랙 방향 측정 — 특징점 정합 대신 RGB-D 평면 분할과 모서리 직선 맞춤을 쓴다(목표 자세에서 찍은 기준 영상에 실제 측정 코드를 돌린 중간 출력). "
           "(c) depth 로 책상 평면을 찾아 그 위 1~25 cm 로 솟은 픽셀(파랑) — 랙 말고도 depth 잡음이 섞인다. (d) 그 가운데 어두운 픽셀의 가장 큰 덩어리가 랙(녹색 테두리)이고, 열마다 검정에서 흰 책상으로 바뀌는 경계가 아래 모서리 점(녹색 점)이다. "
           "(e) 그 점들의 시선을 책상 평면에 내려 직선을 맞춘다(주성분, 1 cm 밖 점은 빼고 다시 맞춤 · 회색은 랙 덩어리 점). 이 직선의 방향을 기준 영상의 것과 견준 각이 잔차 e 이고, "
           "보정기는 정지한 채 e 를 재고 그만큼 회전하기를 |e| ≤ 1° 또는 5회까지 되풀이한다. PC1 기준 영상 2026-10-29.",
           0.14)


# ───────────────────────── 메소드 v3 — 시간축 ─────────────────────────
def method_v3_timeline():
    import matplotlib.patches as mp
    tr = {t["run"]: t for t in fp.load_trials()}[REP]
    t, th, x, phase = fp.load_ticks(REP)
    i_fire = next(i for i, p in enumerate(phase) if p)
    t_fire, t_end = t[i_fire], t[-1]
    mt = fp.measure_times(t, phase)
    assert len(mt) == len(tr["path"])
    stats = json.load(open(os.path.join(ROOT, "configs", "t01_demo_endpoints.json")))["stats"]

    fig = fk.figure(1600, 930)
    L, R = 0.085, 0.985
    g = fig.add_axes([L, 0.80, R - L, 0.115])
    a1 = fig.add_axes([L, 0.60, R - L, 0.175])
    a2 = fig.add_axes([L, 0.41, R - L, 0.175])
    a3 = fig.add_axes([L, 0.22, R - L, 0.175])

    # 누가 모는가 — 팔은 끝까지 정책, 베이스는 도착 판정 뒤 보정기(측정 ↔ 회전)
    g.barh(1, t_end, left=0, height=0.62, color=C_GREY, edgecolor="none")
    g.barh(0, t_fire, left=0, height=0.62, color=C_GREY, edgecolor="none")
    seg0, cur = t_fire, phase[i_fire]
    for i in range(i_fire + 1, len(t) + 1):
        ph = phase[i] if i < len(t) else None
        if ph != cur:
            t1 = t[i] if i < len(t) else t_end
            if cur in ("settle", "measure", "move"):
                g.barh(0, t1 - seg0, left=seg0, height=0.62, edgecolor="none",
                       color=C_FIX if cur == "move" else C_MEAS)
            seg0, cur = t1, ph
    g.set_yticks([1, 0])
    g.set_yticklabels(["팔", "베이스"], fontsize=FS_S, color=fk.INK)
    g.set_ylim(-0.55, 1.55)
    g.tick_params(axis="y", length=0)
    g.tick_params(axis="x", labelbottom=False, length=0)
    for s in g.spines.values():
        s.set_visible(False)
    g.legend(handles=[mp.Patch(color=C_GREY, label="정책"), mp.Patch(color=C_MEAS, label="보정기 — 측정(정지)"),
                      mp.Patch(color=C_FIX, label="보정기 — 회전")],
             loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, frameon=False, fontsize=FS_S,
             handlelength=1.4, columnspacing=1.8, borderaxespad=0.2)

    g.text(t_fire, 1.62, "도착 판정", ha="center", va="bottom", fontsize=FS_S, color=fk.INK)
    for ax in (a1, a2, a3):
        ax.grid(True, color=fk.GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    for ax in (g, a1, a2, a3):
        ax.set_xlim(-0.3, t_end + 0.3)
        ax.axvline(t_fire, color=fk.INK, linewidth=1.3, linestyle=(0, (4, 3)), zorder=2)

    s = stats["theta_deg_meas"]
    a1.axhspan(s["mean"] - s["std"], s["mean"] + s["std"], color=C_BAND, zorder=0)
    a1.plot(t, th, color=fk.INK, linewidth=2.2)
    a1.set_ylabel("오도 회전 (°)")
    a1.tick_params(labelbottom=False)
    s = stats["x_m_meas"]
    a2.axhspan(s["mean"] - s["std"], s["mean"] + s["std"], color=C_BAND, zorder=0)
    a2.plot(t, x, color=fk.INK, linewidth=2.2)
    a2.set_ylabel("오도 전진 (m)")
    a2.tick_params(labelbottom=False)
    a3.axhspan(-1, 1, color=C_BAND, zorder=0)
    a3.plot(mt, tr["path"], color=C_FIX, linewidth=2.2, marker="o", markersize=9, zorder=3)
    a3.set_ylim(-3.2, 11.5)
    a3.set_ylabel("랙 방향 잔차 (°)")
    a3.set_xlabel("시간 (초)")
    fig.align_ylabels([a1, a2, a3])

    finish(fig, "method_v3_timeline",
           f"그림 M-3. 한 회차의 흐름(회차 {REP}) — 위 띠는 누가 명령을 내는가. 팔은 끝까지 정책이 몰고, 베이스는 도착 판정(세로 점선, {t_fire:.1f}초) 뒤 보정기로 넘어가 「정지해서 측정 → 회전」을 되풀이한다. "
           "도착 판정은 바퀴 오도메트리 적분(가운데 두 칸)이 시연 100회 끝점 분포(녹색 띠, 평균 ± 1σ)에 축마다 들어온 때다. 아래 칸은 보정기가 잰 랙 방향 잔차 — "
           f"회전 {tr['moves']}회에 {tr['path'][0]:+.2f}° → {tr['path'][-1]:+.2f}°, 녹색 띠는 허용 ±1°. PC1 실기 2026-10-29 · 잔차 = cam_high RGB-D 랙 측정(보정에 쓴 센서) · 회전·전진 = 바퀴 오도메트리 적분.",
           0.125)


# ───────────────────────── 실험 v1 — 전후 짝 비교 + 수렴 경로 ─────────────────────────
def paired(ax, trials, fs_num=12.5):
    pol = np.array([t["policy"] for t in trials])
    fin = np.array([t["final"] for t in trials])
    ax.axhspan(-1, 1, color=C_BAND, zorder=0)
    for p, f in zip(pol, fin):
        ax.plot([0, 1], [p, f], color="#c3c7cb", linewidth=1.4, zorder=2)
    ax.plot(np.zeros_like(pol), pol, "o", color=C_POLICY, markersize=9.5, zorder=3)
    ax.plot(np.ones_like(fin), fin, "o", color=C_FIX, markersize=9.5, zorder=3)
    m0, m1 = np.abs(pol).mean(), np.abs(fin).mean()
    ax.plot([-0.07, 0.07], [m0, m0], color=fk.INK, linewidth=3.2, zorder=4)
    ax.plot([0.93, 1.07], [m1, m1], color=fk.INK, linewidth=3.2, zorder=4)
    ax.text(-0.11, m0, f"{m0:.2f}°", ha="right", va="center", fontsize=fs_num, color=fk.INK, fontweight="bold")
    ax.text(1.11, m1, f"{m1:.2f}°", ha="left", va="center", fontsize=fs_num, color=fk.INK, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["정책 끝", "보정 끝"], fontsize=FS_S, color=fk.INK)
    ax.set_xlim(-0.5, 1.5)
    ax.grid(True, axis="y", color=fk.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return m0, m1


def exp_v1_paired():
    trials = trials_used()
    n = len(trials)
    fig = fk.figure(1600, 800)
    a = fig.add_axes([0.07, 0.235, 0.36, 0.70])
    b = fig.add_axes([0.50, 0.235, 0.485, 0.70], sharey=a)
    m0, m1 = paired(a, trials)
    a.set_ylabel("랙 기준 방향 오차 (°)")
    a.set_ylim(-2.4, 10.8)
    tag(a, "(a)", x=0.0, y=1.012)

    b.axhspan(-1, 1, color=C_BAND, zorder=0)
    assert all(tr["status"] == "converged" for tr in trials)
    for tr in trials:
        b.plot(range(len(tr["path"])), tr["path"], color="#9aa0a6", linewidth=1.4, marker="o", markersize=5, zorder=2)
    med = [np.median([abs(tr["path"][k]) for tr in trials if len(tr["path"]) > k]) for k in range(3)]
    b.set_xticks(range(6))
    b.set_xlim(-0.25, 5.35)
    b.set_xlabel("보정 중 측정 번호 (0 = 정책 끝)")
    b.tick_params(labelleft=False)
    b.grid(True, axis="y", color=fk.GRID, linewidth=0.8)
    b.set_axisbelow(True)
    tag(b, "(b)", x=0.0, y=1.012)
    in1 = sum(abs(t["final"]) <= 1.0 for t in trials)
    moves = sorted(t["moves"] for t in trials)
    finish(fig, "exp_v1_paired",
           f"그림 E-1. 실기 {n}회차의 방향 오차 — (a) 정책 끝과 보정 끝(회차마다 선으로 이음, 검은 가로선과 숫자는 |오차| 평균): {m0:.2f}° → {m1:.2f}°, 허용 ±1°(녹색 띠) 안 0/{n} → {in1}/{n}. "
           f"(b) 보정 중 측정값의 경로 — 측정할 때마다 그 잔차만큼 회전한다. 회전 {moves[0]}~{moves[-1]}회(중앙 {np.median(moves):.0f}회)에 띠 안으로 들었고, |잔차| 중앙값은 측정 0·1·2 에서 {med[0]:.1f}° · {med[1]:.1f}° · {med[2]:.1f}°. "
           + SRC + ".",
           0.13)


# ───────────────────────── 실험 v2 — 프레임 겹침 + 분포 ─────────────────────────
def exp_v2_frames():
    trials = trials_used()
    n = len(trials)
    rep = {t["run"]: t for t in trials}[REP]
    imgs = cells_rgb(REP)                                 # 기준(흑백 저장) · 정책 끝 · 보정 끝 실제 사진
    k_ref = ref_slope()
    fig = fk.figure(1600, 860)
    W, H, X0, GAP = 0.3125, 0.389, 0.0155, 0.0155         # 칸 500 × 334 픽셀
    for k, (img, col, t) in enumerate(zip(imgs, (None, C_POLICY, C_FIX), ("(a)", "(b)", "(c)"))):
        ax = fig.add_axes([X0 + k * (W + GAP), 0.585, W, H])
        draw_frame(ax, img, col, k_ref)                   # 측정에 쓰는 랙 아래 모서리 — 기준 방향(점선) 대 그 프레임(실선)
        tag(ax, t, x=0.02, y=0.965, va="top", bbox=WHITE_BOX)

    d = fig.add_axes([0.045, 0.235, 0.94, 0.285])
    pol_y = np.array([t["policy"] for t in trials])
    fin_y = np.array([t["final"] for t in trials])
    rng = np.random.default_rng(0)
    d.axvspan(-1, 1, color=C_BAND, zorder=0)
    jit = {1: 1 + rng.uniform(-0.2, 0.2, n), 0: rng.uniform(-0.2, 0.2, n)}
    for k in range(n):                                    # 회차마다 정책 끝 → 보정 끝을 잇는다
        d.plot([pol_y[k], fin_y[k]], [jit[1][k], jit[0][k]], color="#b7bcc1", linewidth=0.6, zorder=2)
    for y0, v, c, name in ((1, pol_y, C_POLICY, "정책 끝 (보정 전)"), (0, fin_y, C_FIX, "보정 끝")):
        d.plot(v, jit[y0], "o", color=c, markersize=6.5, zorder=3, markeredgecolor="#ffffff", markeredgewidth=0.7,
               label=name)
        m = np.abs(v).mean()
        d.plot([m, m], [y0 - 0.36, y0 + 0.36], color=fk.INK, linewidth=3.0, zorder=4)
    d.legend(loc="lower right", fontsize=FS_S, frameon=False, handletextpad=0.2, borderaxespad=0.6)
    d.set_yticks([])
    d.set_ylim(-0.6, 1.6)
    d.set_xlim(-2.0, 10.6)
    d.set_xticks(range(-2, 11))
    d.set_xlabel("랙 기준 방향 오차 (°)")
    d.grid(True, axis="x", color=fk.GRID, linewidth=0.8)
    d.set_axisbelow(True)
    tag(d, "(d)", x=-0.026, y=1.0, va="top")
    in1 = sum(abs(v) <= 1.0 for v in fin_y)
    finish(fig, "exp_v2_frames",
           f"그림 E-2. 실기 결과 — 대표 회차 {REP} 의 cam_high 실제 사진: (a) 목표 자세에서 찍은 기준 영상, (b) 정책 끝({rep['policy']:+.2f}°), (c) 보정 끝({rep['final']:+.2f}°). "
           "검은 점선은 기준 영상의 랙 아래 모서리 방향, 색 실선은 그 사진의 랙 아래 모서리 — 보정기가 재는 것이 이 둘 사이의 각이다. (b)에서는 벌어져 있고 (c)에서는 포개진다. "
           "랙이 기준보다 옆·위로 치우쳐 남는 것은 닫지 않은 전진·옆 잔차다. "
           f"(d) {n}회차의 방향 오차 — 점 하나가 한 회차, 가는 회색 선이 같은 회차의 정책 끝과 보정 끝을 잇는다. 검은 세로선은 |오차| 평균으로 {np.abs(pol_y).mean():.2f}° → {np.abs(fin_y).mean():.2f}°, "
           f"녹색 띠는 허용 ±1°(안에 든 회차 0/{n} → {in1}/{n}). "
           + SRC + " · 사진은 640×480 의 축소판이고 선은 축소 영상에서 다시 맞춘 설명용(각도 값은 depth 측정), 기준 영상은 흑백으로만 저장돼 있다.",
           0.135)


# ───────────────────────── 실험 v3 — 회차별 전후 + 회전 수 ─────────────────────────
def exp_v3_dumbbell():
    trials = sorted(trials_used(), key=lambda t: -t["policy"])
    n = len(trials)
    xs = np.arange(1, n + 1)
    fig = fk.figure(1600, 820)
    a = fig.add_axes([0.07, 0.42, 0.915, 0.535])
    b = fig.add_axes([0.07, 0.235, 0.915, 0.15], sharex=a)
    a.axhspan(-1, 1, color=C_BAND, zorder=0)
    for x, t in zip(xs, trials):
        a.plot([x, x], [t["policy"], t["final"]], color="#aab0b6", linewidth=2.0, zorder=2)
    a.plot(xs, [t["policy"] for t in trials], "o", color=C_POLICY, markersize=10.5, zorder=3, label="정책 끝")
    a.plot(xs, [t["final"] for t in trials], "o", color=C_FIX, markersize=10.5, zorder=3, label="보정 끝")
    a.legend(loc="upper right", fontsize=FS_S, frameon=False, ncol=2, columnspacing=1.6, handletextpad=0.3)
    a.set_ylabel("랙 기준 방향 오차 (°)")
    a.set_ylim(-2.2, 10.8)
    a.grid(True, axis="y", color=fk.GRID, linewidth=0.8)
    a.set_axisbelow(True)
    a.tick_params(labelbottom=False)
    b.bar(xs, [t["moves"] for t in trials], width=0.62, color=C_FIX)
    b.set_ylabel("회전 수")
    b.set_yticks([0, 2, 4])
    b.set_ylim(0, 5.6)
    b.set_xticks(xs)
    b.set_xlim(0.3, n + 0.7)
    b.set_xlabel("회차 (정책 끝 오차가 큰 순)")
    b.grid(True, axis="y", color=fk.GRID, linewidth=0.8)
    b.set_axisbelow(True)
    fig.align_ylabels([a, b])
    pol = np.array([t["policy"] for t in trials])
    fin = np.array([t["final"] for t in trials])
    in1 = int((np.abs(fin) <= 1.0).sum())
    cs = [float(r["correct_s"]) for r in _rows() if r["run"] not in EXCLUDE]
    mv = [t["moves"] for t in trials]
    finish(fig, "exp_v3_dumbbell",
           f"그림 E-3. 실기 {n}회차의 회차별 결과 — 위: 정책 끝(주황)과 보정 끝(파랑)의 랙 기준 방향 오차. |오차| 평균 {np.abs(pol).mean():.2f}° → {np.abs(fin).mean():.2f}°, 허용 ±1°(녹색 띠) 안 0/{n} → {in1}/{n}. "
           f"아래: 보정에 든 회전 수(중앙 {np.median(mv):.0f}회, 보정 시간 중앙 {np.median(cs):.2f}초) — 처음 오차가 크다고 회전이 더 드는 것은 아니다(2° 미만 회전은 유격·캐스터로 몸체가 덜 돌아 반복이 는다). "
           + SRC + ".",
           0.13)


def _rows():
    import csv
    with open(os.path.join(LOGS, "trials_table_1711-1735.csv")) as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    which = sys.argv[1:] or ["method_v1_system", "method_v2_scene", "method_v3_timeline", "method_v4_combined",
                             "exp_v1_paired", "exp_v2_frames", "exp_v3_dumbbell"]
    for name in which:
        globals()[name]()
    print("완료:", OUT)
