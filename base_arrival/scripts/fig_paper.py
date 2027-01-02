#!/usr/bin/env python3
"""논문 그림 4장 — 10/29 PC1 실기 21회차(`data/eval_logs_1029_pc1/`)에서 그린다.

    uv run --with matplotlib --with numpy python3 scripts/fig_paper.py

출력: exp/19_base_arrival/figs/fig{1..4}_*.png (긴 변 1600 픽셀).
그림 안 글자는 최소로 하고, 설명은 그림 아래 캡션에 넣는다 (소유자 2026-12-12).
수치 출처: 잔차 = 랙 기준 cam_high RGB-D(보정에 쓴 센서, 독립 측정 아님) ·
θ·x = 바퀴 오도메트리 적분 — `exp/19_base_arrival/RESULT.md` 와 같은 원본.
글씨 규칙은 figkit(claude-dotfiles/common/bin/figkit.py)이 저장 시점에 검사한다.
"""
import csv
import os
import re
import sys

# figkit — 세션 설정 폴더 또는 claude-dotfiles 에서 찾는다
for _cand in (
    os.path.join(os.environ.get("CLAUDE_CONFIG_DIR", ""), "bin"),
    os.path.expanduser("~/NAJY/claude-dotfiles/common/bin"),
    os.path.expanduser("~/NAS/claude-dotfiles/common/bin"),
    "/data/public/NAS/claude-dotfiles/common/bin",
):
    if _cand and os.path.isfile(os.path.join(_cand, "figkit.py")):
        sys.path.insert(0, _cand)
        break
import figkit as fk  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(ROOT, "data", "eval_logs_1029_pc1")
FIGS = os.path.join(ROOT, "..", "exp", "19_base_arrival", "figs")
OUT = FIGS
os.makedirs(OUT, exist_ok=True)

C_POLICY = "#d97706"   # 정책 끝(보정 전) — 주황
C_FIX = "#2563eb"      # 보정 — 파랑
C_BAND = "#dcefe2"     # 허용 ±1° 띠


def caption(fig, text):
    """그림 아래 캡션 — 설명은 그림 안 대신 여기에."""
    fig.text(0.03, 0.008, text, fontsize=10, color=fk.MUTED, va="bottom", linespacing=1.65)


def load_trials():
    """회차 집계 — run, 정책 끝 yaw, 보정 끝 yaw, 상태, 경로(측정 yaw 열)."""
    rows = []
    with open(os.path.join(LOGS, "trials_table_1711-1735.csv")) as f:
        for r in csv.DictReader(f):
            path = [float(x) for x in re.findall(r"[+-]?\d+\.\d+", r["path"])]
            rows.append(dict(run=r["run"], policy=float(r["policy_yaw_deg"]),
                             final=float(r["final_yaw_deg"]), status=r["status"],
                             moves=int(r["moves"]), path=path))
    return rows


def load_ticks(run):
    """한 회차의 틱 기록 — t, 오도 θ·x, 보정 단계."""
    p = os.path.join(LOGS, f"1029_{run}_base_t01_e100_godom_cyaw.arrive.csv")
    with open(p) as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["t_s"]) for r in rows])
    th = np.array([float(r["meas_theta_deg"]) if r["meas_theta_deg"] else np.nan for r in rows])
    x = np.array([float(r["meas_x_m"]) if r["meas_x_m"] else np.nan for r in rows])
    phase = [r["correct"] for r in rows]
    return t, th, x, phase


def measure_times(t, phase):
    """measure 단계 묶음의 끝 시각 — i번째가 보정 측정 i."""
    out, cur = [], None
    for i, ph in enumerate(phase):
        if ph == "measure":
            cur = t[i]
        elif cur is not None:
            out.append(cur)
            cur = None
    if cur is not None:
        out.append(cur)
    return out


def fig1_overview():
    """방법 개요 도식 — 상자 세 개와 화살표만, 설명은 캡션에."""
    import matplotlib.patches as mp
    fig = fk.figure(1600, 540)
    ax = fig.add_axes([0, 0.22, 1, 0.78])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 26)
    ax.axis("off")

    def box(cx, w, title, sub, edge=fk.INK, face="#f4f5f6"):
        ax.add_patch(mp.FancyBboxPatch((cx - w / 2, 5), w, 17,
                                       boxstyle="round,pad=0.6", linewidth=1.6,
                                       edgecolor=edge, facecolor=face))
        ax.text(cx, 18.2, title, ha="center", va="center",
                fontsize=12.5, fontweight="bold", color=fk.INK)
        ax.text(cx, 10.6, sub, ha="center", va="center",
                fontsize=10.5, color=fk.INK, linespacing=1.55)

    def arrow(x0, x1, label, color=fk.INK):
        ax.annotate("", xy=(x1, 11.5), xytext=(x0, 11.5),
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.8))
        ax.text((x0 + x1) / 2, 13.5, label, ha="center", va="bottom",
                fontsize=10, color=fk.MUTED)

    box(14.5, 25, "모방학습 정책 (ACT)", "팔 관절 목표 +\n베이스 속도 (개방루프)")
    box(50, 25, "도착 판정", "바퀴 오도메트리 적분이\n시연 끝점 띠에 들면 잠금")
    box(85.5, 25, "루프 안 보정기", "랙 잔차 측정 · 회전 ·\n재측정 반복", edge=C_FIX, face="#eef3fd")
    arrow(27.3, 37.2, "베이스 속도")
    arrow(62.8, 72.7, "베이스만 전환", color=C_FIX)
    caption(fig, "그림 1. 보정 층 구성 — 이동은 정책에 맡기고, 도착 판정 틱부터 베이스 명령만 보정기로 넘긴다. 팔은 끝까지 정책이 제어하고 회전만 닫는다(허용 1° · 최대 5회).\n"
                 "시연 끝점 띠 = 시연 100회 끝점 분포(회전 78.7±2.3° · 전진 1.62±0.10 m), 축별 잠금. 대상: Trossen Mobile AI(캐스터 지지 차동구동) · task01 「랙으로 이동」.")
    fk.save(fig, os.path.join(OUT, "fig1_overview.png"))


def fig2_timeline(run="1718"):
    """대표 회차 타임라인 — 오도 θ·x 와 보정 구간의 랙 잔차 측정."""
    trials = {r["run"]: r for r in load_trials()}
    tr = trials[run]
    t, th, x, phase = load_ticks(run)
    i_fire = next(i for i, p in enumerate(phase) if p)   # 정책 → 보정 전환 틱
    t_fire = t[i_fire]
    mt = measure_times(t, phase)
    assert len(mt) == len(tr["path"]), (len(mt), len(tr["path"]))

    fig, axes = fk.subplots(3, 1, width_px=1600, height_px=1150, sharex=True)
    for ax in axes:
        ax.axvspan(0, t_fire, color="#f4f5f6", zorder=0)
        ax.axvspan(t_fire, t[-1], color="#eef3fd", zorder=0)
        ax.axvline(t_fire, color=fk.MUTED, linewidth=1.2, linestyle="--")
        ax.grid(True, color=fk.GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    axes[0].plot(t, th, color=fk.INK, linewidth=2)
    axes[0].set_ylabel("바퀴 오도 회전 θ (°)")
    axes[1].plot(t, x, color=fk.INK, linewidth=2)
    axes[1].set_ylabel("바퀴 오도 전진 x (m)")

    c = axes[2]
    c.axhspan(-1, 1, color=C_BAND, zorder=0)
    c.axhline(0, color=fk.GRID, linewidth=1)
    c.plot(mt, tr["path"], color=C_FIX, linewidth=2, marker="o", markersize=9, zorder=3)
    c.set_ylabel("랙 기준 방향 잔차 (°)")
    c.set_xlabel("에피소드 시작부터 시간 (초)")
    c.set_ylim(-3.2, 12)
    caption(fig, f"그림 2. 대표 회차({run}) 타임라인 — 점선이 도착 판정(두 축 모두 시연 끝점 띠 안), 이후 파란 바탕 구간은 베이스만 보정기로 전환된다(팔은 정책 그대로).\n"
                 f"아래: 랙 기준 방향 잔차가 회전 {tr['moves']}회 · 약 10초에 {tr['path'][0]:+.2f}°에서 {tr['path'][-1]:+.2f}°로 닫혔다. 녹색 띠는 허용 ±1°.\n"
                 "PC1 실기 2026-10-29 · 잔차 = 보정에 쓴 랙 측정(cam_high RGB-D, 독립 측정 아님) · θ·x = 바퀴 오도메트리 적분.")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.17, hspace=0.12)
    fk.save(fig, os.path.join(OUT, "fig2_timeline.png"))


def fig3_before_after():
    """21회차 정책 끝 → 보정 끝 잔차 짝 비교(기울기 그림)."""
    trials = load_trials()
    pol = np.array([t["policy"] for t in trials])
    fin = np.array([t["final"] for t in trials])
    fig, ax = fk.subplots(width_px=1600, height_px=950)
    ax.axhspan(-1, 1, color=C_BAND, zorder=0)
    ax.axhline(0, color=fk.GRID, linewidth=1)
    for p, f in zip(pol, fin):
        ax.plot([0, 1], [p, f], color="#c3c7cb", linewidth=1.4, zorder=2)
    ax.plot(np.zeros_like(pol), pol, "o", color=C_POLICY, markersize=10, zorder=3)
    ax.plot(np.ones_like(fin), fin, "o", color=C_FIX, markersize=10, zorder=3)
    mp_, mf = np.abs(pol).mean(), np.abs(fin).mean()
    ax.plot([-0.045, 0.045], [mp_, mp_], color=C_POLICY, linewidth=3.5, zorder=4)
    ax.plot([0.955, 1.045], [mf, mf], color=C_FIX, linewidth=3.5, zorder=4)
    ax.text(-0.065, mp_, f"{mp_:.2f}°", ha="right", va="center", fontsize=11.5,
            color=fk.INK, fontweight="bold")
    ax.text(1.065, mf, f"{mf:.2f}°", ha="left", va="center", fontsize=11.5,
            color=fk.INK, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["정책 끝 (보정 전)", "보정 끝"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-2.5, 11)
    ax.set_ylabel("랙 기준 방향 오차 (°)")
    ax.grid(True, axis="y", color=fk.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    caption(fig, "그림 3. 정책 끝과 보정 끝의 랙 기준 방향 오차(21회차, 회차마다 선으로 연결, 짧은 가로선은 |오차| 평균) — 평균 5.80° → 0.55°, 1° 안 0/21 → 20/21. 녹색 띠는 허용 ±1°.\n"
                 "PC1 실기 2026-10-29, 회차 1711–1735 중 21회(코드 97b1a20) · 오차 = 보정에 쓴 랙 측정(cam_high RGB-D, 독립 측정 아님).")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.16)
    fk.save(fig, os.path.join(OUT, "fig3_before_after.png"))


def fig4_convergence():
    """보정 수렴 경로 — 측정 번호 대 잔차, 21회차."""
    trials = load_trials()
    fig, ax = fk.subplots(width_px=1600, height_px=950)
    ax.axhspan(-1, 1, color=C_BAND, zorder=0)
    ax.axhline(0, color=fk.GRID, linewidth=1)
    hl = {"1718": C_FIX, "1721": C_POLICY}
    for tr in trials:
        xs = range(len(tr["path"]))
        if tr["run"] in hl:
            ax.plot(xs, tr["path"], color=hl[tr["run"]], linewidth=2.6, marker="o",
                    markersize=8, zorder=3)
        else:
            ax.plot(xs, tr["path"], color="#b7bcc1", linewidth=1.3, marker="o",
                    markersize=5, zorder=2)
    ax.plot([], [], color="#b7bcc1", linewidth=1.3, marker="o", markersize=5, label="그 밖 19회차")
    ax.plot([], [], color=C_FIX, linewidth=2.6, marker="o", markersize=8, label="회차 1718")
    ax.plot([], [], color=C_POLICY, linewidth=2.6, marker="o", markersize=8, label="회차 1721 (미수렴)")
    ax.legend(loc="upper right", fontsize=10.5, frameon=False)
    ax.set_xlabel("측정 번호")
    ax.set_ylabel("랙 기준 방향 잔차 (°)")
    ax.set_xticks(range(6))
    ax.set_xlim(-0.2, 5.4)
    ax.grid(True, axis="y", color=fk.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    caption(fig, "그림 4. 보정 수렴 경로(21회차) — 측정 0이 정책 끝이고, 측정마다 그 잔차만큼 회전한다. 회전 2~5회(중앙 3회)에 허용 ±1°(녹색 띠) 안에 들었다.\n"
                 "2° 미만 회전은 유격·캐스터로 몸체가 안 돌 때가 잦아 반복이 늘어난다(예: 회차 1718 의 −1.27° → −1.25° → −1.10°). 회차 1721 만 5회 상한에서 −1.13°로 미수렴.\n"
                 "PC1 실기 2026-10-29 · 잔차 = 보정에 쓴 랙 측정(cam_high RGB-D, 독립 측정 아님).")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.97, bottom=0.2)
    fk.save(fig, os.path.join(OUT, "fig4_convergence.png"))


def fig7_control_loop():
    """보정기 제어 블록선도 — 카메라 바깥 루프 + 바퀴 오도 안쪽 루프."""
    import matplotlib.patches as mp
    fig = fk.figure(1600, 780)
    ax = fig.add_axes([0, 0.24, 1, 0.76])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 37)
    ax.set_aspect("equal")
    ax.axis("off")

    def block(x0, x1, cy, lines, edge=fk.INK, face="#f4f5f6", h=7.5):
        ax.add_patch(mp.FancyBboxPatch((x0, cy - h / 2), x1 - x0, h,
                                       boxstyle="round,pad=0.45", linewidth=1.6,
                                       edgecolor=edge, facecolor=face))
        ax.text((x0 + x1) / 2, cy, lines, ha="center", va="center",
                fontsize=10.5, color=fk.INK, linespacing=1.5)

    def arr(p0, p1, label=None, color=fk.INK, dy=1.3, ls="-"):
        ax.annotate("", xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.7,
                                    linestyle=ls, shrinkA=0, shrinkB=0))
        if label:
            ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + dy, label,
                    ha="center", va="bottom", fontsize=10, color=fk.MUTED)

    def line(pts, color=fk.INK):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=1.7, solid_capstyle="round")

    CY = 23          # 본 루프 줄
    SY = 7.5         # 피드백(측정) 줄
    # 합산점
    ax.add_patch(mp.Circle((15, CY), 1.5, facecolor="white", edgecolor=fk.INK, linewidth=1.6))
    ax.text(13.2, CY + 1.9, "+", fontsize=12, color=fk.INK, ha="center")
    ax.text(16.6, CY - 3.6, "−", fontsize=12, color=fk.INK, ha="center")

    arr((3, CY), (13.5, CY), "기준 랙 자세", dy=1.1)
    arr((16.5, CY), (24, CY))
    ax.text(18.3, CY + 1.2, "잔차 e", ha="center", va="bottom", fontsize=10, color=fk.MUTED)
    block(24, 40, CY, "회전 명령\nθ = e")
    arr((40, CY), (46, CY))
    block(46, 64, CY, "회전 실행\n(바퀴 오도로 정지)", edge=C_FIX, face="#eef3fd")
    arr((64, CY), (70, CY))
    block(70, 84, CY, "베이스\n(캐스터 차동구동)")
    arr((84, CY), (97, CY), "도달 자세", dy=1.1)
    # 안쪽 루프 — 베이스 → 회전 실행 (바퀴 오도메트리)
    line([(77, CY - 3.75 - 0.45), (77, CY - 8.5), (55, CY - 8.5)])
    arr((55, CY - 8.5), (55, CY - 3.75 - 0.45), color=fk.INK)
    ax.text(66, CY - 10.3, "바퀴 오도메트리", ha="center", fontsize=10, color=fk.MUTED)
    # 바깥 루프 — 도달 자세 → 랙 측정 → 합산점(−)
    line([(92, CY), (92, SY), (66, SY)])
    block(42, 66, SY, "랙 자세 측정 — cam_high RGB-D\n(정지 상태에서만)", h=6.5)
    line([(42, SY), (15, SY)])
    arr((15, SY), (15, CY - 1.5), color=fk.INK)
    # 종료 조건
    block(24, 40, 33, "|e| ≤ 1° 또는 5회\n→ 종료 · 베이스 잠금", h=6, face="#ffffff")
    ax.plot([21.5, 21.5], [CY, 33], color=fk.INK, linewidth=1.7, linestyle="--")
    arr((21.5, 33), (24 - 0.45, 33), ls="--")
    caption(fig, "그림 7. 도착 판정 뒤의 보정 제어 루프 — 바깥 루프는 cam_high RGB-D 로 랙 자세를 재서 기준과의 잔차 e 를 얻고(측정은 정지 상태에서만), 잔차만큼 회전 명령을 낸다.\n"
                 "안쪽 루프는 바퀴 오도메트리 적분이 명령 각에 닿으면 정지한다. 캐스터·유격 때문에 한 번의 회전은 명령보다 적게 돌 수 있고, 그 몫은 바깥 루프의 재측정·재회전이 흡수한다\n"
                 "(실기 21회차에서 반복 2~5회). |e| ≤ 1° 이거나 5회가 되면 종료하고 베이스를 잠근다. 전진·옆 잔차는 측정만 하고 닫지 않는다.")
    fk.save(fig, os.path.join(OUT, "fig7_control_loop.png"))


def fig8_method(run="1718"):
    """메소드 통합 그림 — (a) 단계 전환 · (b) 보정 제어 루프 · (c) 랙 yaw 측정 원리."""
    import matplotlib.patches as mp
    from PIL import Image

    fig = fk.figure(1600, 1250)

    def block(ax, x0, x1, cy, lines, edge=fk.INK, face="#f4f5f6", h=10, fs=10.5):
        ax.add_patch(mp.FancyBboxPatch((x0, cy - h / 2), x1 - x0, h,
                                       boxstyle="round,pad=0.45", linewidth=1.6,
                                       edgecolor=edge, facecolor=face))
        ax.text((x0 + x1) / 2, cy, lines, ha="center", va="center",
                fontsize=fs, color=fk.INK, linespacing=1.5)

    def arr(ax, p0, p1, label=None, color=fk.INK, dy=1.2, ls="-"):
        ax.annotate("", xy=p1, xytext=p0,
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.7,
                                    linestyle=ls, shrinkA=0, shrinkB=0))
        if label:
            ax.text((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + dy, label,
                    ha="center", va="bottom", fontsize=10, color=fk.MUTED)

    def line(ax, pts, color=fk.INK, ls="-"):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=1.7, linestyle=ls, solid_capstyle="round")

    # ── (a) 단계 전환 ─────────────────────────────────────────
    a = fig.add_axes([0.02, 0.72, 0.96, 0.23])
    a.set_xlim(0, 100)
    a.set_ylim(-2, 18)
    a.axis("off")
    a.set_title("(a) 이동 단계의 전환", fontsize=11.5, color=fk.INK, loc="left", pad=6)
    block(a, 2, 27, 8, "모방학습 정책 (ACT)\n베이스 속도 (개방루프)", h=11)
    block(a, 37, 63, 8, "도착 판정\n오도 적분 ∈ 시연 끝점 띠", h=11)
    block(a, 73, 98, 8, "루프 안 보정기\n회전만 닫음", edge=C_FIX, face="#eef3fd", h=11)
    arr(a, (27.5, 8), (36.5, 8), "베이스 속도", dy=1.6)
    arr(a, (63.5, 8), (72.5, 8), "베이스만 전환", color=C_FIX, dy=1.6)
    a.text(68, 0.0, "팔은 끝까지 정책이 제어", ha="center", va="bottom", fontsize=10, color=fk.MUTED)

    # ── (b) 보정 제어 루프 ────────────────────────────────────
    b = fig.add_axes([0.02, 0.17, 0.57, 0.47])
    b.set_xlim(0, 100)
    b.set_ylim(0, 64.5)
    b.set_aspect("equal")
    b.axis("off")
    b.set_title("(b) 보정 제어 루프 — 회전(yaw)만 닫는다", fontsize=11.5, color=fk.INK, loc="left", pad=6)
    CY = 40
    b.add_patch(mp.Circle((10, CY), 1.7, facecolor="white", edgecolor=fk.INK, linewidth=1.6))
    b.text(7.9, CY + 2.2, "+", fontsize=12, color=fk.INK, ha="center")
    b.text(11.9, CY - 4.4, "−", fontsize=12, color=fk.INK, ha="center")
    arr(b, (1, CY), (8.3, CY))
    b.text(4.5, CY + 1.4, "기준", ha="center", va="bottom", fontsize=10, color=fk.MUTED)
    arr(b, (11.7, CY), (17, CY))
    b.text(12.9, CY + 1.4, "e", ha="center", va="bottom", fontsize=10, color=fk.MUTED)
    block(b, 17, 34, CY, "회전 명령\nθ = e", h=12)
    arr(b, (34, CY), (39, CY))
    block(b, 39, 58, CY, "회전 실행\n(오도 정지)", edge=C_FIX, face="#eef3fd", h=12)
    arr(b, (58, CY), (63, CY))
    block(b, 63, 78, CY, "베이스", h=12)
    arr(b, (78, CY), (92, CY))
    b.text(85, CY + 1.4, "도달 자세", ha="center", va="bottom", fontsize=10, color=fk.MUTED)
    line(b, [(70.5, CY - 6.45), (70.5, CY - 13), (48.5, CY - 13)])
    arr(b, (48.5, CY - 13), (48.5, CY - 6.45))
    b.text(59.5, CY - 15.5, "바퀴 오도메트리", ha="center", va="top", fontsize=10, color=fk.MUTED)
    line(b, [(87, CY), (87, 9), (64, 9)])
    block(b, 30, 64, 9, "랙 yaw 측정 — cam_high RGB-D\n(정지 상태에서만)", h=11, fs=10)
    line(b, [(30, 9), (10, 9)])
    arr(b, (10, 9), (10, CY - 1.7))
    block(b, 17, 40, 58, "|e| ≤ 1° 또는 5회 → 종료", h=7, face="#ffffff", fs=10)
    b.plot([15.3, 15.3], [CY, 58], color=fk.INK, linewidth=1.7, linestyle="--")
    arr(b, (15.3, 58), (16.55, 58), ls="--")

    # ── (c) 랙 yaw 측정 원리 — 실제 프레임의 아래 모서리 ──────
    c = fig.add_axes([0.63, 0.17, 0.35, 0.47])
    c.axis("off")
    c.set_title("(c) 랙 yaw = 아래 모서리의 기울기", fontsize=11.5, color=fk.INK, loc="left", pad=6)
    grid = np.asarray(Image.open(os.path.join(FIGS, "results_1029_pc1_grid.jpg")).convert("L"),
                      dtype=np.float32)
    runs = [r["run"] for r in load_trials()]
    i = runs.index(run)
    img = grid[i * 240 + 26:(i + 1) * 240, 320:640]      # 정책 끝 칸 (글자 띠 제거)
    c.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="bilinear")
    # 랙 아래 모서리: 어두운 열이 연속으로 이어진 덩어리(랙)에서 열마다 가장 아래 점 → 직선 맞춤
    m = np.zeros(img.shape, bool)
    m[20:140, 60:260] = img[20:140, 60:260] < 70
    counts = m.sum(axis=0)
    runs, start = [], None
    for x in range(321):
        on = x < 320 and counts[x] > 5
        if on and start is None:
            start = x
        if not on and start is not None:
            runs.append((start, x - 1))
            start = None
    def bottoms(r):
        return np.array([np.nonzero(m[:, x])[0].max() for x in range(r[0], r[1] + 1)], float)
    # 아래 점이 ROI 경계(139)에 닿은 덩어리는 책상 뒤 틈 — 랙이 아니다
    runs = [r for r in runs if bottoms(r).max() < 139]
    c0, c1 = max(runs, key=lambda r: counts[r[0]:r[1] + 1].sum())
    xs = np.arange(c0, c1 + 1, dtype=float)
    ys = bottoms((c0, c1))
    good = np.abs(ys - np.median(ys)) < 12
    k, b0 = np.polyfit(xs[good], ys[good], 1)
    x0, x1 = c0 - 30, c1 + 30
    xm, ym = (x0 + x1) / 2, k * (x0 + x1) / 2 + b0
    c.plot([x0, x1], [k * x0 + b0, k * x1 + b0], color=C_POLICY, linewidth=3)
    c.plot([x0, x1], [ym, ym], color="#15803d", linewidth=2, linestyle="--")
    c.text(xm + 46, ym + 18, "yaw", fontsize=11, color=fk.INK, ha="center", fontweight="bold",
           bbox=dict(facecolor="white", edgecolor="none", pad=2))

    caption(fig, "그림 M. 방법 — (a) 정책이 베이스를 개방루프로 몰고, 바퀴 오도메트리 적분이 시연 100회 끝점 분포 띠(회전 78.7±2.3° · 전진 1.62±0.10 m)에 들면 축별로 잠가\n"
                 "도착을 판정하며, 그 틱부터 베이스 명령만 같은 프로세스의 보정기로 넘어간다(팔은 정책 그대로). (b) 보정기는 정지 상태에서 cam_high RGB-D 로 랙 yaw 잔차 e 를\n"
                 "재서 그만큼 회전하고, 회전은 바퀴 오도메트리 적분으로 정지한다. 캐스터·유격으로 덜 돈 몫은 재측정·재회전이 흡수하며(실기 반복 2~5회), |e| ≤ 1° 또는 5회에\n"
                 "종료하고 베이스를 잠근다. 전진·옆 잔차는 측정만 한다. (c) yaw = 랙(검은 덩어리) 영상 아래 모서리를 책상 평면에 투영한 직선(주황 실선)이 기준 프레임의 수평(녹색 점선)과\n"
                 f"이루는 각. 사진은 회차 {run} 정책 끝(+9.69°), 모서리 선은 이 그림에서 어두운 픽셀로 다시 맞춘 설명용(실제 측정은 depth 투영).")
    fk.save(fig, os.path.join(OUT, "fig8_method.png"))


if __name__ == "__main__":
    fig1_overview()
    fig2_timeline()
    fig3_before_after()
    fig4_convergence()
    fig7_control_loop()
    fig8_method()
    print("완료:", OUT)
