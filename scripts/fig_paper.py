#!/usr/bin/env python3
"""논문 그림 4장 — 10/29 PC1 실기 21회차(`data/eval_logs_1029_pc1/`)에서 그린다.

    uv run --with matplotlib --with numpy python3 scripts/fig_paper.py

출력: docs/figures/fig{1..4}_*.png (긴 변 1600 픽셀, 사이트 업로드 크기 그대로).
수치 출처: yaw = 랙 기준 cam_high RGB-D(보정에 쓴 센서, 독립 측정 아님) ·
θ·x = 바퀴 오도메트리 적분 — `docs/results_1029_pc1.md` 와 같은 원본.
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
OUT = os.path.join(ROOT, "docs", "figures")
os.makedirs(OUT, exist_ok=True)

C_POLICY = "#d97706"   # 정책 끝(보정 전) — 주황
C_FIX = "#2563eb"      # 보정 — 파랑
SRC = ("출처: Trossen PC1 실기 2026-10-29 · 21회차(1711–1735, 코드 97b1a20)\n"
       "yaw = 랙 기준 cam_high RGB-D(보정에 쓴 센서, 독립 측정 아님) · θ·x = 바퀴 오도메트리 적분")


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
    """방법 개요 도식."""
    import matplotlib.patches as mp
    fig = fk.figure(1600, 760)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 47.5)
    ax.axis("off")
    fig.suptitle("정책은 그대로 두고, 이동 단계 끝에서 베이스 명령만 넘겨받아 남은 회전 오차를 닫는다",
                 x=0.03, y=0.96, ha="left")

    def box(cx, cy, w, h, title, lines, edge=fk.INK, face="#f4f5f6"):
        ax.add_patch(mp.FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                       boxstyle="round,pad=0.6", linewidth=1.6,
                                       edgecolor=edge, facecolor=face))
        ax.text(cx, cy + h / 2 - 3.2, title, ha="center", va="top",
                fontsize=12, fontweight="bold", color=fk.INK)
        ax.text(cx, cy + h / 2 - 8.5, "\n".join(lines), ha="center", va="top",
                fontsize=10.5, color=fk.INK, linespacing=1.5)

    def arrow(x0, x1, y, label=None, color=fk.INK):
        ax.annotate("", xy=(x1, y), xytext=(x0, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.8))
        if label:
            ax.text((x0 + x1) / 2, y + 2.4, label, ha="center", va="bottom",
                    fontsize=10, color=fk.MUTED)

    y = 24
    box(14.5, y, 25, 26, "모방학습 정책 (ACT)",
        ["카메라·관절 입력", "팔 관절 목표 +", "베이스 속도 명령", "(개방루프 — 실제", "이동량은 안 본다)"])
    box(50, y, 27, 26, "도착 판정 (odom)",
        ["바퀴 오도메트리 적분이", "시연 100회 끝점 분포", "(회전 78.7±2.3° ·", "전진 1.62±0.10 m) 띠에", "들면 그 축을 잠근다"])
    box(85.5, y, 25, 26, "루프 안 보정기",
        ["cam_high RGB-D 로", "랙 기준 잔차 측정 →", "잔차만큼 회전 → 재측정", "(허용 1° · 최대 5회)"],
        edge=C_FIX, face="#eef3fd")
    arrow(27.3, 36.2, y, "베이스 속도")
    arrow(63.8, 72.7, y, "판정 틱부터\n베이스만 전환", color=C_FIX)
    ax.text(14.5, 6.5, "팔은 끝까지 정책이 제어한다", ha="center", fontsize=10.5,
            color=fk.MUTED, fontweight="bold")
    ax.text(85.5, 6.5, "회전만 닫는다 — 앞뒤·옆 잔차는 기록만", ha="center",
            fontsize=10.5, color=fk.MUTED, fontweight="bold")
    ax.text(1.5, 1.2, "대상: Trossen Mobile AI (캐스터 지지 차동구동) · task01 「랙으로 이동」 ≈90° 회전 + 1.6 m 전진",
            fontsize=10, color=fk.MUTED)
    fk.save(fig, os.path.join(OUT, "fig1_overview.png"))


def fig2_timeline(run="1718"):
    """대표 회차 타임라인 — 오도 θ·x 와 보정 구간의 랙 yaw 측정."""
    trials = {r["run"]: r for r in load_trials()}
    tr = trials[run]
    t, th, x, phase = load_ticks(run)
    # 정책 → 보정 전환 시각 = 첫 settle
    i_fire = next(i for i, p in enumerate(phase) if p)
    t_fire = t[i_fire]
    mt = measure_times(t, phase)
    assert len(mt) == len(tr["path"]), (len(mt), len(tr["path"]))

    fig, axes = fk.subplots(3, 1, width_px=1600, height_px=1200, sharex=True)
    fig.suptitle(f"도착 판정 뒤 회전 {tr['moves']}회 · 10초 안에 방향 오차 "
                 f"{tr['path'][0]:+.2f}°가 {tr['path'][-1]:+.2f}°로 닫혔다\n(회차 {run}, PC1 2026-10-29 실기)",
                 x=0.03, ha="left")
    for ax in axes:
        ax.axvspan(0, t_fire, color="#f4f5f6", zorder=0)
        ax.axvspan(t_fire, t[-1], color="#eef3fd", zorder=0)
        ax.grid(True, color=fk.GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    a = axes[0]
    a.plot(t, th, color=fk.INK, linewidth=2)
    a.set_ylabel("바퀴 오도 회전 θ (°)")
    a.text(t_fire / 2, 8, "정책 구간", ha="center", fontsize=11, color=fk.MUTED, fontweight="bold")
    a.text((t_fire + t[-1]) / 2, 8, "보정 구간 (베이스만 전환)", ha="center",
           fontsize=11, color=C_FIX, fontweight="bold")
    a.axvline(t_fire, color=fk.MUTED, linewidth=1.2, linestyle="--")
    a.annotate("도착 판정 — 두 축 모두\n시연 끝점 띠 안", xy=(t_fire, 42), xytext=(t_fire - 1.2, 55),
               fontsize=10, color=fk.INK, ha="right",
               arrowprops=dict(arrowstyle="-|>", color=fk.MUTED))

    b = axes[1]
    b.plot(t, x, color=fk.INK, linewidth=2)
    b.set_ylabel("바퀴 오도 전진 x (m)")
    b.axvline(t_fire, color=fk.MUTED, linewidth=1.2, linestyle="--")

    c = axes[2]
    c.axhspan(-1, 1, color="#dcefe2", zorder=0)
    c.axhline(0, color=fk.GRID, linewidth=1)
    c.plot(mt, tr["path"], color=C_FIX, linewidth=2, marker="o", markersize=9, zorder=3)
    for tm, yv in zip(mt, tr["path"]):
        c.annotate(f"{yv:+.2f}", xy=(tm, yv), xytext=(0, 11), textcoords="offset points",
                   ha="center", fontsize=10, color=fk.INK)
    c.text(0.3, 0.0, "허용 ±1°", ha="left", va="center", fontsize=10, color="#14532d", fontweight="bold")
    c.set_ylabel("랙 기준 방향 잔차 yaw (°)")
    c.set_xlabel("에피소드 시작부터 시간 (초)")
    c.set_ylim(-3.2, 12)
    c.axvline(t_fire, color=fk.MUTED, linewidth=1.2, linestyle="--")
    fig.text(0.03, 0.004, SRC.replace(" · 21회차(1711–1735, 코드 97b1a20)", f" · 회차 {run}"),
             fontsize=10, color=fk.MUTED, va="bottom")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.885, bottom=0.11, hspace=0.12)
    fk.save(fig, os.path.join(OUT, "fig2_timeline.png"))


def fig3_before_after():
    """21회차 정책 끝 → 보정 끝 yaw 짝 비교(기울기 그림)."""
    trials = load_trials()
    pol = np.array([t["policy"] for t in trials])
    fin = np.array([t["final"] for t in trials])
    fig, ax = fk.subplots(width_px=1600, height_px=1000)
    fig.suptitle("랙 기준 회전 보정이 정책 끝 방향 오차 평균 5.80°를 0.55°로 줄였다\n"
                 "1° 안 0/21 → 20/21 (실기 21회차)", x=0.03, ha="left")
    ax.axhspan(-1, 1, color="#dcefe2", zorder=0)
    ax.axhline(0, color=fk.GRID, linewidth=1)
    for p, f in zip(pol, fin):
        ax.plot([0, 1], [p, f], color="#c3c7cb", linewidth=1.4, zorder=2)
    ax.plot(np.zeros_like(pol), pol, "o", color=C_POLICY, markersize=10, zorder=3)
    ax.plot(np.ones_like(fin), fin, "o", color=C_FIX, markersize=10, zorder=3)
    mp_, mf = np.abs(pol).mean(), np.abs(fin).mean()
    ax.plot([-0.045, 0.045], [mp_, mp_], color=C_POLICY, linewidth=3.5, zorder=4)
    ax.plot([0.955, 1.045], [mf, mf], color=C_FIX, linewidth=3.5, zorder=4)
    ax.text(-0.06, mp_, f"|yaw| 평균 {mp_:.2f}°", ha="right", va="center",
            fontsize=11.5, color=fk.INK, fontweight="bold")
    ax.text(1.06, mf + 0.55, f"|yaw| 평균 {mf:.2f}°", ha="left", va="center",
            fontsize=11.5, color=fk.INK, fontweight="bold")
    ax.text(1.06, 2.1, "허용 ±1°", fontsize=10.5, color="#14532d", fontweight="bold")
    ax.text(0, 11.0, f"범위 +{pol.min():.2f} ~ +{pol.max():.2f}°", ha="center",
            fontsize=10.5, color=fk.MUTED)
    ax.text(1, 11.0, f"범위 {fin.min():+.2f} ~ {fin.max():+.2f}°", ha="center",
            fontsize=10.5, color=fk.MUTED)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["정책 끝 (보정 전)", "보정 끝"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-2.5, 12)
    ax.set_ylabel("랙 기준 방향 오차 yaw (°)")
    ax.grid(True, axis="y", color=fk.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.text(0.03, 0.004, SRC, fontsize=10, color=fk.MUTED, va="bottom")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.135)
    fk.save(fig, os.path.join(OUT, "fig3_before_after.png"))


def fig4_convergence():
    """보정 수렴 경로 — 측정 번호 대 yaw, 21회차."""
    trials = load_trials()
    fig, ax = fk.subplots(width_px=1600, height_px=1000)
    fig.suptitle("회전–재측정 반복 2~5회(중앙 3회)에 잔차가 ±1° 안으로\n"
                 "2° 미만 회전이 잘 안 도는 회차가 반복을 늘렸다 (21회차)", x=0.03, ha="left")
    ax.axhspan(-1, 1, color="#dcefe2", zorder=0)
    ax.axhline(0, color=fk.GRID, linewidth=1)
    hl = {"1718": (C_FIX, "회차 1718 — 큰 회전은 한 번에, 1.3° 회전이 두 번 제자리"),
          "1721": (C_POLICY, "회차 1721 — 5회 상한에서 −1.13° (유일한 미수렴)")}
    for tr in trials:
        xs = range(len(tr["path"]))
        if tr["run"] in hl:
            col, _ = hl[tr["run"]]
            ax.plot(xs, tr["path"], color=col, linewidth=2.6, marker="o", markersize=8, zorder=3)
        else:
            ax.plot(xs, tr["path"], color="#b7bcc1", linewidth=1.3, marker="o",
                    markersize=5, zorder=2)
    ax.plot([], [], color="#b7bcc1", linewidth=1.3, marker="o", markersize=5, label="그 밖 19회차")
    for run, (col, lab) in hl.items():
        ax.plot([], [], color=col, linewidth=2.6, marker="o", markersize=8, label=lab)
    ax.legend(loc="upper right", fontsize=10.5, frameon=False)
    ax.text(5.08, 0.0, "허용 ±1°", fontsize=10.5, color="#14532d", fontweight="bold", va="center")
    ax.set_xlabel("랙 기준 측정 번호 (0 = 정책 끝, 이후 측정마다 그 잔차만큼 회전)")
    ax.set_ylabel("랙 기준 방향 잔차 yaw (°)")
    ax.set_xticks(range(6))
    ax.set_xlim(-0.2, 5.75)
    ax.grid(True, axis="y", color=fk.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.text(0.03, 0.004, SRC, fontsize=10, color=fk.MUTED, va="bottom")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.87, bottom=0.145)
    fk.save(fig, os.path.join(OUT, "fig4_convergence.png"))


if __name__ == "__main__":
    fig1_overview()
    fig2_timeline()
    fig3_before_after()
    fig4_convergence()
    print("완료:", OUT)
