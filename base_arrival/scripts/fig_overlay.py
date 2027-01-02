#!/usr/bin/env python3
"""겹침(오버레이) 그림 — 기준·정책 끝·보정 끝 cam_high 프레임을 한 장에 포갠다.

    uv run --with matplotlib --with numpy --with pillow python3 scripts/fig_overlay.py

원천: `exp/19_base_arrival/figs/results_1029_pc1_grid.jpg` (21행 × [기준|정책 끝|보정 끝], 칸 320×240 —
PC1 원본 outputs/compare/<회차>.png 의 축소판). 더 높은 해상도가 필요하면 PC1 에서
같은 배치로 다시 뽑아 바꿔 넣는다.

겹침 방식: 기준 프레임을 청록(G+B), 비교 프레임을 빨강(R) 채널에 넣는다 —
겹치는 곳은 회색, 기준에만 있으면 청록, 비교 프레임에만 있으면 빨강으로 보인다.
출력: exp/19_base_arrival/figs/fig5_overlay_1718.png · fig6_overlay_all.png
"""
import csv
import os
import sys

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
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "..", "exp", "19_base_arrival", "figs")
OUT = FIGS
GRID = os.path.join(FIGS, "results_1029_pc1_grid.jpg")
RUNS = []  # 그리드 행 순서 = 집계 CSV 순서
with open(os.path.join(ROOT, "data", "eval_logs_1029_pc1", "trials_table_1711-1735.csv")) as f:
    rows_csv = list(csv.DictReader(f))
    RUNS = [r["run"] for r in rows_csv]
YAWS = {r["run"]: (float(r["policy_yaw_deg"]), float(r["final_yaw_deg"])) for r in rows_csv}

CELL_W, CELL_H, TEXT_H = 320, 240, 26   # 칸 크기, 위쪽 글자 띠(잘라낸다)
C_REF, C_POLICY, C_FIX = "#15803d", "#d97706", "#2563eb"


def cells(run):
    """그리드에서 그 회차의 [기준, 정책 끝, 보정 끝] 흑백 칸 (글자 띠 제거)."""
    a = np.asarray(Image.open(GRID).convert("L"), dtype=np.float32)
    i = RUNS.index(run)
    row = a[i * CELL_H:(i + 1) * CELL_H]
    return [row[TEXT_H:, j * CELL_W:(j + 1) * CELL_W] for j in range(3)]


def norm_to(ref, img):
    """비교 프레임의 평균 밝기를 기준에 맞춘다 — 노출 차이로 색이 치우치지 않게."""
    return np.clip(img * (ref.mean() / max(img.mean(), 1.0)), 0, 255)


def overlay(ref, img):
    """기준 = 청록(G+B) · 비교 = 빨강(R). 겹치면 회색."""
    img = norm_to(ref, img)
    out = np.stack([img, ref, ref], axis=-1)
    return out.astype(np.uint8)


def zoom(img, y0=30, y1=190, x0=90, x1=310):
    """랙 둘레 확대 — 겹침 결과를 가까이 본다 (이 그리드의 고정 창)."""
    return img[y0:y1, x0:x1]


def caption(fig, text):
    fig.text(0.03, 0.008, text, fontsize=10, color=fk.MUTED, va="bottom", linespacing=1.65)


def panel(ax, img, title=None):
    ax.imshow(img, interpolation="bilinear")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=10.5, color=fk.INK, pad=4)


def fig5(run="1718"):
    ref, pol, fin = cells(run)
    fig, axes = fk.subplots(2, 3, width_px=1600, height_px=900)
    panel(axes[0][0], np.stack([ref] * 3, -1).astype(np.uint8), "기준 (teach)")
    panel(axes[0][1], np.stack([pol] * 3, -1).astype(np.uint8), f"정책 끝 ({YAWS[run][0]:+.2f}°)")
    panel(axes[0][2], np.stack([fin] * 3, -1).astype(np.uint8), f"보정 끝 ({YAWS[run][1]:+.2f}°)")
    panel(axes[1][0], overlay(ref, pol), "기준 + 정책 끝")
    panel(axes[1][1], overlay(ref, fin), "기준 + 보정 끝")
    panel(axes[1][2], zoom(overlay(ref, fin)), "기준 + 보정 끝 (확대)")
    caption(fig, f"그림 5. 대표 회차({run})의 cam_high 프레임 겹침 — 아래: 기준을 청록, 비교 프레임을 빨강에 넣어 어긋난 곳만 색이 남는다. 정책 끝({YAWS[run][0]:+.2f}°)은 책상\n"
                 f"모서리까지 틀어져 있고, 보정 끝({YAWS[run][1]:+.2f}°)은 방향(모서리 기울기)이 포개진다. 랙 위치가 옆으로 남는 것은 닫지 않은 전진·옆 잔차.\n"
                 "PC1 실기 2026-10-29 · 각도 = 보정에 쓴 랙 측정(cam_high RGB-D, 독립 측정 아님) · 원본 640×480 의 320×240 축소판.")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.14, wspace=0.03, hspace=0.1)
    fk.save(fig, os.path.join(OUT, f"fig5_overlay_{run}.png"))


def fig6():
    fig, axes = fk.subplots(3, 7, width_px=1600, height_px=800)
    for k, run in enumerate(RUNS):
        ax = axes[k // 7][k % 7]
        ref, pol, fin = cells(run)
        panel(ax, overlay(ref, fin))
        ax.text(10, 30, run, fontsize=10, color="#ffffff",
                bbox=dict(facecolor=fk.INK, edgecolor="none", pad=2))
    caption(fig, "그림 6. 21회차 전부의 「기준 + 보정 끝」 겹침 — 기준을 청록, 보정 끝 프레임을 빨강에 넣었다. 책상 모서리 방향은 전 회차에서 포개지고(회전 보정),\n"
                 "랙 위치의 좌우 어긋남은 닫지 않은 전진·옆 잔차로 남는다. PC1 실기 2026-10-29, 회차 1711–1735 중 21회 · 원본 640×480 의 320×240 축소판.")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.17, wspace=0.03, hspace=0.06)
    fk.save(fig, os.path.join(OUT, "fig6_overlay_all.png"))


if __name__ == "__main__":
    fig5()
    fig6()
    print("완료:", OUT)
