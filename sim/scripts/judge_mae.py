"""판정 스크립트 (스텝별 베이스 MAE) — 1호기 사전등록 규칙(현황판 2026-09-28)에 맞춘 판.

사용: venv/bin/python judge_mae.py <판정이름> <학습 매니페스트> <홀드아웃 매니페스트> <변형=glob> [...]

- 지표: 에피소드마다 base_step_mae (x.vel·θ.vel 스텝별 절대오차 평균), (시드 × 체크포인트) 평균.
- 바닥: 학습 분할의 시간정규화 평균 프로파일을 홀드아웃 길이로 늘려 재생 (1호기 `profile`), 그리고 정지(0).
- 판정: 쌍대 차이가 0.007 미만이면 판정하지 않는다. 95% 부트스트랩도 함께 적는다.
"""
import glob
import os
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THRESH = 0.007
name, tr_man, ho_man, specs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]


def episodes_actions(man_path):
    m = json.loads(Path(man_path).read_text())[0]
    files = sorted(glob.glob(f"{m['root']}/data/**/*.parquet", recursive=True))
    df = pd.concat([pd.read_parquet(f, columns=["episode_index", "action"]) for f in files])
    df = df[df.episode_index.isin(m["episodes"])]
    return {int(e): np.stack(g["action"].to_numpy())[:, 14:16] for e, g in df.groupby("episode_index")}


def floors():
    tr, ho = episodes_actions(tr_man), episodes_actions(ho_man)
    grid = np.linspace(0, 1, 200)
    prof = np.mean([np.stack([np.interp(grid, np.linspace(0, 1, len(a)), a[:, k]) for k in (0, 1)], 1)
                    for a in tr.values()], 0)
    out = {}
    for e, a in ho.items():
        p = np.stack([np.interp(np.linspace(0, 1, len(a)), grid, prof[:, k]) for k in (0, 1)], 1)
        out[e] = (float(np.abs(p - a).mean()), float(np.abs(a).mean()))
    return out


def load(f):
    rows = list(json.loads(Path(f).read_text())["per_dataset"].values())[0]
    return {r["episode"]: r["base_step_mae"] for r in rows}


def boot(d, n=10000):
    m = np.random.default_rng(0).choice(d, (n, len(d))).mean(1)
    return np.percentile(m, [2.5, 97.5])


per_var = {}
lines = [f"# {name} — base_step_mae", ""]
for spec in specs:
    var, pat = spec.split("=", 1)
    files = sorted(glob.glob(pat))
    if not files:
        sys.exit(f"{var}: 파일 없음 ({pat})")
    xs = [load(f) for f in files]
    eps = sorted(xs[0])
    per_var[var] = {e: np.mean([x[e] for x in xs]) for e in eps}
    each = ", ".join(f"{Path(f).stem.replace('_self', '')} {np.mean(list(x.values())):.4f}" for f, x in zip(files, xs))
    lines.append(f"- **{var}** {np.mean(list(per_var[var].values())):.4f} (파일 {len(files)}개) — {each}")

fl = floors()
eps = sorted(next(iter(per_var.values())))
prof = np.mean([fl[e][0] for e in eps])
still = np.mean([fl[e][1] for e in eps])
lines += ["", f"바닥 (같은 {len(eps)} 에피소드): 평균 프로파일 **{prof:.4f}** · 정지 {still:.4f}", ""]
for var, d in per_var.items():
    v = np.mean(list(d.values()))
    lines.append(f"- {var}: 바닥 대비 {(v / prof - 1) * 100:+.1f}%")
lines += ["", f"쌍대 비교 (A − B, 같은 에피소드, 95% 부트스트랩, 문턱 {THRESH}):", "```"]
vs = list(per_var)
for i, a in enumerate(vs):
    for b in vs[i + 1:]:
        d = np.array([per_var[a][e] - per_var[b][e] for e in eps])
        lo, hi = boot(d)
        if abs(d.mean()) < THRESH:
            verdict = "문턱 미만 — 판정 안 함"
        elif hi < 0:
            verdict = f"{a} 가 낫다"
        elif lo > 0:
            verdict = f"{b} 가 낫다"
        else:
            verdict = "구간이 0 을 포함"
        lines.append(f"{a:>6} − {b:<6} {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  {verdict}")
lines.append("```")
text = "\n".join(lines)
print(text)
(Path(os.environ.get("JUDGE_OUT", ".")) / f"judgeM_{name}.md").write_text(text + "\n")
