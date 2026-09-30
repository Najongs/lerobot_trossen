"""채점 분배기 — 채점 작업을 빈 GPU 들에 나눠 올린다 (한 장에 몰리지 않게).

사용: venv/bin/python eval_pool.py jobs.txt [--per-gpu 4] [--min-free-mb 6000] [--gpus 0,1,2,3]
jobs.txt 한 줄: <체크포인트 pretrained_model 경로> <매니페스트> <출력 json> [에피소드 수=40]
  - 체크포인트가 아직 없으면 생길 때까지 기다렸다가(저장 완료 여유 60초) 올린다.
  - 출력 json 이 이미 있으면 건너뛴다.
  - GPU 는 여유 메모리가 min-free-mb 이상이고 이 분배기가 올린 작업이 per-gpu 미만일 때만 쓴다
    (학습이 도는 GPU 는 여유 메모리로 자연히 걸러진다).
끝나면 비어 있는 결과 파일을 보고한다. 종료 조건은 프로세스 목록이 아니라 파일로 본다 (pgrep 자기 매칭 사고, PLAN 09-30).
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

REPO = "/home/sandia/NAJY/trossen-ai-simulation"
PY = "/home/sandia/NAJY/runs/venv/bin/python"

ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("--per-gpu", type=int, default=4)
ap.add_argument("--min-free-mb", type=int, default=6000)
ap.add_argument("--gpus", default="0,1,2,3")
a = ap.parse_args()
gpus = [int(g) for g in a.gpus.split(",")]

jobs = []
for line in Path(a.jobs).read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    parts = line.split()
    jobs.append({"ckpt": parts[0], "man": parts[1], "out": parts[2], "ne": parts[3] if len(parts) > 3 else "40"})


def free_mb():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    return {int(i): int(t) - int(u) for i, t, u in (l.split(", ") for l in q.strip().splitlines())}


running = {}   # Popen -> (gpu, job)
pending = [j for j in jobs if not Path(j["out"]).exists()]
seen = {}
env = {**os.environ, "HF_HOME": "/home/sandia/NAJY/runs/hf", "HF_HUB_OFFLINE": "1",
       "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
print(f"{time.strftime('%F %T')} 작업 {len(jobs)}개, 남은 것 {len(pending)}개", flush=True)
while pending or running:
    for p in [p for p in running if p.poll() is not None]:
        g, j = running.pop(p)
        print(f"{time.strftime('%F %T')} 끝 gpu{g} rc={p.returncode} {Path(j['out']).name}", flush=True)
    fm = free_mb()
    load = {g: sum(1 for gg, _ in running.values() if gg == g) for g in gpus}
    for j in list(pending):
        if not Path(j["ckpt"]).is_dir():
            continue
        seen.setdefault(j["ckpt"], time.time())
        if time.time() - seen[j["ckpt"]] < 60:
            continue
        cand = [g for g in gpus if load[g] < a.per_gpu and fm.get(g, 0) >= a.min_free_mb]
        if not cand:
            break
        g = min(cand, key=lambda x: (load[x], -fm[x]))
        txt = open(j["out"].replace(".json", ".txt"), "w")
        p = subprocess.Popen([PY, "scripts/eval_rollout.py", "--checkpoint", j["ckpt"], "--manifest", j["man"],
                              "--episodes", j["ne"], "--exec", "30", "--seed", "0", "--self-base", "--out", j["out"]],
                             cwd=REPO, env={**env, "CUDA_VISIBLE_DEVICES": str(g)},
                             stdout=txt, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        running[p] = (g, j); pending.remove(j); load[g] += 1; fm[g] -= 2500
        print(f"{time.strftime('%F %T')} 시작 gpu{g} {Path(j['out']).name}", flush=True)
    time.sleep(20)

bad = [j["out"] for j in jobs if not Path(j["out"]).exists()
       or not sum(len(v) for v in json.loads(Path(j["out"]).read_text())["per_dataset"].values())]
print(f"{time.strftime('%F %T')} 전부 끝. 비었거나 없는 결과: {bad or '없음'}", flush=True)
