#!/usr/bin/env python
"""회차의 cam_high 를 기준 사진과 나란히 — [기준(teach)] [정책 끝 = 도착 판정 틱] [보정 끝 = 마지막 프레임]. 눈으로 어느 자세가 목표에 가까운지 본다.

프레임은 회차 데이터셋 영상(~/.cache/huggingface/lerobot/kiroaiseoul/eval_najy_<회차>/…/cam_high)에서, 틱 번호는 ~/eval_logs/<회차>.arrive.csv
(send_action 한 번 = 영상 한 프레임). 로그의 보정 전·후 랙 yaw 를 글자로 얹는다. 로봇 무접촉.

  ./run.sh scripts/compare_frames.py 1029_1708_base_t01_e100_godom_cyaw …   → outputs/compare/<회차>.png
"""

import csv
import re
import sys
from pathlib import Path

import av
import cv2
import numpy as np

REF = Path("outputs/refs/t01/ref_gray.png")
LOGS = Path.home() / "eval_logs"


def frames(run: str, idx: list[int]) -> list[np.ndarray]:
    f = Path.home() / f".cache/huggingface/lerobot/kiroaiseoul/eval_najy_{run}/videos/observation.images.cam_high/chunk-000/file-000.mp4"
    want, out, last = sorted(set(i for i in idx if i >= 0)), {}, None
    with av.open(str(f)) as c:
        for i, fr in enumerate(c.decode(c.streams.video[0])):
            last = fr.to_ndarray(format="bgr24")
            if i in want:
                out[i] = last
    return [out.get(i, last) for i in idx]  # -1 = 마지막


def label(img, text):
    img = img.copy()
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


def main():
    ref = cv2.cvtColor(cv2.imread(str(REF), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
    out_dir = Path("outputs/compare")
    out_dir.mkdir(parents=True, exist_ok=True)
    for run in sys.argv[1:]:
        rows = list(csv.DictReader((LOGS / f"{run}.arrive.csv").open()))
        fire = next((i for i, r in enumerate(rows) if r["fired"]), None)
        if fire is None:
            print(f"{run}: 도착 판정 없음 — 건너뜀")
            continue
        yaws = re.findall(r"보정 측정 \d+: yaw ([+-]\d+\.\d+)", (LOGS / f"{run}.log").read_text())
        status = re.search(r"보정 (\w+) · 동작 (\d+)", (LOGS / f"{run}.log").read_text())
        before, after = frames(run, [fire, -1])
        tile = np.hstack([label(ref, "ref (target)"),
                          label(before, f"policy end  rack yaw {yaws[0] if yaws else '?'} deg"),
                          label(after, f"corrected  yaw {yaws[-1] if yaws else '?'} deg  {status.group(1) if status else ''} x{status.group(2) if status else ''}")])
        cv2.imwrite(str(out_dir / f"{run}.png"), tile)
        print(f"{run}: 판정 틱 {fire} · 프레임 {len(rows)} · yaw {yaws[0] if yaws else '?'} → {yaws[-1] if yaws else '?'} → {out_dir / f'{run}.png'}")


if __name__ == "__main__":
    main()
