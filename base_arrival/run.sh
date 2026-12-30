#!/usr/bin/env bash
# lerobot_trossen 의 .venv 로 이 레포 스크립트를 돌린다 — 이 레포는 환경을 따로 만들지 않는다.
#   ./run.sh scripts/arrive.py teach --name t01      ./run.sh tests/test_residual.py
set -euo pipefail
LT=${LEROBOT_TROSSEN:-$(cd "$(dirname "$0")/.." && pwd)}
PY=$LT/.venv/bin/python
[ -x "$PY" ] || { echo "없음: $PY — LEROBOT_TROSSEN=<lerobot_trossen 체크아웃> 를 주거나 그 레포에서 uv sync" >&2; exit 1; }
[ -n "${TROSSEN_PC:-}" ] || { echo "TROSSEN_PC 가 비었다 (pc1|pc2) — 카메라 시리얼·depth 배율을 고른다" >&2; exit 1; }
"$PY" -c "import cv2, numpy, pyrealsense2, trossen_slate, lerobot.cameras.realsense" || { echo "$PY 에 필요한 패키지가 없다" >&2; exit 1; }
cd "$(dirname "$0")"
exec "$PY" "$@"
