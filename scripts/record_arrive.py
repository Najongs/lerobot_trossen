#!/usr/bin/env python
"""lerobot-record + 도착 판정(arrival_gate.py). 인자는 lerobot-record 와 같다 — run_policy.sh 가 조립한다.

lerobot_robot_trossen 을 먼저 import 해 그 패치(원핫·루프 주기·회전 예산)가 설치된 뒤에 판정을 감싼다.
"""

import sys
from pathlib import Path

import lerobot_robot_trossen  # noqa: F401  플러그인 패치가 먼저
from lerobot.scripts import lerobot_record

sys.path.insert(0, str(Path(__file__).resolve().parent))
import arrival_gate  # noqa: E402

if not getattr(lerobot_record.record_loop, "__wrapped__", None):
    print("[arrive] ⚠ lerobot_robot_trossen 의 record_loop 패치가 안 보인다 (LEROBOT_LOOP_HZ_LOG=0?) — 회전 예산·루프 주기 로그가 꺼져 있을 수 있다", file=sys.stderr)
arrival_gate.install()
lerobot_record.main()
