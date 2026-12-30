# CLAUDE.md

task01 이동 단계 끝의 도달 오차를 cam_high RGB-D 로 닫는 보정 층 연구 레포. 개요·실험 순서는 `README.md`.

- 실행은 `./run.sh <스크립트>` (lerobot_trossen 의 `.venv` 를 쓴다, `TROSSEN_PC` 필수). 이 레포에 환경을 따로 만들지 않는다.
- **실기 안전**: `arrive.py correct`·`base_turn.py`·`base_drive.py`(dry-run 제외)는 베이스를 움직인다. 사용자가 그 회차를 허락했을 때만 실행하고,
  그 밖에는 명령을 만들어 넘긴다. `eval_najy.sh`(정책 실행)는 항상 사용자에게 넘긴다. 정책 eval 과 보정 스크립트를 동시에 띄우지 않는다(cam_high·베이스 시리얼 공유).
- 수치는 출처를 붙인다: 바퀴 오도(`basevel`)인지, VO 인지, 마커인지. 보정에 쓴 VO 와 평가용 마커를 섞지 않는다.
- `scripts/` 의 복사본은 lerobot_trossen 에서 왔다(README 「출처」). 고치면 이 레포가 정본이 된다 — 양쪽을 같이 고치지 말고 여기만 고친다.
- 공용 계정(`trossen-ai`)이다: 레포 단위 git user 는 Najongs noreply 로 설정돼 있다. `git add` 는 파일 명시, `outputs/` 는 커밋하지 않는다. push 는 사용자 승인 후.
- 커밋 메시지: 한국어 `타입(범위): 제목`.
