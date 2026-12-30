#!/usr/bin/env python
"""``lerobot-record`` with temporal ensembling bolted onto SmolVLA.

SmolVLA executes a whole action chunk open-loop (``n_action_steps=50``, i.e. 1.67 s at
30 Hz) and only then re-queries. Consecutive chunks disagree at the seam, and the arm
jitters there. ACT solves this by re-querying every step and averaging the overlapping
predictions (Zhao et al. 2023, Algorithm 2), but lerobot 0.4.1 only wires that into ACT --
``temporal_ensemble_coeff`` does nothing on SmolVLA.

This script reuses lerobot's own ``ACTTemporalEnsembler`` (it is policy-agnostic) and swaps
SmolVLA's queue-based ``select_action`` for an ensembling one, then hands over to the stock
record entry point. Nothing in lerobot or in the checkpoint is modified.

The cost is real: the policy now runs once per control step instead of once per 50, so the
inference budget at 30 Hz is 33 ms. The script reports the measured rate on exit -- if it
cannot keep up, lower the control fps or fall back to ``--policy.n_action_steps``.

Usage (same arguments as lerobot-record, plus one)::

    uv run python scripts/record_ensemble.py \
        --ensemble.coeff=0.01 \
        --robot.type=mobileai_robot ... --policy.path=...

``--ensemble.every=N`` predicts once every N control steps instead of every step, blending the
overlapping chunks in between. Per-step inference is what makes plain ensembling unusable
here: SmolVLA needs ~170 ms on this hardware against a 33 ms budget at 30 Hz (measured), so
the control loop starves. With ``every=10`` the inference load matches ``n_action_steps=10``
while still averaging the overlap, which is where the jitter comes from. ``every=1`` is the
textbook behaviour.

``--ensemble.plugin=<module>`` force-imports a module that registers a robot/teleop type, for
setups where lerobot's ``lerobot_robot_*`` name-scan does not find it.

``--ensemble.coeff`` follows ACT's convention: positive weighs *older* predictions more
(0.01 is the published default), 0 weighs them equally, negative favours the newest. Heavily
favouring new predictions undoes the point of action chunking.
"""

import logging
import sys
import time
from pathlib import Path

# lerobot 의 register_third_party_devices() 는 sys.path 를 훑어 lerobot_robot_* / lerobot_camera_* /
# lerobot_teleoperator_* 패키지를 찾아 임포트한다. 콘솔 스크립트(lerobot-record)로 실행할 때와 달리
# `python scripts/record_ensemble.py` 는 sys.path[0] 이 scripts/ 라 프로젝트 루트에 있는 플러그인이
# 안 잡히고, --robot.type=mobileai_robot 이 "invalid choice" 로 거부된다. 루트를 먼저 얹는다.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import ACTION
from lerobot.utils.import_utils import register_third_party_devices
from lerobot.utils.utils import init_logging
import lerobot.scripts.lerobot_record as lerobot_record


def _pop_arg(name: str, default: str) -> str:
    """Remove ``--name=value`` (or ``--name value``) from argv; draccus rejects unknowns."""
    for i, arg in enumerate(sys.argv):
        if arg == name and i + 1 < len(sys.argv):
            value = sys.argv[i + 1]
            del sys.argv[i : i + 2]
            return value
        if arg.startswith(f"{name}="):
            del sys.argv[i]
            return arg.split("=", 1)[1]
    return default


class _Stats:
    __slots__ = ("calls", "total_s", "worst_s")

    def __init__(self):
        self.calls = 0
        self.total_s = 0.0
        self.worst_s = 0.0

    def report(self) -> str:
        if not self.calls:
            return "정책 추론이 한 번도 호출되지 않았다"
        avg = self.total_s / self.calls
        return (
            f"추론 {self.calls}회 · 평균 {avg * 1000:.1f} ms (최악 {self.worst_s * 1000:.1f} ms)"
            f" -> 지속 가능한 제어 주파수 약 {1 / avg:.0f} Hz"
        )


def _merge(ens: ACTTemporalEnsembler, actions: torch.Tensor) -> None:
    """Fold a freshly predicted chunk into the running ensemble.

    ``ACTTemporalEnsembler.update`` assumes exactly one action was consumed since the last
    call, so its shapes line up as (chunk-1) against (chunk-1). Predicting every N steps
    leaves the buffer N shorter than that, hence this generalised merge over the overlap.
    Both the buffer and the new chunk start at the same timestep, so they align at the head.
    """
    ens.ensemble_weights = ens.ensemble_weights.to(device=actions.device)
    ens.ensemble_weights_cumsum = ens.ensemble_weights_cumsum.to(device=actions.device)

    if ens.ensembled_actions is None:
        ens.ensembled_actions = actions.clone()
        ens.ensembled_actions_count = torch.ones(
            (actions.shape[1], 1), dtype=torch.long, device=actions.device
        )
        return

    overlap = min(ens.ensembled_actions.shape[1], actions.shape[1])
    count = ens.ensembled_actions_count[:overlap]
    head = ens.ensembled_actions[:, :overlap]
    head = head * ens.ensemble_weights_cumsum[count - 1]
    head = head + actions[:, :overlap] * ens.ensemble_weights[count]
    head = head / ens.ensemble_weights_cumsum[count]

    ens.ensembled_actions = torch.cat([head, actions[:, overlap:]], dim=1)
    ens.ensembled_actions_count = torch.cat(
        [
            torch.clamp(count + 1, max=ens.chunk_size),
            torch.ones(
                (actions.shape[1] - overlap, 1), dtype=torch.long, device=actions.device
            ),
        ]
    )


def _pop(ens: ACTTemporalEnsembler) -> torch.Tensor:
    """Consume the action for the current timestep."""
    action = ens.ensembled_actions[:, 0]
    ens.ensembled_actions = ens.ensembled_actions[:, 1:]
    ens.ensembled_actions_count = ens.ensembled_actions_count[1:]
    return action


def install(coeff: float, every: int = 1) -> _Stats:
    """Replace SmolVLA's chunk queue with a temporal ensembler."""
    stats = _Stats()
    original_reset = SmolVLAPolicy.reset

    def reset(self):
        original_reset(self)
        self._ensembler = ACTTemporalEnsembler(coeff, self.config.chunk_size)
        self._ensembler.reset()
        self._steps_since_predict = 0

    @torch.no_grad()
    def select_action(self, batch, noise=None):
        # Same preamble as the original: normalise inputs and refresh the observation queues.
        self.eval()
        batch = self._prepare_batch(batch)
        from lerobot.policies.utils import populate_queues

        self._queues = populate_queues(self._queues, batch, exclude_keys=[ACTION])

        if getattr(self, "_ensembler", None) is None:
            self._ensembler = ACTTemporalEnsembler(coeff, self.config.chunk_size)
            self._ensembler.reset()
            self._steps_since_predict = 0

        # Predict only when the buffer is due (or empty), then serve from the blend.
        due = (
            self._ensembler.ensembled_actions is None
            or self._ensembler.ensembled_actions.shape[1] == 0
            or self._steps_since_predict >= every
        )
        if due:
            started = time.perf_counter()
            actions = self._get_action_chunk(batch, noise)  # (batch, chunk, action_dim)
            elapsed = time.perf_counter() - started
            stats.calls += 1
            stats.total_s += elapsed
            stats.worst_s = max(stats.worst_s, elapsed)

            # The ensembler is sized for chunk_size; a policy returning more would silently
            # misalign the weights, so keep only what it expects.
            chunk = self.config.chunk_size
            if actions.shape[1] != chunk:
                actions = actions[:, :chunk]
            _merge(self._ensembler, actions)
            self._steps_since_predict = 0

        self._steps_since_predict += 1
        return _pop(self._ensembler)

    SmolVLAPolicy.reset = reset
    SmolVLAPolicy.select_action = select_action
    return stats


def _report_registered() -> None:
    """Log which robot/teleop types the parser will accept, so a missing plugin is obvious."""
    try:
        from lerobot.robots.config import RobotConfig
        from lerobot.teleoperators.config import TeleoperatorConfig

        for label, cls in (("robot", RobotConfig), ("teleop", TeleoperatorConfig)):
            names = sorted(cls.get_known_choices())
            logging.info(f"등록된 {label}.type: {', '.join(names) if names else '(없음)'}")
    except Exception as exc:  # pragma: no cover - 진단용이라 실패해도 진행한다
        logging.debug(f"등록 목록을 읽지 못했다: {exc}")


def main() -> None:
    coeff = float(_pop_arg("--ensemble.coeff", "0.01"))
    every = max(1, int(_pop_arg("--ensemble.every", "1")))
    extra = _pop_arg("--ensemble.plugin", "")
    init_logging()

    # main() 안에서도 호출되지만, 여기서 먼저 부르고 결과를 찍어 둔다 -- 플러그인이 안 잡힌 채
    # 파서가 돌면 "invalid choice: 'mobileai_robot'" 만 나와서 원인을 알기 어렵다.
    register_third_party_devices()
    if extra:
        import importlib

        importlib.import_module(extra)
        logging.info(f"추가 플러그인 임포트: {extra}")
    _report_registered()

    stats = install(coeff, every)
    cadence = "매 제어 스텝마다" if every == 1 else f"{every} 스텝마다"
    logging.info(
        f"temporal ensembling 활성화 (coeff={coeff}, every={every}). 정책을 {cadence} 호출하고 "
        "겹치는 청크를 가중 평균한다. every 를 키우면 추론 부하가 그만큼 줄어든다."
    )
    try:
        lerobot_record.main()
    finally:
        logging.info(stats.report())


if __name__ == "__main__":
    main()
