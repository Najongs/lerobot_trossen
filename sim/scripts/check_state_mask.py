"""체크포인트 전처리기에서 state 칸 마스크(`mask_state_dims`, 기본 그리퍼 6·13)가 실제로 걸리는지 확인 (§94.22).

1) 저장된 normalizer safetensors 의 observation.state std[dims] 가 유한 ≥ 1e7(= STATE_MASK_STD 1e8; bf16 은 1.0014e8 로 통과,
   fp16 에서 inf 면 저장본 손상으로 FAIL), 나머지 칸은 전부 유한·양수·< 1e3
2) 전처리기를 체크포인트에서 그대로 로드해(로봇 PC·채점 도구와 같은 길) 마스크 칸만 다른 두 state 를 정규화 →
   마스크 칸 |Δ| < 1e-6, 팔 칸은 평소처럼 다름
dims 는 체크포인트 옆 `multi_manifest.json`(허브 업로드는 같은 폴더, 로컬 학습은 런 루트)의 `mask_state_dims` 에서 읽는다
— 매니페스트가 없으면 **FAIL**(추측하지 않는다, codex 10/08). 20스텝 스모크처럼 사본이 안 생긴 경우만 `--dims 6,13` 로 명시.
⚠️ 한계(codex 10/08): normalizer step 만 직접 부른다 — 로봇 PC 의 `lerobot_record → from_pretrained → TaskOneHotStep → normalizer`
전체 파이프라인·실제 14D 입력·패치 순서는 이 도구가 재지 않는다(그 경로가 체크포인트 통계를 그대로 쓴다는 것은 코드 리뷰로만 확인).
⚠️ 이것은 「마스크가 걸렸나」 만 증명한다. 모델이 영상으로 그리퍼를 배웠는지는 `gripper_open_check` 의
**교환 안 한** 개방 재현율과 오검출로만 보인다(교환 재현율은 마스크가 걸리면 정의상 0 효과 — 동어반복).
사용: python scripts/check_state_mask.py <pretrained_model 디렉터리>   (학습 venv·로봇 venv 둘 다; lerobot 코어만 import)
"""
import glob
import json
import sys
from pathlib import Path

from safetensors.torch import load_file

args = [a for a in sys.argv[1:] if not a.startswith("--dims")]
explicit = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--dims=")), None)
ckpt = Path(args[0])
dims, src = None, None
if explicit:
    dims, src = sorted(int(x) for x in explicit.split(",")), "--dims (명시)"
for cand in (() if explicit else (ckpt / "multi_manifest.json", ckpt.parents[2] / "multi_manifest.json" if len(ckpt.parents) > 2 else None)):
    if cand is not None and cand.exists():
        entries = json.loads(cand.read_text())
        e0 = entries[0] if isinstance(entries, list) else entries
        if e0.get("mask_state_dims"):
            dims, src = sorted(e0["mask_state_dims"]), str(cand)
        else:
            dims, src = [], f"{cand} (mask_state_dims 없음)"
        break
if dims is None:
    print("FAIL: multi_manifest.json 을 못 찾았다 -- 칸을 추측하지 않는다. 사본이 없으면 --dims=6,13 로 명시")
    sys.exit(1)
print(f"[0] 마스크 칸 {dims} ← {src}")
if not dims:
    print("FAIL: 이 체크포인트는 마스크 플래그 없이 학습됐다")
    sys.exit(1)

f = sorted(glob.glob(f"{ckpt}/policy_preprocessor_step_*_normalizer_processor.safetensors"))
assert f, "normalizer safetensors 없음"
st = load_file(f[0])
std = st["observation.state.std"].double()
mean = st["observation.state.mean"].double()
rest = [v for i, v in enumerate(std.tolist()) if i not in dims]
print(f"[1] {Path(f[0]).name}  state dim {std.numel()}")
print(f"    std{dims} = {[f'{std[d].item():.4g}' for d in dims]} · mean{dims} = {[round(mean[d].item(), 4) for d in dims]}"
      f" | 팔 std[0:6] {[round(x, 3) for x in std[0:6].tolist()]} | 마스크 밖 최대 std {max(rest):.3g}")
import math  # noqa: E402
# 나머지 칸은 **전부** 유한·양수·< 1e3 이어야 한다(0·음수·NaN std 손상도 잡는다 — codex 10/08). 마스크 칸은 유한 ≥1e7
# (fp16 에서 inf 가 되면 마스크는 더 강하지만 저장본이 손상된 것이라 FAIL 로 본다).
ok1 = (all(math.isfinite(std[d].item()) and std[d].item() >= 1e7 for d in dims)
       and all(math.isfinite(v) and 0 < v < 1e3 for v in rest))

import lerobot  # noqa: E402
from lerobot.processor import PolicyProcessorPipeline  # noqa: E402
from lerobot.processor.converters import batch_to_transition, transition_to_batch  # noqa: E402
from lerobot.processor.core import TransitionKey  # noqa: E402

pre = PolicyProcessorPipeline.from_pretrained(
    str(ckpt), config_filename="policy_preprocessor.json",
    overrides={"device_processor": {"device": "cpu"}},
    to_transition=batch_to_transition, to_output=transition_to_batch)
norm = [s for s in pre.steps if "Normalizer" in type(s).__name__][0]
arm = next(i for i in range(std.numel()) if i not in dims)
a = mean.clone().float().unsqueeze(0)
b = a.clone()
for d in dims:
    b[0, d] += 0.04
b[0, arm] += 0.3  # 마스크 밖 칸은 평소대로 달라야 한다
na = norm({TransitionKey.OBSERVATION: {"observation.state": a}})[TransitionKey.OBSERVATION]["observation.state"][0]
nb = norm({TransitionKey.OBSERVATION: {"observation.state": b}})[TransitionKey.OBSERVATION]["observation.state"][0]
diff = (nb - na).abs()
print(f"[2] lerobot {lerobot.__version__}: 정규화 뒤 |Δ| 마스크 칸 {[f'{diff[d].item():.2e}' for d in dims]} · 칸 {arm} = {diff[arm].item():.3f}")
ok2 = all(diff[d].item() < 1e-6 for d in dims) and diff[arm].item() > 0.1
print("PASS" if (ok1 and ok2) else "FAIL")
sys.exit(0 if (ok1 and ok2) else 1)
