"""체크포인트 전처리기에서 state 그리퍼 칸(6·13) 마스크가 실제로 걸리는지 확인 (§94.22).

1) 저장된 normalizer safetensors 의 observation.state std[6]·[13] == 1e8, 나머지 칸 정상
2) 전처리기를 체크포인트에서 그대로 로드해(로봇 PC·채점 도구와 같은 길) 그리퍼만 다른 두 state 를 정규화 →
   6·13 칸 차이 ≈ 0, 팔 칸은 평소처럼 다름
사용: python scripts/check_state_mask.py <pretrained_model 디렉터리>   (학습 venv·로봇 venv 둘 다에서 돌려 PASS 확인; lerobot 코어만 import)
"""
import glob
import sys

import torch
from safetensors.torch import load_file

ckpt = sys.argv[1]
f = sorted(glob.glob(f"{ckpt}/policy_preprocessor_step_*_normalizer_processor.safetensors"))
assert f, "normalizer safetensors 없음"
st = load_file(f[0])
std = st["observation.state.std"].double()
mean = st["observation.state.mean"].double()
print(f"[1] {f[0].split('/')[-1]}  state dim {std.numel()}")
print(f"    std[6]={std[6].item():.3g} std[13]={std[13].item():.3g}  | 팔 std[0:6] {[round(x, 3) for x in std[0:6].tolist()]}")
print(f"    mean[6]={mean[6].item():.4f} mean[13]={mean[13].item():.4f}  | 마스크 밖 최대 std {max(v for i, v in enumerate(std.tolist()) if i not in (6, 13)):.3g}")
ok1 = std[6].item() == 1e8 and std[13].item() == 1e8 and max(v for i, v in enumerate(std.tolist()) if i not in (6, 13)) < 1e3

import lerobot
from lerobot.processor import PolicyProcessorPipeline
from lerobot.processor.converters import batch_to_transition, transition_to_batch

pre = PolicyProcessorPipeline.from_pretrained(
    ckpt, config_filename="policy_preprocessor.json",
    overrides={"device_processor": {"device": "cpu"}},
    to_transition=batch_to_transition, to_output=transition_to_batch)
norm = [s for s in pre.steps if "Normalizer" in type(s).__name__][0]
d = std.numel()
a = mean.clone().float().unsqueeze(0)
b = a.clone()
b[0, 6] += 0.04
b[0, 13] += 0.04
b[0, 0] += 0.3  # 팔 칸은 평소대로 달라야 한다

from lerobot.processor.core import TransitionKey
ta = {TransitionKey.OBSERVATION: {"observation.state": a}}
tb = {TransitionKey.OBSERVATION: {"observation.state": b}}
na = norm(ta)[TransitionKey.OBSERVATION]["observation.state"][0]
nb = norm(tb)[TransitionKey.OBSERVATION]["observation.state"][0]
diff = (nb - na).abs()
print(f"[2] lerobot {lerobot.__version__}: 정규화 뒤 |Δ| 그리퍼 6·13 = {diff[6].item():.2e}, {diff[13].item():.2e} · 팔 0 = {diff[0].item():.3f}")
ok2 = diff[6].item() < 1e-6 and diff[13].item() < 1e-6 and diff[0].item() > 0.1
print("PASS" if (ok1 and ok2) else "FAIL")
sys.exit(0 if (ok1 and ok2) else 1)
