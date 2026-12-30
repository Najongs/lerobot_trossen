#!/usr/bin/env python3
"""fp32 로 학습한 SmolVLA 체크포인트를 **배포본(J18 과 같은 텐서별 dtype 배치)** 으로 바꾼다 (sim §94.49).

왜: J37a·J37 은 bf16 갱신 소실을 피하려고 학습만 fp32(`--multi.policy-fp32`)로 돌린다. 그러면 저장 가중치가 전부 F32 가 되는데,
로봇 PC(lerobot 0.4.4)가 이것을 bf16 으로 받는지 fp32 로 받는지는 확인되지 않았다 -- fp32 로 받으면 추론이 느려지고, 이 프로젝트에서는
루프 Hz 가 곧 과회전 배수다. 그래서 업로드본을 기준 체크포인트(J18 60K)와 **키·shape·dtype 이 완전히 같게** 만든다. 누적 갱신량이
bf16 반올림 오차보다 훨씬 크므로 마지막 한 번의 반올림은 무해하다 [추정 -- 아래 「반올림 상대오차」 로 보고].

사용:
  uv run --no-sync python scripts/sv_to_deploy_dtype.py <run> <step> \\
      [--root /raid/kiro-ai/outputs/smolvla] [--ref <기준 model.safetensors>]
  → <root>/<run>_deploy/checkpoints/<step>/pretrained_model/ (가중치만 변환, 나머지 파일·multi_manifest.json 은 복사)
  이어서 hub_upload_ckpt.py <run>_deploy <step> --root <root> --name … 로 올린다. 채점도 이 배포본으로 한다.

판정(하나라도 어긋나면 비0 종료): 키 집합 == 기준 · shape == 기준 · dtype == 기준 · 변환본 유한.
"""
import argparse
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REF = "/raid/kiro-ai/outputs/smolvla/sv_all11_gist30_s1000/checkpoints/060000/pretrained_model/model.safetensors"
BASE = ("/home/kiro-ai/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/"
        "c83c3163b8ca9b7e67c509fffd9121e66cb96205/model.safetensors")
NEED = ("config.json", "policy_preprocessor.json", "policy_postprocessor.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("step", type=int)
    ap.add_argument("--root", default="/raid/kiro-ai/outputs/smolvla")
    ap.add_argument("--ref", default=REF)
    ap.add_argument("--base", default=BASE, help="시작 가중치 -- 「학습 변화가 배포본에 남았나」 를 이것 대비로 센다")
    a = ap.parse_args()
    src_dir = Path(a.root) / a.run / "checkpoints" / f"{a.step:06d}" / "pretrained_model"
    dst_run = Path(a.root) / f"{a.run}_deploy"
    dst_dir = dst_run / "checkpoints" / f"{a.step:06d}" / "pretrained_model"
    if not (src_dir / "model.safetensors").is_file():
        sys.exit(f"원본 가중치가 없다: {src_dir}/model.safetensors")
    if dst_dir.exists():
        sys.exit(f"이미 있다(덮어쓰지 않는다): {dst_dir}")

    with safe_open(a.ref, "pt") as r:
        ref = {k: (tuple(r.get_slice(k).get_shape()), r.get_slice(k).get_dtype()) for k in r.keys()}
    with safe_open(str(src_dir / "model.safetensors"), "pt") as s:
        src = {k: s.get_tensor(k) for k in s.keys()}
        meta = s.metadata()

    bad = []
    # J38 의 ActionQuery 는 J18 에 없는 키다 -- 그 키만 F32 로 허용한다 (로봇 플러그인 load hook 이 이 키로 쿼리를 붙인다, §94.50)
    extra_ok = {"model.action_queries"}
    emb_w = next((shape[1] for k, (shape, _) in ref.items() if k.endswith("text_model.embed_tokens.weight")), None)
    for k in extra_ok & (set(src) - set(ref)):
        t = src[k]
        if t.ndim != 2 or t.shape[0] <= 0 or emb_w is None or t.shape[1] != emb_w:
            bad.append(f"{k}: 모양 {tuple(t.shape)} -- (N>0, 임베딩 폭 {emb_w}) 이어야 한다")
            continue
        ref[k] = (tuple(t.shape), "F32")
    if set(src) != set(ref):
        bad.append(f"키 차이: 원본에만 {sorted(set(src) - set(ref))[:5]} · 기준에만 {sorted(set(ref) - set(src))[:5]}")
    to = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
    out, worst = {}, (0.0, "")
    for k, t in src.items():
        if k not in ref:
            continue
        shape, dt = ref[k]
        if tuple(t.shape) != shape:
            bad.append(f"{k}: shape {tuple(t.shape)} ≠ 기준 {shape}")
            continue
        if dt not in to:
            bad.append(f"{k}: 모르는 기준 dtype {dt}")
            continue
        c = t.to(to[dt]).contiguous()
        if not torch.isfinite(c.float()).all():
            bad.append(f"{k}: 변환 뒤 비유한 값")
        if t.dtype != c.dtype and t.numel():
            rel = ((c.float() - t.float()).abs().sum() / (t.float().abs().sum() + 1e-12)).item()
            worst = max(worst, (rel, k))
        out[k] = c
    # 전처리기·후처리기·config 는 필수, 정규화 통계는 기준(J18)과 같아야 한다 -- 같은 매니페스트에서 만든 것이므로 (codex 10/12)
    ref_dir = Path(a.ref).parent
    for n in NEED:
        if not (src_dir / n).is_file():
            bad.append(f"필수 파일 없음: {n}")
    norm = sorted(src_dir.glob("policy_*_normalizer_processor.safetensors")) + \
        sorted(src_dir.glob("policy_*_unnormalizer_processor.safetensors"))
    if not norm:
        bad.append("정규화 safetensors 가 없다")
    for f in norm:
        g = ref_dir / f.name
        if not g.is_file():
            bad.append(f"기준에 {f.name} 이 없다")
            continue
        with safe_open(str(f), "pt") as x, safe_open(str(g), "pt") as y:
            if set(x.keys()) != set(y.keys()):
                bad.append(f"{f.name}: 키가 기준과 다르다")
                continue
            for k in x.keys():
                if not torch.allclose(x.get_tensor(k).double(), y.get_tensor(k).double(), rtol=1e-6, atol=1e-8):
                    bad.append(f"{f.name}:{k} 가 기준(J18)과 다르다")
    if not (Path(a.root) / a.run / "multi_manifest.json").is_file():
        bad.append("multi_manifest.json 이 없다 (채점 도구가 플래그를 여기서 읽는다)")
    if bad:
        print("!! 변환 거부:\n  " + "\n  ".join(bad[:20]))
        return 1

    # 학습 변화가 배포본(bf16)에 남았나 -- base 대비 값이 달라진 원소 비율을 그룹별로 (반올림 오차가 아니라 이것이 요점)
    surv = {}
    if Path(a.base).is_file():
        with safe_open(a.base, "pt") as b:
            bkeys = set(b.keys())
            for k, c in out.items():
                if k not in bkeys or "lm_head" in k:
                    continue
                bt = b.get_tensor(k)
                if bt.shape != c.shape:
                    continue
                g = ("vision" if "vision_model" in k else "expert" if "lm_expert" in k
                     else "vlm_text" if "text_model" in k else "other") + "/" + ref[k][1]
                ch = (c != bt.to(c.dtype)).sum().item()
                t = surv.setdefault(g, [0, 0]); t[0] += ch; t[1] += c.numel()

    dst_dir.mkdir(parents=True)
    for f in src_dir.iterdir():
        if f.name != "model.safetensors":
            shutil.copy2(f, dst_dir / f.name) if f.is_file() else shutil.copytree(f, dst_dir / f.name)
    man = Path(a.root) / a.run / "multi_manifest.json"
    if man.is_file():
        shutil.copy2(man, dst_run / "multi_manifest.json")
    save_file(out, str(dst_dir / "model.safetensors"), metadata=meta)

    # 되읽어 기준과 다시 대조 (쓴 것이 기준과 같은가)
    with safe_open(str(dst_dir / "model.safetensors"), "pt") as w:
        got = {k: (tuple(w.get_slice(k).get_shape()), w.get_slice(k).get_dtype()) for k in w.keys()}
    if got != ref:
        diff = [k for k in set(got) | set(ref) if got.get(k) != ref.get(k)]
        print(f"!! 되읽기 불일치 {len(diff)}개: {diff[:5]}")
        return 1
    n = {d: sum(1 for v in ref.values() if v[1] == d) for d in {v[1] for v in ref.values()}}
    print(f"OK 배포본 {dst_dir} — 텐서 {len(got)}개, dtype 배치 {n} (기준 J18 과 키·shape·dtype 동일). "
          f"반올림 상대오차 최대 {worst[0]:.2e} ({worst[1]}). 정규화 통계 = J18. "
          f"base 대비 배포본에서 값이 바뀐 원소: " + (" · ".join(f"{g} {v[0] / max(v[1], 1) * 100:.1f}%" for g, v in sorted(surv.items()))
                                                  or "base 없음 -- 미측정"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
