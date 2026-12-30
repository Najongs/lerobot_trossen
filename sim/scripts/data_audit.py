#!/usr/bin/env python
"""재학습 데이터 플래그가 **먹었는지** 를 학습 전에 숫자로 확인한다 (계획 §1.4-A).

「줬다」 와 「먹었다」 는 다르다 -- 설정 인자가 에러 없이 무시되는 사고가 다섯 프로젝트에서
되풀이됐다. 그래서 GPU 없이 ``ConcatLeRobotDataset`` 을 직접 만들어 구조 불변식을 본다.
학습 프로세스 안에서 첫 배치를 뽑지 않는다 -- lerobot 의 워커 스폰 경고(``lerobot_dataset.py``
:965-968)를 피하려고 여기서 미리 보는 것이 이 스크립트의 존재 이유다.

**판정하는 것(구조 불변식)** -- 하나라도 어긋나면 비0 종료:
  ② ``features[action].shape == [16 + progress]`` · ``stats[action]`` 의 16번째 칸이
     ``PROGRESS_FILL`` 과 같음 · 16D 였던 action 통계 배열이 **전부** 17D 가 됐음 ·
     state 차원이 ``16 + K`` 로 유지됨
  ③ 샘플 ``action (chunk, 17)`` · ``action_is_pad`` 전부 False(pad_hold) · state ``(16+K,)``
  ④ 데이터셋마다 ``index_map[0] − from == max(0, t_on − TRIM_LEAD)`` (트림 경계) ·
     첫 샘플의 ``p[0] ≤ TRIM_LEAD/(t_last − t_on)`` 환산값
  ⑤ 에피소드 끝 프레임의 p 가 청크 전체에서 1
  ⑥ p 분포가 ``[progress_start, 1]`` 안에 있고 최소값 ≈ ``progress_start``
  ⑦ ``pad_hold`` 가 꺼져 있으면 ``action_is_pad`` 에 True 가 **있어야** 한다 (기존 동작 보존)
  ⑧ ``env_stage_token`` 이 켜졌으면 ``features`` 에 ``observation.environment_state`` (K,) 가
     있고, 모든 프로브 샘플에서 그 값이 state 뒤 K 칸과 **같고** argmax 가 그 항목의
     ``task_onehot[0]`` 이다 (플래그가 꺼져 있으면 키가 **없어야** 한다)
  ⑨ ``image_dropout`` 이 켜졌으면 샘플 ``--drop-samples`` 개(기본 200, 전 구간 고정 시드)에서
     카메라별 **실제 가려진 비율이 p ± 0.1** 이고, 가려진 샘플의 그 영상이 **전부 0** 이며,
     가려지지 않은 영상은 진짜 프레임(``max > 0``)이다. ``{"all": p}`` 면 세 카메라가 샘플마다
     **같이** 가려지거나 같이 안 가려진다 (플래그가 꺼져 있으면 ⑨ 를 건너뛴다)
  ⑩ ``boundary_hold`` 가 켜졌으면 (§94.15): 데이터셋별 hold 샘플 수가 ``bounds`` 에서 **독립
     계산한 stride 식**과 일치하고 ``num_frames == 코어 + hold`` · 끈 항목(ti1)은 0개 ·
     무작위 hold 샘플 ``--hold-samples`` 개(기본 20)에서 **원핫 argmax == 직전 단계**이고
     ENV 토큰도 같으며, action 청크가 **K 행 전부 같고**(머물기) 베이스 2칸 0 · 진행도 1 ·
     ``action_is_pad`` 전부 False · 영상 ``max > 0``(안 가려짐)이고 **플래그 없이 같은 행을
     직접 읽은 영상과 바이트 동일** · action 팔 12관절이 state 와 ``--hold-arm-tol`` 안
     (플래그가 꺼져 있으면 ⑩ 을 건너뛴다)
  ⑪ ``image_affine`` 이 켜졌으면 (§94.30, R3 카메라별 spec): 코어 프레임에서 고정 시드 샘플
     ``--affine-samples`` 개(기본 200)를 증강 켠 채로 읽고, **같은 데이터셋에서 증강만 끄고**
     (``_rng`` 상태를 되돌려 드롭아웃 동전까지 같게) 같은 index 를 다시 읽어 비교한다 -- spec 의
     카메라마다 바뀐 비율이 ``p ± --affine-tol``(가려진 샘플은 분모에서 뺀다)이고 바뀐 영상의
     max|차| > 0 · spec 밖 카메라는 **바이트 동일** · 영상이 아닌 키(state·action·원핫…)는 전부
     동일 · shape/dtype 유지 (플래그가 꺼져 있으면 ⑪ 을 건너뛴다고 표시한다)
  ⑫ ``state_dropout`` 이 켜졌으면 (§94.62): 채움 벡터 == 집계 stats state mean 의 그 칸(float32)이고
     ``(fill − mean)/(std + 1e-8) == 0`` 정확히 · 칸이 ``ARM`` 그대로. 전 구간 고정 시드 샘플
     ``--sdrop-samples`` 개(기본 200)를 켠 채로 읽고, **같은 데이터셋에서 플래그만 끄고**(``_rng`` 를
     되돌려 task·image_dropout 동전까지 같게) 같은 index 를 다시 읽어 비교한다 -- 팔 칸이 바뀐 비율이 ``p ±
     --sdrop-tol`` · 바뀐 샘플의 팔 칸 == 채움 벡터(드롭 0개면 공허 참 -- 비율 검사가 판정) · 그리퍼·베이스·
     원핫 칸과 state 밖 키(action·pad·ENV…)는 **끈 것과 동일** · state_dropout 이 ``_rng`` 를 소비하지 않음 ·
     끔 읽기가 전용 동전 RNG 를 건드리지 않음 · 영상도 동일(image_affine 이 없을 때만 -- 증강 카운터가 밀린다).
     전용 동전 RNG 는 감사 재현성을 위해 고정 시드로 다시 만든다 (플래그가 꺼져 있으면 ⑫ 를 건너뛴다고 표시한다)
  ⑬ ``action_space=rel_eef`` / ``state_free`` 가 켜졌으면: features action [16] · state 키 **없음**(state_free) ·
     ENV [K] · 저장될 action 통계에 NaN 없음·std ≥ floor(1e-6) · 팔 칸 통계가 관절 통계와 다르고 그리퍼·베이스 칸은
     같음 · 데이터셋 0 의 상대 EEF 통계를 다른 stride 로 독립 재계산해 대조. 고정 시드 샘플 ``--reef-samples`` 개
     (기본 40)를 켠 채로 읽고 **같은 데이터셋에서 두 플래그만 끄고** (``_rng`` 를 되돌려) 같은 index 를 다시 읽어 --
     켬 action 팔 == ``apply_rel_eef_action(끔 action, 끔 state)`` · 그리퍼·베이스 칸 동일 · ``action[0, 팔]`` 이
     작은 값 (|dp| < ``--reef-dp0`` m, |rotvec| < ``--reef-rot0`` rad) · ``chunk_to_joints`` 로 되돌린 관절이 끔
     action 과 ``--reef-tol`` rad 안 · state_free 면 샘플 state == (1,) 0 자리표시 · 나머지 키(영상·pad·ENV…) 동일

**출력만 하는 것(사람이 대조)**: 데이터셋별 트림 전/후 프레임·드롭 에피소드 목록·총 프레임·
원 state/action 차원·항목별 ``progress_start``·p[0] 히스토그램. 총 프레임은 데이터셋이 바뀌면
같이 바뀌므로 **하드코딩해 판정하지 않는다** -- 기대값이 있으면 ``--expect-frames`` 로 준다.

사용::

    uv run --no-sync python scripts/data_audit.py --manifest configs/datasets/all11_tr_hot_tph.json
    uv run --no-sync python scripts/data_audit.py --manifest configs/datasets/all11_tr_hot.json
    uv run --no-sync python scripts/data_audit.py --manifest configs/datasets/all11_tr_hot_tph_env.json
    uv run --no-sync python scripts/data_audit.py \
        --manifest configs/datasets/all11_tr_hot_tph_env_drop30.json
    # 기대 총 프레임을 알고 있을 때만:
    ... --expect-frames 465710
"""
import argparse
import importlib.util
import logging
import os
import random
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

warnings.filterwarnings("ignore")

_spec = importlib.util.spec_from_file_location(
    "train_multi", Path(__file__).with_name("train_multi.py")
)
tm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tm)

from lerobot.policies.act.configuration_act import ACTConfig  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, label: str, detail: str = "") -> bool:
    """합불 한 줄. 어긋나면 기록해 두고 끝에서 비0 종료한다."""
    print(f"  {'PASS' if ok else 'FAIL'}  {label}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILS.append(f"{label}  {detail}")
    return ok


def build(manifest: str, chunk: int) -> tuple[list[dict], "tm.ConcatLeRobotDataset"]:
    """``build_dataset`` 을 **그대로** 불러 만든다 -- 검증·로그·assert 를 같이 통과시키려고."""
    entries = tm.load_manifest(manifest)
    cfg = SimpleNamespace(
        policy=ACTConfig(chunk_size=chunk, n_action_steps=chunk),
        dataset=SimpleNamespace(image_transforms=SimpleNamespace(enable=False),
                                video_backend="pyav"),
    )
    return entries, tm.build_dataset(cfg, entries)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--chunk", type=int, default=30, help="학습과 같은 chunk_size (M1 레시피 30)")
    ap.add_argument("--samples", type=int, default=2000,
                    help="p 분포를 볼 프레임 수 (영상 디코딩 없이 순수 함수로 계산한다)")
    ap.add_argument("--expect-frames", type=int, default=None,
                    help="총 프레임 기대값. 주면 판정에 쓴다 (안 주면 출력만)")
    ap.add_argument("--drop-samples", type=int, default=200,
                    help="⑨ image_dropout 비율을 역검증할 샘플 수 (영상을 실제로 디코딩한다)")
    ap.add_argument("--drop-tol", type=float, default=0.1,
                    help="⑨ 가려진 비율 허용 오차 (기본 ±0.1 -- n=200, p=0.3 이면 약 3σ)")
    ap.add_argument("--hold-samples", type=int, default=20,
                    help="⑩ boundary_hold 샘플을 역검증할 개수 (영상을 실제로 디코딩한다)")
    ap.add_argument("--hold-arm-tol", type=float, default=0.06,
                    help="⑩ hold action 팔 12관절과 state 의 허용 L2 (rad). 정지 구간이므로 "
                         "MOVE_THR 0.05 보다 조금 큰 값이면 충분하다")
    ap.add_argument("--affine-samples", type=int, default=200,
                    help="⑪ image_affine 적용 비율을 역검증할 샘플 수 (영상을 두 번 디코딩한다)")
    ap.add_argument("--affine-tol", type=float, default=0.1,
                    help="⑪ 바뀐 비율 허용 오차 (기본 ±0.1 -- n=200, p=0.5 이면 약 2.8σ)")
    ap.add_argument("--sdrop-samples", type=int, default=200,
                    help="⑫ state_dropout 비율을 역검증할 샘플 수 (영상을 두 번 디코딩한다)")
    ap.add_argument("--sdrop-tol", type=float, default=0.1,
                    help="⑫ 팔 칸이 바뀐 비율 허용 오차 (기본 ±0.1 -- n=200, p=0.3 이면 약 3σ)")
    ap.add_argument("--reef-samples", type=int, default=40,
                    help="⑬ rel_eef/state_free 를 역검증할 샘플 수 (영상을 두 번 디코딩한다)")
    ap.add_argument("--reef-tol", type=float, default=1e-2,
                    help="⑬ chunk_to_joints 로 되돌린 관절과 원 action 의 허용 최대 |차| (rad)")
    ap.add_argument("--reef-dp0", type=float, default=0.05, help="⑬ action[0] 팔 변위 상한 (m)")
    ap.add_argument("--reef-rot0", type=float, default=0.3, help="⑬ action[0] 팔 회전 상한 (rad)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    entries, ds = build(args.manifest, args.chunk)
    flags = ds.flags[0]
    prog = bool(flags.get("progress"))
    trim = bool(flags.get("trim_idle"))
    hold = bool(flags.get("pad_hold"))
    envtok = bool(getattr(ds, "env_stage_token", False))
    K = int(ds.onehots[0][1]) if ds.onehots[0] else 0
    space = getattr(ds, "action_space", "joint")
    sfree = bool(getattr(ds, "state_free", False))
    print(f"\n매니페스트 {args.manifest}  항목 {len(entries)}개  chunk {args.chunk}")
    print(f"플래그  trim_idle={trim}  pad_hold={hold}  progress={prog}  task_onehot K={K or '없음'}")
    drop = getattr(ds, "image_dropout", None)
    bh = [float(x) for x in getattr(ds, "boundary_hold", []) or []]
    bhold = any(bh)
    # 코어 길이 = boundary_hold 꼬리를 뺀 프레임 수. 플래그가 없으면 lengths 와 같다.
    core_len = [int(x) for x in getattr(ds, "core_lengths", ds.lengths)]
    hold_cnt = [int(x) for x in getattr(ds, "hold_counts", [0] * len(entries))]
    if envtok:
        print(f"플래그  env_stage_token=True → {tm.ENV_STATE_KEY} ({K},)")
    if space != "joint" or sfree:
        print(f"플래그  action_space={space}  state_free={sfree}")
    if drop:
        print(f"플래그  image_dropout={drop}  (영상 키 {ds.image_keys})")
    sdrop = getattr(ds, "state_dropout", None)
    if sdrop:
        print(f"플래그  state_dropout={sdrop}  (칸 {ds._sdrop_dims})")
    if bhold:
        print(f"플래그  boundary_hold={sorted({v for v in bh if v})[0]:g}  "
              f"(켠 항목 {sum(1 for v in bh if v)}/{len(entries)}, 끈 항목 "
              f"{[i for i, v in enumerate(bh) if not v]})")

    # ── ① 프레임 수 (출력, 그리고 --expect-frames 를 줬을 때만 판정) ──────────────
    print("\n① 프레임 수 / 원 차원 / 드롭")
    hdr = (f"  {'repo_id':<58} {'state':>5} {'act':>4} {'ep':>4} "
           f"{'원본':>9} {'드롭후':>9} {'트림후':>9} {'−트림':>8} {'드롭ep':>6}  p_start"
           + ("  +hold     합계" if bhold else ""))
    print(hdr)
    n14 = 0
    total_raw = total_before = total_dropped = 0
    for i, e in enumerate(entries):
        d = ds.datasets[i]
        s_dim = int(d.meta.features[tm.STATE_KEY]["shape"][0])
        a_dim = int(d.meta.features[tm.ACTION_KEY]["shape"][0])
        n14 += int(s_dim < 16)
        before = int(ds.untrimmed[i] if ds.untrimmed[i] is not None else ds.lengths[i])
        drops = ds.dropped[i]
        d_frames = 0
        if drops:
            rows = tm._episode_rows(d).set_index("episode_index")
            d_frames = int(sum(int(rows.loc[ep, "dataset_to_index"])
                               - int(rows.loc[ep, "dataset_from_index"]) for ep in drops))
        total_raw += before + d_frames
        total_before += before
        total_dropped += d_frames
        cut = before - core_len[i]
        print(f"  {e['repo_id']:<58} {s_dim:>5} {a_dim:>4} {len(ds.episode_sets[i] or []):>4} "
              f"{before + d_frames:>9,} {before:>9,} {core_len[i]:>9,} {cut:>8,} {len(drops):>6}  "
              f"{ds.progress_starts[i]:g}"
              + (f"  {hold_cnt[i]:>6,} {ds.lengths[i]:>9,}" if bhold else "")
              + (f"   드롭={drops} (−{d_frames} frames)" if drops else ""))
    total_core = sum(core_len)
    total_hold = sum(hold_cnt)
    print(f"  {'TOTAL':<58} {'':>5} {'':>4} {ds.num_episodes:>4} "
          f"{total_raw:>9,} {total_before:>9,} {total_core:>9,} "
          f"{total_before - total_core:>8,} {sum(len(x) for x in ds.dropped):>6}"
          + (f"        {total_hold:>6,} {ds.num_frames:>9,}" if bhold else ""))
    print(f"  내역: 원본 {total_raw:,} − 무동작 ep 드롭 {total_dropped:,} "
          f"− 트림 {total_before - total_core:,} = {total_core:,}"
          + (f"  (+ boundary_hold {total_hold:,} = {ds.num_frames:,})" if bhold else ""))
    print(f"  state 원 차원이 16D 가 아닌 데이터셋: {n14}개"
          + (" → base_state=zero 가 16D 로 0 패딩함" if n14 else ""))
    print("  드롭 요약: " + str({e["repo_id"].split("/")[1][:6]: ds.dropped[i]
                                for i, e in enumerate(entries) if ds.dropped[i]}))
    if args.expect_frames is not None:
        check(ds.num_frames == args.expect_frames, "총 프레임 == --expect-frames",
              f"{ds.num_frames:,} vs {args.expect_frames:,}")

    # ── ② feature 모양·통계 ────────────────────────────────────────────────────
    print("\n② feature 모양 · 정규화 통계")
    feats = ds.meta.info["features"]
    a_shape = list(feats[tm.ACTION_KEY]["shape"])
    s_shape = list(feats[tm.STATE_KEY]["shape"]) if tm.STATE_KEY in feats else None
    check(a_shape == [16 + int(prog)], f"features[action].shape == [{16 + int(prog)}]", f"{a_shape}")
    if sfree:
        check(tm.STATE_KEY not in feats, f"features 에 {tm.STATE_KEY} 가 **없다** (state_free)")
        check(tm.STATE_KEY not in ds.meta.stats, f"stats 에 {tm.STATE_KEY} 가 **없다** (state_free)")
        s_shape = [16 + K]            # 아래 검사는 샘플러 쪽 원래 폭으로 (state_free 샘플은 자리표시)
    else:
        check(s_shape == [16 + K], f"features[state].shape == [{16 + K}]", f"{s_shape}")
    a_names = feats[tm.ACTION_KEY].get("names")
    if prog and isinstance(a_names, list):
        check(a_names[-1] == "progress", "action names 끝이 'progress'", f"{a_names[-1]}")
    if envtok:
        check(list(feats.get(tm.ENV_STATE_KEY, {}).get("shape") or []) == [K],
              f"features[{tm.ENV_STATE_KEY}].shape == [{K}]",
              f"{feats.get(tm.ENV_STATE_KEY, {}).get('shape')}")
        check(tm.ENV_STATE_KEY in ds.meta.stats, f"stats 에 {tm.ENV_STATE_KEY} 키가 있다")
        if not sfree:
            check(s_shape == [16 + K], "state 폭은 그대로 16+K (ENV 는 별도 키다)", f"{s_shape}")
    else:
        check(tm.ENV_STATE_KEY not in feats,
              f"features 에 {tm.ENV_STATE_KEY} 가 **없다** (플래그 꺼짐)")
    st = ds.meta.stats[tm.ACTION_KEY]
    if prog:
        bad = [k for k, v in st.items()
               if k != "count" and np.asarray(v).ndim and np.asarray(v).shape[-1] != 17]
        check(not bad, "16D 였던 action 통계가 전부 17D", f"어긋난 키 {bad}" if bad else "")
        for key, want in tm.PROGRESS_FILL.items():
            if key not in st:
                continue
            got = float(np.asarray(st[key]).ravel()[16])
            check(abs(got - want) < 1e-6, f"stats[action].{key}[16] == {want}", f"{got:.8f}")
    else:
        check(all(np.asarray(v).shape[-1] == 16 for k, v in st.items()
                  if k != "count" and np.asarray(v).ndim),
              "action 통계가 16D (progress 꺼짐)")

    # ── ③ 실제 샘플 ────────────────────────────────────────────────────────────
    print("\n③ 샘플 (영상 디코딩 -- 데이터셋마다 첫 프레임과 끝 프레임)")
    probe = []
    for i in range(len(entries)):
        base = int(ds.offsets[i])
        # 「끝」 은 **코어의 끝**이어야 한다 -- boundary_hold 꼬리를 집으면 ⑧(원핫 argmax)·
        # ⑤(끝 프레임 p==1)가 다른 것을 재게 된다 (hold 샘플은 직전 단계 원핫이다).
        probe += [(i, base, "first"), (i, base + core_len[i] - 1, "last")]
    item0 = ds[probe[0][1]]
    act = item0[tm.ACTION_KEY]
    check(tuple(act.shape) == (args.chunk, 16 + int(prog)),
          f"샘플 action shape == ({args.chunk}, {16 + int(prog)})", f"{tuple(act.shape)}")
    if sfree:
        check(tuple(item0[tm.STATE_KEY].shape) == (1,) and not item0[tm.STATE_KEY].any(),
              "샘플 state == (1,) 0 자리표시 (state_free -- ACT 0.4.1 .device 용)",
              f"{tuple(item0[tm.STATE_KEY].shape)}")
    else:
        check(tuple(item0[tm.STATE_KEY].shape) == (16 + K,),
              f"샘플 state shape == ({16 + K},)", f"{tuple(item0[tm.STATE_KEY].shape)}")

    if envtok:
        check(tuple(item0[tm.ENV_STATE_KEY].shape) == (K,),
              f"샘플 {tm.ENV_STATE_KEY} shape == ({K},)",
              f"{tuple(item0[tm.ENV_STATE_KEY].shape)}")
    elif tm.ENV_STATE_KEY in item0:
        check(False, f"샘플에 {tm.ENV_STATE_KEY} 가 들어 있다 (플래그 꺼짐인데)")

    pads = {}
    env_bad = []
    for i, idx, which in probe:
        it = ds[idx]
        if envtok:
            # 「줬다」 가 아니라 「먹었다」: 프로브 샘플 **전부**에서 ENV 토큰이 state 뒤 K 칸과
            # 같은 벡터이고 argmax 가 그 항목의 단계 번호인지 본다 (item0 은 단계 0 뿐이다).
            ev = it.get(tm.ENV_STATE_KEY)
            want_i = int(ds.onehots[i][0])
            if ev is None:
                env_bad.append((i, which, "키 없음"))
            elif tuple(ev.shape) != (K,):
                env_bad.append((i, which, f"shape {tuple(ev.shape)}"))
            elif not torch.equal(ev, (tm.apply_task_onehot(torch.zeros(0, dtype=ev.dtype), ds.onehots[i]) if sfree
                                      else it[tm.STATE_KEY][-K:])):
                env_bad.append((i, which, f"{'원핫' if sfree else f'state 뒤 {K}칸'}과 다름"))
            elif int(ev.argmax()) != want_i or float(ev.sum()) != 1.0:
                env_bad.append((i, which, f"argmax {int(ev.argmax())} != {want_i} / sum {float(ev.sum())}"))
        pads[(i, which)] = bool(it[f"{tm.ACTION_KEY}_is_pad"].any())
        if which == "last" and prog:
            p = it[tm.ACTION_KEY][:, 16].numpy()
            if not np.allclose(p, 1.0, atol=1e-6):
                FAILS.append(f"⑤ ds{i} 끝 프레임 p != 1 ({p.min():.4f}..{p.max():.4f})")
    if hold:
        check(not any(pads.values()), "action_is_pad 전부 False (pad_hold 먹었다)",
              f"True 인 곳 {[k for k, v in pads.items() if v]}")
    else:
        check(any(pads.values()), "action_is_pad 에 True 가 있다 (기존 동작 보존)",
              f"True 인 곳 {[k for k, v in pads.items() if v]}")
    if prog:
        check(not [f for f in FAILS if f.startswith('⑤')],
              "⑤ 에피소드 끝 프레임의 p 가 청크 전체에서 1")
    if envtok:
        check(not env_bad,
              f"⑧ 프로브 {len(probe)}개 전부 ENV 토큰 == state 뒤 {K}칸 (argmax = task_onehot[0])",
              f"어긋남 {env_bad[:5]}" if env_bad else "")

    # ── ④ 트림 경계 ────────────────────────────────────────────────────────────
    if trim or prog:
        print("\n④ 트림 경계 (index_map[0] − from == max(0, t_on − TRIM_LEAD))")
        bad = []
        for i in range(len(entries)):
            b = ds.bounds[i]
            ep0 = sorted(b)[0]
            frm, to, t_on, t_last = b[ep0]
            got = int(ds.index_maps[i][0])
            want = max(frm, t_on - tm.TRIM_LEAD) if trim else frm
            if got != want:
                bad.append((entries[i]["repo_id"], ep0, got, want))
            if i == 0:
                lead = got - frm
                p0 = tm.progress_values(got, args.chunk, b[ep0], ds.progress_starts[i])[0]
                s = ds.progress_starts[i]
                cap = s + (1 - s) * max(0.0, (got - t_on)) / max(t_last - t_on, 1)
                print(f"    ds0 ep{ep0}: from={frm} t_on={t_on} t_last={t_last} "
                      f"index_map[0]={got} (lead {lead})  p[0]={p0:.4f} (상한 {cap:.4f})")
        check(not bad, "모든 데이터셋의 트림 경계가 t_on − 10", f"어긋남 {bad}" if bad else "")

    # ── ⑥ p 분포 (영상 디코딩 없이 순수 함수로) ──────────────────────────────────
    if prog:
        print(f"\n⑥ p 분포 ({args.samples} 프레임, progress_values 직접 호출 -- 디코딩 없음)")
        rng = np.random.default_rng(0)
        bad_range, first, per_ds = [], [], []
        for i in range(len(entries)):
            b = ds.bounds[i]
            eps = sorted(b)
            s = ds.progress_starts[i]
            n = max(1, args.samples // len(entries))
            mine: list[float] = []
            for _ in range(n):
                ep = int(rng.choice(eps))
                frm, to, t_on, t_last = b[ep]
                lo = max(frm, t_on - tm.TRIM_LEAD) if trim else frm
                t = int(rng.integers(lo, to))
                p = tm.progress_values(t, args.chunk, b[ep], s)
                first.append(float(p[0]))
                mine.append(float(p[0]))
                if p.min() < s - 1e-9 or p.max() > 1 + 1e-9 or np.any(np.diff(p) < -1e-9):
                    bad_range.append((i, ep, t, float(p.min()), float(p.max())))
            per_ds.append((i, s, float(np.min(mine)), float(np.median(mine)), float(np.max(mine))))
        print(f"    {'항목':<4} {'p_start':>8} {'p[0] min':>9} {'median':>8} {'max':>6}  repo_id")
        for i, s, mn, md, mx in per_ds:
            flag = "" if abs(mn - s) < 0.05 else "   ← p_start 와 어긋남"
            print(f"    {i:<4} {s:>8g} {mn:>9.4f} {md:>8.4f} {mx:>6.4f}  "
                  f"{entries[i]['repo_id']}{flag}")
        off = [(entries[i]['repo_id'], s, mn) for i, s, mn, _, _ in per_ds if abs(mn - s) >= 0.05]
        check(not off, "항목마다 p[0] 최소값 ≈ 그 항목의 progress_start", f"어긋남 {off}" if off else "")
        fa = np.array(first)
        hist, edges = np.histogram(fa, bins=10, range=(0.0, 1.0))
        print("    p[0] 히스토그램 " + " ".join(
            f"[{edges[j]:.1f},{edges[j+1]:.1f})={hist[j]}" for j in range(10)))
        print(f"    p[0] min {fa.min():.4f}  median {np.median(fa):.4f}  max {fa.max():.4f}  "
              f"==0 비율 {np.mean(fa <= 1e-9) * 100:.1f}%  ==1 비율 {np.mean(fa >= 1 - 1e-9) * 100:.1f}%")
        check(not bad_range, "p 가 [progress_start, 1] 안이고 청크 안에서 단조",
              f"어긋남 {bad_range[:5]}" if bad_range else "")
        smin = min(ds.progress_starts)
        check(abs(fa.min() - smin) < 0.05, f"p[0] 최소값 ≈ min(progress_start)={smin:g}",
              f"{fa.min():.4f}")

    # ── ⑨ image_dropout 비율 역검증 (§94.10) ──────────────────────────────────────
    if drop:
        n_want = min(int(args.drop_samples), int(ds.num_frames))
        all_p = ds._drop_all
        print(f"\n⑨ image_dropout 역검증 ({n_want} 샘플, 전 구간 고정 시드 -- 영상 디코딩)")
        # 「앞부분 슬라이스」 편향을 피한다: 전 구간에서 중복 없이 뽑는다.
        # boundary_hold 가 켜졌으면 **코어 프레임에서만** 뽑는다 -- hold 샘플은 설계상 드롭아웃을
        # 건너뛰므로(§94.15) 섞으면 실측 비율이 hold 몫만큼 희석돼 ⑨ 의 뜻이 흐려진다.
        pool = int(ds.num_frames)
        if bhold:
            pool = np.concatenate([np.arange(int(ds.offsets[i]), int(ds.offsets[i]) + core_len[i])
                                   for i in range(len(entries))])
            n_want = min(int(args.drop_samples), len(pool))
        idxs = np.random.default_rng(1).choice(pool, size=n_want, replace=False)
        keys = list(ds.image_keys)
        blank = {k: 0 for k in keys}          # 전부 0 인 샘플 수
        dark = {k: 0 for k in keys}           # 가려지지 않았는데 max<=0 인 샘플 수 (의심)
        mixed = []                            # all 모드에서 카메라가 엇갈린 샘플
        shape_dtype = None
        for j in idxs:
            it = ds[int(j)]
            z = {}
            for k in keys:
                t = it[k]
                if shape_dtype is None:
                    shape_dtype = (tuple(t.shape), t.dtype)
                z[k] = bool(torch.count_nonzero(t).item() == 0)
                blank[k] += int(z[k])
                if not z[k] and float(t.max()) <= 0.0:
                    dark[k] += 1
            if all_p is not None and len(set(z.values())) != 1:
                mixed.append((int(j), {k.split('.')[-1]: v for k, v in z.items()}))
        want = {k: (all_p if all_p is not None else dict(ds._drop_keys).get(k, 0.0))
                for k in keys}
        print(f"    {'카메라':<22} {'기대 p':>7} {'실측':>7} {'가려진/전체':>14} {'|차|':>7}")
        off = []
        for k in keys:
            got = blank[k] / n_want
            d = abs(got - want[k])
            if d > args.drop_tol:
                off.append((k.split('.')[-1], want[k], round(got, 4)))
            print(f"    {k.split('.')[-1]:<22} {want[k]:>7.3f} {got:>7.3f} "
                  f"{f'{blank[k]}/{n_want}':>14} {d:>7.3f}")
        check(not off, f"카메라별 가려진 비율이 p ± {args.drop_tol}", f"어긋남 {off}" if off else "")
        # 「가려진 샘플의 영상이 전부 0」 은 blank 의 정의 그대로다 (count_nonzero == 0).
        # 남은 위험은 반대쪽: 안 가린 프레임이 사실 검은 프레임이어서 blank 로 셌을 가능성.
        bad_dark = {k: v for k, v in dark.items() if v}
        check(not bad_dark, "가려지지 않은 영상은 진짜 프레임 (max > 0)",
              f"max<=0 인데 0 은 아닌 샘플 {bad_dark}" if bad_dark else "")
        print(f"    가려짐 판정 = count_nonzero(tensor) == 0 (즉 전 픽셀 0). "
              f"shape/dtype 는 {shape_dtype[0]} {shape_dtype[1]} 로 유지된다")
        if all_p is not None:
            check(not mixed, "'all' 모드: 세 카메라가 샘플마다 같이 가려짐",
                  f"엇갈린 샘플 {mixed[:5]}" if mixed else "")
        else:
            zero_want = [k.split('.')[-1] for k in keys if want[k] == 0.0 and blank[k]]
            print(f"    p=0 카메라에서 전부 0 인 샘플: "
                  f"{ {k.split('.')[-1]: blank[k] for k in keys if want[k] == 0.0} }"
                  + ("   ← 0 이어야 정상" if zero_want else ""))

    # ── ⑩ boundary_hold 역검증 (§94.15) ─────────────────────────────────────────
    if bhold:
        print(f"\n⑩ boundary_hold 역검증 (f={sorted({v for v in bh if v})[0]:g})")
        # (a) 개수: ``bounds`` 에서 **독립으로** 다시 센다 (ds.hold_counts 를 믿지 않는다).
        print(f"    {'항목':<4} {'f':>5} {'hold(독립계산)':>14} {'hold(ds)':>9} "
              f"{'코어':>9} {'hold/코어':>9}  repo_id")
        bad_n, want_tot = [], 0
        for i in range(len(entries)):
            frac = bh[i]
            want = 0
            if frac > 0 and ds.bounds[i]:
                for ep in sorted(ds.bounds[i]):
                    frm, _to, t_on, _tl = (int(x) for x in ds.bounds[i][ep])
                    n_idle = max(frm, t_on - tm.TRIM_LEAD) - frm
                    m = int(n_idle * frac + 1e-9)
                    if n_idle > 0 and m > 0:
                        sel = np.unique(np.round(np.arange(m) / frac).astype(np.int64))
                        want += int((sel < n_idle).sum())
            want_tot += want
            if want != hold_cnt[i]:
                bad_n.append((entries[i]["repo_id"], want, hold_cnt[i]))
            print(f"    {i:<4} {frac:>5g} {want:>14,} {hold_cnt[i]:>9,} {core_len[i]:>9,} "
                  f"{hold_cnt[i] / max(core_len[i], 1) * 100:>8.1f}%  {entries[i]['repo_id']}")
        print(f"    TOTAL          {want_tot:>14,} {total_hold:>9,} {total_core:>9,} "
              f"{total_hold / max(total_core, 1) * 100:>8.1f}%")
        check(not bad_n, "데이터셋별 hold 수 == bounds 에서 독립 계산한 stride 식",
              f"어긋남 {bad_n}" if bad_n else "")
        check(ds.num_frames == total_core + total_hold,
              f"num_frames == 코어 + hold ({total_core:,} + {total_hold:,})", f"{ds.num_frames:,}")
        off_items = [i for i, v in enumerate(bh) if not v]
        check(all(hold_cnt[i] == 0 for i in off_items),
              f"끈 항목 {off_items} 의 hold 샘플은 0개",
              f"{ {i: hold_cnt[i] for i in off_items} }")
        # (b)(c)(d) 샘플: hold 꼬리에서 무작위로 뽑아 재라벨·action·영상을 본다.
        tails = np.concatenate([np.arange(int(ds.offsets[i]) + core_len[i],
                                         int(ds.offsets[i]) + int(ds.lengths[i]))
                                for i in range(len(entries)) if hold_cnt[i]])
        n_h = min(int(args.hold_samples), len(tails))
        pick = np.random.default_rng(2).choice(tails, size=n_h, replace=False)
        bad_hot, bad_env, bad_act, bad_pad, bad_img, bad_raw, arm_gap = [], [], [], [], [], [], []
        for j in pick:
            j = int(j)
            i = int(np.searchsorted(ds.offsets, j, side="right") - 1)
            it = ds[j]
            want_prev = (int(ds.onehots[i][0]) - 1) % K
            hot = it[tm.STATE_KEY][-K:]
            if int(hot.argmax()) != want_prev or float(hot.sum()) != 1.0:
                bad_hot.append((i, j, int(hot.argmax()), want_prev))
            if envtok:
                ev = it.get(tm.ENV_STATE_KEY)
                if ev is None or not torch.equal(ev, hot):
                    bad_env.append((i, j))
            a = it[tm.ACTION_KEY]
            if not torch.equal(a, a[:1].expand_as(a)):          # K 행 전부 같다 (머물기)
                bad_act.append((i, j, "행이 서로 다르다"))
            elif float(a[:, 14:16].abs().max()) != 0.0:
                bad_act.append((i, j, f"베이스 {float(a[:, 14:16].abs().max()):.4f}"))
            elif prog and not np.allclose(a[:, 16].numpy(), 1.0, atol=1e-6):
                bad_act.append((i, j, f"progress {float(a[:, 16].min()):.4f}"))
            if bool(it[f"{tm.ACTION_KEY}_is_pad"].any()):
                bad_pad.append((i, j))
            # action 팔 12관절 vs state (정지 구간이므로 가까워야 한다 -- 수치는 아래 출력)
            gap = float(np.linalg.norm(a[0, tm.ARM].numpy() - it[tm.STATE_KEY][tm.ARM].numpy()))
            arm_gap.append(gap)
            # 영상: 가려지지 않았고, **플래그 없이 직접 읽은 같은 행**과 바이트 동일
            raw = ds.datasets[i][int(it["index"])]
            for key in ds.image_keys:
                if float(it[key].max()) <= 0.0:
                    bad_img.append((i, j, key.split(".")[-1]))
                if i not in ds.resize_from and not torch.equal(it[key], raw[key]):
                    bad_raw.append((i, j, key.split(".")[-1]))
        check(not bad_hot, f"⑩ hold {n_h}개 전부 원핫 argmax == 직전 단계 (task01 → {K - 1})",
              f"어긋남 {bad_hot[:5]}" if bad_hot else "")
        if envtok:
            check(not bad_env, "⑩ ENV 토큰도 직전 단계 (state 뒤 K칸과 동일)",
                  f"어긋남 {bad_env[:5]}" if bad_env else "")
        check(not bad_act, "⑩ action 청크가 K 행 전부 같고 베이스 0 · 진행도 1",
              f"어긋남 {bad_act[:5]}" if bad_act else "")
        check(not bad_pad, "⑩ action_is_pad 전부 False", f"어긋남 {bad_pad[:5]}" if bad_pad else "")
        check(not bad_img, "⑩ 영상이 가려지지 않았다 (max > 0 -- 드롭아웃 건너뜀)",
              f"가려진 것 {bad_img[:5]}" if bad_img else "")
        check(not bad_raw, "⑩ 영상이 **플래그 없이 직접 읽은 같은 행과 바이트 동일**",
              f"어긋남 {bad_raw[:5]}" if bad_raw else "")
        g = np.array(arm_gap)
        check(float(g.max()) <= args.hold_arm_tol,
              f"⑩ action 팔 12관절 L2 가 state 와 {args.hold_arm_tol} rad 안",
              f"중앙 {np.median(g):.4f} 최대 {g.max():.4f} rad")
        print(f"    action[0] 팔12 vs state L2 (rad): 중앙 {np.median(g):.4f}  "
              f"최대 {g.max():.4f}  (정지 중 기록된 명령이라 state 와 거의 같다)")

    # ── ⑪ image_affine 역검증 (§94.30, R3 카메라별 spec) ────────────────────────────
    affine = getattr(ds, "image_affine", None)
    if not affine:
        print("\n⑪ image_affine 없음 -- 건너뜀")
    else:
        # 코어 프레임에서만 뽑는다 -- hold 샘플은 설계상 증강을 건너뛴다(⑨ 와 같은 이유).
        pool = np.concatenate([np.arange(int(ds.offsets[i]), int(ds.offsets[i]) + core_len[i])
                               for i in range(len(entries))])
        n_a = min(int(args.affine_samples), len(pool))
        print(f"\n⑪ image_affine 역검증 ({n_a} 샘플, 코어 고정 시드 -- 증강 켬/끔 두 번 디코딩)")
        for a in affine:
            print(f"    spec keys={[k.split('.')[-1] for k in a['keys']]} p={a['p']:g} 회전 ±{a['degrees']:g}° "
                  f"이동 ±{a['translate'][0]:g}/{a['translate'][1]:g} 배율 {a['scale'][0]:g}~{a['scale'][1]:g}")
        want_p = {k: float(a["p"]) for a in affine for k in a["keys"]}
        keys = list(ds.image_keys)
        changed = {k: 0 for k in keys}        # 증강 켬 ≠ 끔
        live = {k: 0 for k in keys}           # 분모: 드롭아웃으로 가려지지 않은 샘플
        mx = {k: [] for k in keys}            # 바뀐 영상의 max|차|
        bad_other, bad_shape, bad_keys = [], [], []
        for j in np.random.default_rng(3).choice(pool, size=n_a, replace=False):
            j = int(j)
            st = ds._rng.getstate()
            it = ds[j]
            ds.image_affine = None
            ds._rng.setstate(st)              # 드롭아웃·task 동전을 같게 -- 차이는 증강뿐
            try:
                base = ds[j]
            finally:
                ds.image_affine = affine
            if set(it) != set(base):
                bad_keys.append((j, sorted(set(it) ^ set(base))))
            for k in base:
                if k in keys:
                    continue
                v, w = it.get(k), base[k]
                same = (torch.equal(v, w) if torch.is_tensor(w) and torch.is_tensor(v) else v == w)
                if not same:
                    bad_other.append((j, k))
            for k in keys:
                t, b = it[k], base[k]
                if t.shape != b.shape or t.dtype != b.dtype:
                    bad_shape.append((j, k.split(".")[-1]))
                    continue
                if torch.count_nonzero(b).item() == 0:
                    continue                  # 가려진 샘플 -- 증강 여부를 볼 수 없다
                live[k] += 1
                if not torch.equal(t, b):
                    changed[k] += 1
                    mx[k].append(float((t.float() - b.float()).abs().max()))
        print(f"    {'카메라':<22} {'기대 p':>7} {'실측':>7} {'바뀜/분모':>12} {'max|차| 최소/중앙':>18}")
        off, untouched, flat = [], [], []
        for k in keys:
            got = changed[k] / max(live[k], 1)
            name = k.split(".")[-1]
            m = np.array(mx[k]) if mx[k] else np.zeros(1)
            print(f"    {name:<22} {want_p.get(k, 0.0):>7.3f} {got:>7.3f} "
                  f"{f'{changed[k]}/{live[k]}':>12} {f'{m.min():.4f}/{np.median(m):.4f}':>18}")
            if k in want_p:
                if abs(got - want_p[k]) > args.affine_tol:
                    off.append((name, want_p[k], round(got, 4)))
                if changed[k] and not (float(m.min()) > 0.0 and bool(np.isfinite(m).all())):
                    flat.append(name)
            elif changed[k]:
                untouched.append((name, changed[k]))
        check(not off, f"⑪ spec 카메라별 바뀐 비율이 p ± {args.affine_tol}", f"어긋남 {off}" if off else "")
        check(not flat, "⑪ 바뀐 영상의 max|차| > 0", f"{flat}" if flat else "")
        check(not untouched, "⑪ spec 밖 카메라는 바이트 동일",
              f"바뀐 것 {untouched}" if untouched else
              f"({[k.split('.')[-1] for k in keys if k not in want_p] or '없음 -- 전부 spec 안'})")
        check(not bad_other, "⑪ 영상이 아닌 키(state·action·원핫…)는 증강 끈 것과 동일",
              f"어긋남 {bad_other[:5]}" if bad_other else "")
        check(not bad_shape and not bad_keys, "⑪ 키 집합·영상 shape/dtype 유지",
              f"{bad_shape[:5]} {bad_keys[:5]}" if bad_shape or bad_keys else "")

    # ── ⑫ state_dropout 역검증 (§94.62) ───────────────────────────────────────
    if not sdrop:
        print("\n⑫ state_dropout 없음 -- 건너뜀")
    else:
        p_want = float(sdrop["p"])
        dims = list(ds._sdrop_dims)
        fill = ds._sdrop_fill
        n_s = min(int(args.sdrop_samples), int(ds.num_frames))
        print(f"\n⑫ state_dropout 역검증 (p={p_want:g} dims={sdrop['dims']}, {n_s} 샘플, 전 구간 고정 시드 "
              f"-- 켬/끔 두 번 디코딩)")
        # (a) 채움 벡터: 저장될 통계(지금의 meta.stats)에서 독립으로 다시 계산해 대조한다.
        st_stats = ds.meta.stats[tm.STATE_KEY]
        mean32 = torch.as_tensor(np.asarray(st_stats["mean"], dtype=np.float64), dtype=torch.float32)
        std32 = torch.as_tensor(np.asarray(st_stats["std"], dtype=np.float64), dtype=torch.float32)
        check(dims == list(tm.ARM), "⑫ 칸 == ARM (그리퍼 6·13·베이스 14·15·원핫 16~ 제외)", f"{dims}")
        check(fill is not None and fill.dtype == torch.float32 and torch.equal(fill, mean32[dims]),
              "⑫ 채움 벡터 == 집계 stats state mean 의 그 칸 (float32)",
              f"[{', '.join(f'{v:.4f}' for v in (fill.tolist() if fill is not None else []))}]")
        normed = (fill - mean32[dims]) / (std32[dims] + 1e-8)
        check(bool((normed == 0).all()), "⑫ 정규화 후 정확히 0 ((fill − mean)/(std + 1e-8))",
              f"max|·| {float(normed.abs().max()):.3g}")
        # (b) 샘플: 켬/끔 두 번 읽는다. 끔 = 플래그 없는 코드 경로(동전도 안 뽑음). state_dropout 동전은
        # 전용 RNG(``_sdrop_rng``)라 ``_rng`` 를 소비하지 않는다 -- 그래서 ``_rng`` 만 켬 읽기 전 상태로 되돌리면
        # 끔 읽기가 task·재시도·image_dropout 동전을 똑같이 뽑고, 끝나면 ``_rng`` 가 켬 읽기 뒤 상태와 같아진다
        # (그것도 검사한다). 전용 RNG 는 끔 읽기가 건드리지 않으므로 되돌리지 않는다 -- 되돌리면 매 샘플이 같은
        # 동전을 다시 뽑는다(1차 감사 버그). 증강 카운터(image_affine)는 읽을 때마다 밀리므로 그때만 영상 비교를 뺀다.
        # 감사 재현성: 전용 RNG 를 고정 시드로 다시 만든다 (학습에서는 워커마다 initial_seed·rank 로 만든다).
        ds._sdrop_rng = random.Random("data_audit:12")
        ds._sdrop_pid = os.getpid()
        cmp_img = not getattr(ds, "image_affine", None)
        keys = set(ds.image_keys)
        keep = [d for d in range(int(s_shape[0])) if d not in dims]   # 그리퍼·베이스·원핫
        n_drop = 0
        bad_fill, bad_keep, bad_live, bad_other, bad_img, bad_keys = [], [], [], [], [], []
        bad_rng, bad_srng = [], []
        for j in np.random.default_rng(4).choice(int(ds.num_frames), size=n_s, replace=False):
            j = int(j)
            rs = ds._rng.getstate()
            it = ds[j]
            after = ds._rng.getstate()
            s_after = ds._sdrop_rng.getstate()
            ds._sdrop_p = None
            ds._rng.setstate(rs)
            try:
                base = ds[j]
            finally:
                ds._sdrop_p = p_want
            if ds._rng.getstate() != after:   # state_dropout 이 _rng 를 소비했다면 여기서 갈린다
                bad_rng.append(j)
                ds._rng.setstate(after)
            if ds._sdrop_rng.getstate() != s_after:
                bad_srng.append(j)
            if set(it) != set(base):
                bad_keys.append((j, sorted(set(it) ^ set(base))))
                continue
            s, b = it[tm.STATE_KEY], base[tm.STATE_KEY]
            if s.shape != b.shape or s.dtype != b.dtype:
                bad_keys.append((j, f"state {tuple(s.shape)} {s.dtype} vs {tuple(b.shape)} {b.dtype}"))
                continue
            dropped = not torch.equal(s[..., dims], b[..., dims])
            if dropped:
                n_drop += 1
                if not torch.equal(s[..., dims], fill.to(s.dtype).expand_as(s[..., dims])):
                    bad_fill.append(j)
            elif not torch.equal(s, b):
                bad_live.append(j)
            if not torch.equal(s[..., keep], b[..., keep]):
                bad_keep.append(j)
            for k in base:
                if k == tm.STATE_KEY or k in keys:
                    continue
                v, w = it[k], base[k]
                same = (torch.equal(v, w) if torch.is_tensor(w) and torch.is_tensor(v) else v == w)
                if not same:
                    bad_other.append((j, k))
            if cmp_img:
                bad_img += [(j, k.split(".")[-1]) for k in ds.image_keys if not torch.equal(it[k], base[k])]
        got = n_drop / max(n_s, 1)
        print(f"    팔 칸이 바뀐 샘플 {n_drop}/{n_s} = {got:.3f} (기대 {p_want:g})")
        check(abs(got - p_want) <= args.sdrop_tol, f"⑫ 드롭 비율이 p ± {args.sdrop_tol}",
              f"{got:.3f} vs {p_want:g}")
        # 드롭 0개면 공허 참이다 -- 0개가 문제인지는 위의 비율 검사가 판정한다 (p=0 매니페스트도 통과해야 한다).
        check(not bad_fill, "⑫ 드롭된 샘플의 팔 칸 == 채움 벡터 (정확히)",
              f"어긋남 {bad_fill[:5]}" if bad_fill else ("드롭 0개 -- 공허 참" if not n_drop else f"{n_drop}개"))
        check(not bad_live, "⑫ 드롭 안 된 샘플의 state 전체 == 플래그 끈 것",
              f"어긋남 {bad_live[:5]}" if bad_live else "")
        check(not bad_keep, f"⑫ 그리퍼·베이스·원핫 칸 {keep} == 플래그 끈 것 (전 샘플)",
              f"어긋남 {bad_keep[:5]}" if bad_keep else "")
        check(not bad_other, "⑫ state 밖 키(action·pad·ENV·index…)는 플래그 끈 것과 동일",
              f"어긋남 {bad_other[:5]}" if bad_other else "")
        check(not bad_keys, "⑫ 키 집합·state shape/dtype 유지", f"{bad_keys[:5]}" if bad_keys else "")
        check(not bad_rng, "⑫ state_dropout 이 _rng 를 소비하지 않는다 (task·image_dropout 동전 열 그대로)",
              f"어긋남 {bad_rng[:5]}" if bad_rng else "")
        check(not bad_srng, "⑫ 끔 읽기는 전용 동전 RNG 를 건드리지 않는다",
              f"어긋남 {bad_srng[:5]}" if bad_srng else "")
        if cmp_img:
            check(not bad_img, "⑫ 영상은 플래그 끈 것과 바이트 동일", f"어긋남 {bad_img[:5]}" if bad_img else "")
        else:
            print("    영상 비교 생략 -- image_affine 이 켜져 있어 증강 카운터가 읽을 때마다 밀린다")

    # ── ⑬ rel_eef / state_free 역검증 ─────────────────────────────────────────────
    if space == "joint" and not sfree:
        print("\n⑬ action_space=joint · state_free 없음 -- 건너뜀")
    else:
        kin = tm._eef_kin()
        print(f"\n⑬ action_space={space} state_free={sfree} 역검증")
        check(a_shape == [16], "⑬ features[action].shape == [16]", f"{a_shape}")
        if envtok:
            check(list(feats.get(tm.ENV_STATE_KEY, {}).get("shape") or []) == [K], f"⑬ features[{tm.ENV_STATE_KEY}] == [{K}]")
        if sfree and bhold:
            check(False, "⑬ state_free + boundary_hold 는 이 감사가 다루지 않는다 (⑩ 이 state 원핫을 읽는다)")
        ast = ds.meta.stats[tm.ACTION_KEY]
        nan = [k for k, v in ast.items() if not np.all(np.isfinite(np.asarray(v, dtype=np.float64)))]
        check(not nan, "⑬ action 통계에 NaN/inf 없음", f"{nan}" if nan else "")
        std = np.asarray(ast["std"], dtype=np.float64)
        check(bool((std >= 1e-6).all()), "⑬ action std ≥ floor 1e-6 (전 칸)",
              f"min {std.min():.3g} @ {int(std.argmin())}")
        print(f"    통계 키 {sorted(ast)}")
        print(f"    action mean {np.array2string(np.asarray(ast['mean']), precision=4, max_line_width=200)}")
        print(f"    action std  {np.array2string(std, precision=4, max_line_width=200)}")
        if space == "rel_eef":
            js = ds.joint_action_stats
            rest = [c for c in range(16) if c not in tm.ARM]
            check(js is not None, "⑬ joint_action_stats 가 있다 (joint_action_stats.json 재료)")
            print(f"    joint mean  {np.array2string(np.asarray(js['mean']), precision=4, max_line_width=200)}")
            print(f"    joint std   {np.array2string(np.asarray(js['std']), precision=4, max_line_width=200)}")
            check(not np.allclose(np.asarray(ast["mean"])[tm.ARM], np.asarray(js["mean"])[tm.ARM]),
                  "⑬ 팔 12칸 통계가 관절 통계와 다르다 (재계산됨)")
            check(all(np.allclose(np.asarray(ast[k])[rest], np.asarray(js[k])[rest]) for k in ("mean", "std", "min", "max")),
                  "⑬ 그리퍼·베이스 칸 통계는 관절 통계와 같다")
            print(f"    {'항목':<4} {'t 수':>7} {'stride':>6} {'값':>11} {'초':>6} {'회전최대°':>9} {'변위최대m':>9}  repo_id")
            for i, r in enumerate(ds.rel_eef_info):
                print(f"    {i:<4} {r['n_t']:>7,} {r['stride']:>6} {r['n_values']:>11,} {r['seconds']:>6.1f} "
                      f"{r['max_rot_deg']:>9.1f} {r['max_dp_m']:>9.3f}  {entries[i]['repo_id']}")
            tot = sum(r["seconds"] for r in ds.rel_eef_info)
            print(f"    통계 패스 합계 {tot:.1f} s ({len(ds.rel_eef_info)} 데이터셋)")
            # 독립 재계산: 데이터셋 0 을 다른 stride(약 3000 t)로 다시 재서 저장된 데이터셋 0 값과 대조한다.
            frames0 = ds.index_maps[0][:core_len[0]] if ds.index_maps[0] is not None else np.arange(len(ds.datasets[0]))
            r0 = ds.rel_eef_info[0]
            r1 = tm.rel_eef_action_values(ds.datasets[0], frames0, args.chunk, n_target=3000)
            dm = np.abs(r1["mean"] - r0["mean"]) / np.maximum(r0["std"], 1e-9)
            sr = r1["std"] / np.maximum(r0["std"], 1e-9)
            check(bool((dm < 0.1).all() and (sr > 0.8).all() and (sr < 1.25).all()),
                  "⑬ 데이터셋 0 상대 EEF 통계를 다른 stride 로 재계산해도 같다 (|Δmean| < 0.1σ, std 비 0.8~1.25)",
                  f"|Δmean|/σ 최대 {dm.max():.3f}, std 비 {sr.min():.3f}~{sr.max():.3f} (t {r1['n_t']} vs {r0['n_t']})")
        # 샘플: 켬/끔 두 번 읽는다 (끔 = 두 플래그를 내린 같은 데이터셋 -- 통계는 그대로라 샘플 경로만 바뀐다).
        n_r = min(int(args.reef_samples), int(ds.num_frames))
        idxs = np.random.default_rng(5).choice(int(ds.num_frames), size=n_r, replace=False)
        img_keys = set(ds.image_keys)
        cmp_img = not getattr(ds, "image_affine", None)
        bad_rel, bad_keep, bad_first, bad_back, bad_ph, bad_other = [], [], [], [], [], []
        back_max = dp0_max = rot0_max = 0.0
        # eef_kin.JOINT_LIMITS 밖 관절이 청크·q0 에 있으면 IK 가 한계로 클램프해 그 자세에 못 간다 -- 표현의 오류가
        # 아니라 한계 표와 데이터의 불일치라 따로 센다 (10/16 실측: gist task2 j4 1.5837 > 1.5708, IK 잔차 7 mm)
        oob, oob_max = [], 0.0
        lim = kin.JOINT_LIMITS
        arm = [c for a0, a1 in kin.ARM_SLICES for c in range(a0, a1)]
        keep_c = [c for c in range(16) if c not in arm]
        for j in idxs:
            j = int(j)
            rs = ds._rng.getstate()
            it = ds[j]
            after = ds._rng.getstate()
            ds.action_space, ds.state_free = "joint", False
            ds._rng.setstate(rs)
            try:
                base = ds[j]
            finally:
                ds.action_space, ds.state_free = space, sfree
            ds._rng.setstate(after)
            a, b = it[tm.ACTION_KEY], base[tm.ACTION_KEY]
            q = base[tm.STATE_KEY][:16]
            if space == "rel_eef":
                want = tm.apply_rel_eef_action(b, q)
                if not torch.equal(a, want):
                    bad_rel.append(j)
                if not torch.equal(a[:, keep_c], b[:, keep_c]):
                    bad_keep.append(j)
                an = a.double().numpy()
                for a0, a1 in kin.ARM_SLICES:
                    dp0_max = max(dp0_max, float(np.linalg.norm(an[0, a0:a0 + 3])))
                    rot0_max = max(rot0_max, float(np.linalg.norm(an[0, a0 + 3:a1])))
                back = tm.rel_chunk_to_joint(an, q.double().numpy())
                err = float(np.abs(back[:, arm] - b.double().numpy()[:, arm]).max())
                qq = np.concatenate([b.double().numpy()[:, arm], q.double().numpy()[None, arm]])
                outside = bool(((qq < np.tile(lim[:, 0], 2)) | (qq > np.tile(lim[:, 1], 2))).any())
                if outside:
                    oob.append((j, round(err, 4)))
                    oob_max = max(oob_max, err)
                    continue
                back_max = max(back_max, err)
                if err > args.reef_tol:
                    bad_back.append((j, round(err, 4)))
            elif not torch.equal(a, b):
                bad_rel.append(j)
            if sfree:
                s_ = it[tm.STATE_KEY]
                if tuple(s_.shape) != (1,) or s_.any():
                    bad_ph.append((j, tuple(s_.shape)))
            elif not torch.equal(it[tm.STATE_KEY], base[tm.STATE_KEY]):
                bad_ph.append((j, "state 가 바뀌었다"))
            for k in base:
                if k in (tm.ACTION_KEY, tm.STATE_KEY) or (k in img_keys and not cmp_img):
                    continue
                v, w = it.get(k), base[k]
                same = (torch.equal(v, w) if torch.is_tensor(w) and torch.is_tensor(v) else v == w)
                if not same:
                    bad_other.append((j, k))
        if space == "rel_eef":
            check(not bad_rel, f"⑬ 켬 action == apply_rel_eef_action(끔 action, 끔 state) ({n_r} 샘플)",
                  f"어긋남 {bad_rel[:5]}" if bad_rel else "")
            check(not bad_keep, "⑬ 그리퍼·베이스 칸 action 은 끔과 동일", f"어긋남 {bad_keep[:5]}" if bad_keep else "")
            check(dp0_max < args.reef_dp0 and rot0_max < args.reef_rot0,
                  f"⑬ action[0, 팔] 이 작은 값 (|dp| < {args.reef_dp0} m, |rotvec| < {args.reef_rot0} rad)",
                  f"최대 |dp| {dp0_max:.4f} m · |rotvec| {rot0_max:.4f} rad")
            check(not bad_back, f"⑬ chunk_to_joints 로 되돌린 관절이 원 action 과 {args.reef_tol} rad 안 "
                  f"(관절 한계 안 샘플 {n_r - len(oob)}개)",
                  f"최대 |차| {back_max:.5f} rad" + (f" 어긋남 {bad_back[:5]}" if bad_back else ""))
            print(f"    참고: eef_kin.JOINT_LIMITS 밖 관절이 청크·q0 에 있는 샘플 {len(oob)}/{n_r} -- IK 가 한계로 클램프해 "
                  f"되돌린 관절이 어긋난다 (최대 |차| {oob_max:.4f} rad) {oob[:5]}. 학습 경로(FK 만)에는 영향 없음, "
                  f"배포 IK 의 한계 표 문제")
        else:
            check(not bad_rel, "⑬ action 은 끔과 동일 (action_space=joint)", f"어긋남 {bad_rel[:5]}" if bad_rel else "")
        check(not bad_ph, "⑬ state: state_free 면 (1,) 0 자리표시, 아니면 끔과 동일",
              f"어긋남 {bad_ph[:5]}" if bad_ph else "")
        check(not bad_other, "⑬ 나머지 키(영상·pad·ENV·index…)는 끔과 동일", f"어긋남 {bad_other[:5]}" if bad_other else "")

    print("\n" + ("=" * 70))
    if FAILS:
        print(f"실패 {len(FAILS)}건:")
        for f in FAILS:
            print(f"  - {f}")
        sys.exit(1)
    print("전부 통과. 총 프레임·드롭 목록은 ① 표에서 직접 대조하라 (하드코딩 판정 안 함).")


if __name__ == "__main__":
    main()
