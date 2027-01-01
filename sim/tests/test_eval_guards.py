#!/usr/bin/env python
"""평가 스크립트 둘의 멈춤 장치를 가짜 값으로 시험한다 -- 모델 · 데이터셋 · GPU 없이 ``main()`` 만 돈다.

  ① 모든 데이터셋이 실패하면 종료 코드가 0 이 아니고 빈 결과 파일을 남기지 않는다
  ② 학습 때와 채점 때의 베이스 상태 표현이 다르면 멈춘다
  ③ 같은 데이터셋이 목록에 두 번 있으면 시작하지 않는다

사용 (pytest 가 없어 그냥 파이썬으로 돈다)::

    sim/.venv/bin/python sim/tests/test_eval_guards.py [--scripts-dir <다른 체크아웃의 sim/scripts>]
"""
import argparse
import importlib.util
import inspect
import json
import sys
import tempfile
import types
from pathlib import Path

ROW = dict.fromkeys(("frames", "arm_mae", "grip_mae", "rot_pred", "rot_true", "rot_err", "fwd_pred",
                     "fwd_true", "fwd_err", "trot_pred", "trot_true", "base_step_mae"), 1.0) | {"episode": 0}
CFG = types.SimpleNamespace(chunk_size=30, n_action_steps=30, temporal_ensemble_coeff=None, input_features={})


def load(folder, name):
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(mod, rollout, entries, trained=None, beside=False, extra=(), old_result=False):
    """가짜 rollout 으로 main() 을 돌려 (종료 코드, 까닭, 결과 JSON, 일부 결과 JSON) 을 돌려준다. 없으면 None."""
    signature = mod.__dict__.setdefault("_signature", inspect.signature(mod.rollout))

    def checked(*a, **k):
        signature.bind(*a, **k)             # 진짜 rollout() 이 못 받는 호출이면 여기서 실패한다
        return rollout(*a, **k)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ckpt = tmp / "run/checkpoints/000010/pretrained_model"
        ckpt.mkdir(parents=True)
        if trained is not None:
            (ckpt if beside else tmp / "run").joinpath("multi_manifest.json").write_text(json.dumps([trained]))
        man, out = tmp / "man.json", tmp / "out.json"
        man.write_text(json.dumps(entries))
        if old_result:
            out.write_text(json.dumps({"per_dataset": {"옛것": [ROW]}}))
        mod.rollout = checked
        if hasattr(mod, "load_with_ensemble"):
            mod.load_with_ensemble = lambda *a: (CFG, None, None, None)
        else:
            mod._eo.load_policy = lambda *a, **k: (CFG, None, None, None)
            mod.tm.checkpoint_action_space = lambda *a, **k: ("joint", False)
        old, sys.argv = sys.argv, ["x", "--checkpoint", str(ckpt), "--manifest", str(man), "--out", str(out), *extra]
        code, why = 0, ""
        try:
            mod.main()
        except SystemExit as exc:
            code, why = (exc.code, "") if isinstance(exc.code, int) else (1, str(exc.code))
        finally:
            sys.argv = old
        return code, why, *(json.loads(p.read_text()) if p.exists() else None
                            for p in (out, tmp / "out.partial.json"))


def good(entry, *a, **k):
    return [dict(ROW)]


def broken(entry, *a, **k):
    raise RuntimeError("가짜 고장")


def half(entry, *a, **k):
    return broken(entry) if entry["repo_id"] == "b" else good(entry)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scripts-dir", type=Path, default=Path(__file__).resolve().parents[1] / "scripts")
    folder = ap.parse_args().scripts_dir
    A, B = {"repo_id": "a", "base_state": "zero"}, {"repo_id": "b", "base_state": "zero"}
    VEL = {"repo_id": "a", "base_state": "vel"}
    results = []

    def check(name, ok, got):
        results.append(ok)
        print(f"{'통과' if ok else '실패'}  {name}  -> 종료 {got[0]} {got[1][:150]}")

    for name in ("eval_rollout", "eval_rollout_ens"):
        mod = load(folder, name)
        original = mod.rollout
        r = run(mod, good, [A, B], trained=A)
        check(f"{name} · 정상이면 종료 0 과 결과 둘", r[0] == 0 and set(r[2]["per_dataset"]) == {"a", "b"}
              and "failed" not in r[2], r)
        r = run(mod, broken, [A, B], trained=A)
        check(f"{name} · ① 모두 실패", r[0] != 0 and "가짜 고장" in r[1] and r[2] is None, r)
        r = run(mod, broken, [A], trained=A, old_result=True)
        check(f"{name} · ① 모두 실패하면 지난 결과가 새 결과로 안 읽힘", r[0] != 0 and r[2] is None, r)
        r = run(mod, lambda *a, **k: [], [A], trained=A)
        check(f"{name} · ① 에피소드가 하나도 없음", r[0] != 0 and r[2] is None, r)
        r = run(mod, half, [A, B], trained=A)
        check(f"{name} · ① 일부 실패는 성공분을 남기고 알림", r[0] != 0 and r[2] is None and r[3] is not None
              and set(r[3]["per_dataset"]) == {"a"} and set(r[3]["failed"]) == {"b"}, r)
        r = run(mod, good, [A, A | {"episodes": [1]}], trained=A)
        check(f"{name} · ③ 같은 데이터셋 두 번", r[0] != 0 and "두 번" in r[1] and r[2] is None, r)
        # ② eval_rollout 은 rollout() 안에서 대조하므로 진짜 rollout 을 부르되 데이터셋 여는 곳만 가짜로 둔다
        if name == "eval_rollout":
            meta = types.SimpleNamespace(fps=30.0)
            mod.LeRobotDatasetMetadata = lambda *a, **k: meta
            mod.LeRobotDataset = lambda *a, **k: None
            mod.resolve_delta_timestamps = lambda *a: None
            mod._eo.episode_spans = lambda *a: {0: (0, 1)}
            stub = original
        else:
            stub = good
        for beside in (False, True):
            r = run(mod, stub, [VEL], trained=A, beside=beside)
            where = "허브에서 받은 사본 자리" if beside else "학습 폴더 자리"
            check(f"{name} · ② 학습 zero · 채점 vel ({where})", r[0] != 0 and "학습됐는데" in r[1] and r[2] is None, r)
        AODOM = A | {"base_action": "odom"}
        r = run(mod, stub, [A], trained=AODOM)
        check(f"{name} · ② 학습 행동 odom · 채점 vel", r[0] != 0 and "학습됐는데" in r[1] and r[2] is None, r)
        r = run(mod, stub, [A], trained=A)   # eval_rollout 은 대조를 지난 뒤 가짜 데이터셋(None)에서 멈춘다
        check(f"{name} · ② 표현이 같으면 막지 않음", "학습됐는데" not in r[1]
              and (r[0] == 0 or "NoneType" in r[1]), r)
        if name == "eval_rollout_ens":
            SODOM = {"repo_id": "a", "base_state": "odom"}
            r = run(mod, good, [SODOM], trained=SODOM)
            check(f"{name} · ② 누적 상태(odom)는 다루지 않음", r[0] != 0 and "다루지 않는다" in r[1], r)
            odom = {"repo_id": "a", "base_state": "zero", "base_action": "odom"}
            r = run(mod, good, [odom], trained=odom)
            check(f"{name} · ② 누적 목표(odom)는 다루지 않음", r[0] != 0 and r[2] is None, r)
            r = run(mod, good, [A], trained=None)
            check(f"{name} · 사본이 없으면 막지 않음", r[0] == 0 and r[2] is not None, r)
        else:
            r = run(mod, good, [A, B], trained=A, extra=("--datasets", "a", "없는것"))
            check(f"{name} · ① 고른 데이터셋 하나가 목록에 없음", r[0] != 0 and r[2] is None, r)

    print(f"{sum(results)}/{len(results)} 통과")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
