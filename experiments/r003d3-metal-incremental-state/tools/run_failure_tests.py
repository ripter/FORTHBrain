#!/usr/bin/env python3
"""Run R003.D.3 Milestone 4 failure, exception, backend-switch, and cancellation tests."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003d3"
PID_DIR = TMP / "pids"
CACHE = ROOT / "build/cache"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def base_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.pop("FORTHBRAIN_FAULT_PHASE", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(CACHE),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "FORTHBRAIN_QWEN35_08B": MODEL,
        "FORTHBRAIN_SMOLLM2": str(ROOT / "build/models/SmolLM2-135M-Instruct-Q4_0.gguf"),
        "FORTHBRAIN_MODELS_DIR": str(Path(MODEL).parent),
        "FORTHBRAIN_METAL_MODE": "grouped",
        "FORTHBRAIN_STATE_REUSE": "on",
    })
    return env


def run_case(name: str, cmd: list[str], env: dict[str, str], marker: str, timeout: int = 180) -> dict:
    code, out = bench_pids.run_recorded(cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=timeout, task=f"r003d3-{name}")
    log = EVIDENCE / f"test-failure-{name}.log"
    log.write_text(f"# cmd={json.dumps(cmd)}\n" + out)
    ok = (code == 0 and marker in out)
    print(f"failure {name}: {'PASS' if ok else 'FAIL'} (rc={code})", flush=True)
    if not ok:
        raise RuntimeError(f"{name} failed rc={code}\n{out[-2000:]}")
    return {"name": name, "exit": code, "ok": ok, "marker": marker, "log": str(log.relative_to(EXP))}


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    cases = []
    # Normal lifecycle: mid-batch CPU exceptions (both block types), batch failure,
    # mid-prefill chunk-2 interruption, fb-close with pending committed group,
    # backend switches, model reload, cross-arch refusal.
    cases.append(run_case(
        "lifecycle",
        [GFORTH, str(EXP / "forth/failure-cancel-test.fs")],
        base_env(),
        "R003D3_FAILURE_CANCEL_OK",
    ))
    # All 7 GPU dispatch/group fault phases injected STRICTLY during incremental Turn 2
    for phase in ("dispatch", "group_command", "group_encoder", "group_encode", "group_commit", "group_wait", "group_gpu_error"):
        e = base_env()
        e["FORTHBRAIN_FAULT_PHASE"] = phase
        cases.append(run_case(
            f"t2-fault-{phase}",
            [GFORTH, str(EXP / "forth/failure-cancel-test.fs")],
            e,
            f"R003D3_FAULT_T2_OK phase={phase}",
        ))
    # Group bridge + all 6 bridge fault phases
    cases.append(run_case(
        "group-bridge-normal",
        [GFORTH, str(EXP / "forth/group-bridge-test.fs")],
        base_env(),
        "R003D1_GROUP_BRIDGE_TEST_OK",
    ))
    for phase in ("group_command", "group_encoder", "group_encode", "group_commit", "group_wait", "group_gpu_error"):
        e = base_env()
        e["FORTHBRAIN_METAL_FAIL"] = phase
        cases.append(run_case(
            f"group-bridge-fault-{phase}",
            [GFORTH, str(EXP / "forth/group-bridge-test.fs")],
            e,
            f"R003D1_GROUP_FAULT_OK phase={phase}",
        ))
    assert bench_pids.verify_no_owned(PID_DIR), "owned processes remained"
    (EVIDENCE / "failure-cancel-validation.json").write_text(json.dumps({
        "ok": all(c["ok"] for c in cases),
        "total": len(cases),
        "passed": sum(1 for c in cases if c["ok"]),
        "cases": cases,
    }, indent=2) + "\n")
    print(f"FAILURE & CANCELLATION VALIDATION: {len(cases)}/{len(cases)} PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
