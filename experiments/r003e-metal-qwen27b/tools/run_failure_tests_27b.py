#!/usr/bin/env python3
"""Run Milestone 4 fault-injection and safety lifecycle tests on Qwen3.8-27B."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003e"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def run_one(label: str, test_mode: str, fault_phase: str | None = None) -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    if fault_phase:
        env["FORTHBRAIN_METAL_FAIL"] = fault_phase
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "R003E_MODEL": MODEL,
        "R003E_CONTEXT": "1024",
        "R003E_TEST": test_mode,
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
    })
    cmd = [GFORTH, str(EXP / "forth/failure-27b-test.fs")]
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(cmd, env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=180, task=f"r003e-fail-{label}")
    dt = time.monotonic() - t0
    (EVIDENCE / f"failure-{label}.log").write_text(out)
    ok = (code == 0) and any(tok in out for tok in ("SAFETY_LIFECYCLE_OK", "FAULT_NOCOPY_OK", "FAULT_T2_OK"))
    print(f"  {label:28s}: {'PASS' if ok else 'FAIL'} (rc={code}, {dt:.1f}s)", flush=True)
    return {"label": label, "test_mode": test_mode, "fault_phase": fault_phase, "exit_code": code, "wall_s": round(dt, 2), "ok": ok}


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        ("lifecycle-safety", "lifecycle", None),
        ("fault-buffer_nocopy", "fault_nocopy", "buffer_nocopy"),
        ("fault-group_command", "fault_t2", "group_command"),
        ("fault-group_encoder", "fault_t2", "group_encoder"),
        ("fault-group_encode", "fault_t2", "group_encode"),
        ("fault-group_commit", "fault_t2", "group_commit"),
        ("fault-group_wait", "fault_t2", "group_wait"),
        ("fault-group_gpu_error", "fault_t2", "group_gpu_error"),
    ]
    results = [run_one(*c) for c in cases]
    all_ok = all(r["ok"] for r in results)
    (EVIDENCE / "failure-validation-27b.json").write_text(json.dumps({
        "model": MODEL, "total": len(results), "passed": sum(1 for r in results if r["ok"]),
        "all_ok": all_ok, "results": results,
    }, indent=2) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
