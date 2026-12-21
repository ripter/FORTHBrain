#!/usr/bin/env python3
"""Run R003.F.2 fault-safety, lifecycle, and MTL_DEBUG_LAYER=1 validation."""
from __future__ import annotations
import importlib.util
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
TMP = ROOT / "build/tmp/r003f2"
PID_DIR = TMP / "pids"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))
MODEL_27B = os.environ.get("FORTHBRAIN_QWEN38_27B", str(Path.home() / "dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"))
MODEL_08B = os.environ.get("FORTHBRAIN_QWEN35_08B", str(Path.home() / "dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"))

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
bench_pids = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(bench_pids)


def run_case(label: str, model: str, test: str, fail_phase: str | None = None,
             debug_layer: bool = False) -> dict:
    env = os.environ.copy()
    env.pop("FORTHBRAIN_METAL_FAIL", None)
    env.update({
        "TMPDIR": str(TMP),
        "XDG_CACHE_HOME": str(ROOT / "build/cache"),
        "FORTHBRAIN_LIBDIR": str(ROOT / "build"),
        "R003F2_MODEL": model,
        "R003F2_TEST": test,
        "FORTHBRAIN_METAL_WEIGHT_MODE": "nocopy",
        "FORTHBRAIN_METAL_KERNEL": "opt",
    })
    if fail_phase:
        env["FORTHBRAIN_METAL_FAIL"] = fail_phase
    if debug_layer:
        env["MTL_DEBUG_LAYER"] = "1"
    t0 = time.monotonic()
    code, out = bench_pids.run_recorded(
        [GFORTH, str(EXP / "forth/failure-r003f2-test.fs")],
        env=env, cwd=ROOT, pid_dir=PID_DIR, timeout=180,
        task=f"r003f2-fail-{label}",
    )
    dt = time.monotonic() - t0
    (EVIDENCE / f"failure-{label}.log").write_text(out)
    ok = (code == 0 and "PASS test=" in out and "live_bufs=0 live_grps=0" in out)
    if debug_layer and ("Metal API Validation" in out and "Error" in out):
        ok = False
    print(f"  {label:24s}: {'PASS' if ok else 'FAIL'} (rc={code}, {dt:.1f}s)", flush=True)
    return {"label": label, "exit_code": code, "wall_s": round(dt, 2), "ok": ok}


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    PID_DIR.mkdir(parents=True, exist_ok=True)
    cases = [
        ("27b-direct-debug", MODEL_27B, "direct_close", None, True),
        ("08b-direct-debug", MODEL_08B, "direct_close", None, True),
        ("27b-switch-close", MODEL_27B, "switch_close", None, False),
        ("27b-nocopy-fault", MODEL_27B, "nocopy_fault", "buffer_nocopy", False),
        ("27b-group-command", MODEL_27B, "group_command", "group_command", False),
        ("27b-group-encoder", MODEL_27B, "group_encoder", "group_encoder", False),
        ("27b-group-encode", MODEL_27B, "group_encode", "group_encode", False),
        ("27b-group-commit", MODEL_27B, "group_commit", "group_commit", False),
        ("27b-group-wait", MODEL_27B, "group_wait", "group_wait", False),
        ("27b-group-gpu-error", MODEL_27B, "group_gpu_error", "group_gpu_error", False),
    ]
    results = [run_case(*c) for c in cases]
    all_ok = all(r["ok"] for r in results)
    (EVIDENCE / "failure-validation.json").write_text(json.dumps({
        "total": len(results), "passed": sum(1 for r in results if r["ok"]),
        "all_ok": all_ok, "results": results,
    }, indent=2) + "\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
