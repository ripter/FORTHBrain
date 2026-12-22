#!/usr/bin/env python3
"""Run R003.F.4A Q3 lifecycle & fault-injection suite under MTL_DEBUG_LAYER=1."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments" / "r003f4a-metal-execution-graph"
SCRIPT = EXP / "forth" / "lifecycle-r003f4a-test.fs"
EV = EXP / "evidence"
MODEL_08B = "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"

FAULT_PHASES = [
    "buffer",
    "group_command",
    "group_encoder",
    "group_encode",
    "group_barrier",
    "group_commit",
    "group_wait",
    "group_gpu_error",
]

def run_one(mode: str, fail_phase: str | None = None) -> dict:
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(ROOT / "build" / "cache")
    env["MTL_DEBUG_LAYER"] = "1"
    env["LC_MODEL"] = MODEL_08B
    env["LC_MODE"] = mode
    if fail_phase:
        env["FORTHBRAIN_METAL_FAIL"] = fail_phase
    else:
        env.pop("FORTHBRAIN_METAL_FAIL", None)
    proc = subprocess.run(
        ["gforth", str(SCRIPT)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ok_token = "LC_NORMAL_PASS" if mode == "normal" else "LC_FAULT_PASS"
    passed = (proc.returncode == 0 and ok_token in proc.stdout)
    stderr_filtered = "\n".join(
        ln for ln in proc.stderr.splitlines() if "Metal API Validation Enabled" not in ln
    )
    mtl_err = ("Metal API Validation" in stderr_filtered
               or "failed assertion" in stderr_filtered.lower()
               or "mtldebug" in stderr_filtered.lower())
    return {
        "mode": mode,
        "fail_phase": fail_phase,
        "returncode": proc.returncode,
        "passed": passed and (not mtl_err),
        "mtl_validation_error": mtl_err,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
    }

def main():
    results = []
    results.append(run_one("normal", None))
    for phase in FAULT_PHASES:
        results.append(run_one("fault", phase))

    log_lines = []
    for r in results:
        hdr = f"=== {r['mode']}" + (f":{r['fail_phase']}" if r["fail_phase"] else "") + f" passed={r['passed']} rc={r['returncode']} mtl_err={r['mtl_validation_error']} ==="
        log_lines.append(hdr)
        if r["stdout"]:
            log_lines.append(r["stdout"])
        if r["stderr"]:
            log_lines.append("[STDERR] " + r["stderr"])
    (EV / "lifecycle-r003f4a.log").write_text("\n".join(log_lines) + "\n")
    (EV / "lifecycle-r003f4a.json").write_text(json.dumps({
        "all_pass": all(r["passed"] for r in results),
        "count": len(results),
        "results": [{k: v for k, v in r.items() if k not in ("stdout", "stderr")} for r in results],
    }, indent=2) + "\n")

    for r in results:
        tag = r["fail_phase"] or "normal"
        print(f"[LC {tag:16s}] passed={r['passed']} rc={r['returncode']} mtl_err={r['mtl_validation_error']}")
    sys.exit(0 if all(r["passed"] for r in results) else 1)

if __name__ == "__main__":
    main()
