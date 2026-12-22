#!/usr/bin/env python3
"""Run R003.F.4B lifecycle, multi-context, aliasing, CPU-only & fault-injection suite under MTL_DEBUG_LAYER=1."""
from __future__ import annotations
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SCRIPT = EXP / "forth" / "lifecycle-r003f4b-test.fs"
EV = EXP / "evidence"
MODEL_08B = "/Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
GFORTH = os.environ.get("FORTHBRAIN_GFORTH", str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast"))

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
    env["LC_MODEL"] = MODEL_08B
    env["LC_MODE"] = mode
    if mode == "cpu_only":
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build" / "tmp" / "r003f4b" / "no-metal-libdir")
        env.pop("MTL_DEBUG_LAYER", None)
    else:
        env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
        env["MTL_DEBUG_LAYER"] = "1"
    if fail_phase:
        env["FORTHBRAIN_METAL_FAIL"] = fail_phase
    else:
        env.pop("FORTHBRAIN_METAL_FAIL", None)
    proc = subprocess.run(
        [GFORTH, str(SCRIPT)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    ok_token = {
        "normal": "LC_NORMAL_PASS",
        "cpu_only": "LC_CPU_ONLY_PASS",
    }.get(mode, "LC_FAULT_PASS")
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


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    results = [
        run_one("normal", None),
        run_one("cpu_only", None),
    ]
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
    (EV / "lifecycle-r003f4b.log").write_text("\n".join(log_lines) + "\n")
    (EV / "lifecycle-r003f4b.json").write_text(json.dumps({
        "all_pass": all(r["passed"] for r in results),
        "count": len(results),
        "results": [{k: v for k, v in r.items() if k not in ("stdout", "stderr")} for r in results],
    }, indent=2) + "\n")

    for r in results:
        tag = r["fail_phase"] or r["mode"]
        print(f"[LC {tag:16s}] passed={r['passed']} rc={r['returncode']} mtl_err={r['mtl_validation_error']}")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
