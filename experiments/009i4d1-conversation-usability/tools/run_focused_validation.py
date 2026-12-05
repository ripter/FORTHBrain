#!/usr/bin/env python3
"""Run the focused conversation/usability regression set and archive its log."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
LOG_PATH = EXP_DIR / "evidence/focused-unittest.log"
OUT_JSON = EXP_DIR / "focused-results.json"

MODULES = [
    "tests.test_conversation_usability_009i4d1",
    "tests.test_chat_sessions_009g1",
    "tests.test_qwen_foundations_009d",
    "tests.test_incremental_conversation_009i4c",
    "tests.test_batched_prefill_009i4d",
    "tests.test_public_engine_009b",
]


def main() -> int:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = f"/Users/<user>/local/gforth-1.0.2/bin:{env.get('PATH', '')}"
    env["TERM"] = "xterm-256color"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    env["OPENBLAS_NUM_THREADS"] = "1"
    for key in (
        "FORTHBRAIN_PORTABLE_CORE",
        "FORTHBRAIN_UPDATE_ARCHIVES",
        "FORTHBRAIN_BATCH_SIZE",
        "FORTHBRAIN_STATE_REUSE",
    ):
        env.pop(key, None)

    cmd = ["python3", "-m", "unittest", "-v", *MODULES]
    started = time.monotonic()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    elapsed = round(time.monotonic() - started, 3)
    combined = proc.stdout + "\n" + proc.stderr
    LOG_PATH.write_text(combined)

    total = failed = errors = skipped = 0
    match = re.search(r"Ran (\d+) tests in ([0-9.]+)s", combined)
    if match:
        total = int(match.group(1))
    match = re.search(r"FAILED \(([^)]+)\)", combined)
    if match:
        parts = match.group(1)
        for key, pattern in (("failed", r"failures=(\d+)"),
                             ("errors", r"errors=(\d+)"),
                             ("skipped", r"skipped=(\d+)")):
            found = re.search(pattern, parts)
            if found:
                if key == "failed":
                    failed = int(found.group(1))
                elif key == "errors":
                    errors = int(found.group(1))
                else:
                    skipped = int(found.group(1))
    else:
        found = re.search(r"OK \(skipped=(\d+)\)", combined)
        if found:
            skipped = int(found.group(1))

    passed = total - failed - errors - skipped
    status = "OK" if proc.returncode == 0 and failed == 0 and errors == 0 else "FAILED"
    result = {
        "experiment": "009I.4D.1",
        "modules": MODULES,
        "focused": {
            "command": "FORTHBRAIN_LIBDIR=\"$PWD/build\" python3 -m unittest -v " + " ".join(MODULES),
            "total": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped": skipped,
            "elapsed_seconds": elapsed,
            "status": status,
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Focused: status={status} total={total} passed={passed} "
        f"failed={failed} errors={errors} skipped={skipped} elapsed={elapsed}s"
    )
    if status != "OK":
        print(combined[-4000:])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
