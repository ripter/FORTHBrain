#!/usr/bin/env python3
"""Run the broad unittest discovery for 009I.4D.1 and record regression-results.json."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = Path(__file__).resolve().parents[1]
OUT_JSON = EXP_DIR / "regression-results.json"
LOG_DIR = ROOT / "build/009i4d1"
LOG_PATH = LOG_DIR / "unittest_discover.log"
START_COMMIT = "fee3357ca0063775954ed61b0c6280b2b3edb26f"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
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

    cmd = ["python3", "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"]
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
    status = "OK" if (
        proc.returncode == 0 and failed == 0 and errors == 0 and skipped == 0 and total >= 258
    ) else "FAILED"

    result = {
        "experiment": "009I.4D.1",
        "starting_commit": START_COMMIT,
        "previous_broad_regression_baseline": {
            "total": 258,
            "passed": 258,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
        },
        "broad_unittest_discovery": {
            "command": "PATH=\"/Users/<user>/local/gforth-1.0.2/bin:$PATH\" TERM=xterm-256color FORTHBRAIN_LIBDIR=\"$PWD/build\" XDG_CACHE_HOME=\"$PWD/build/gforth-cache-009\" OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test_*.py' -v",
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
        f"Broad regression: status={status} total={total} passed={passed} "
        f"failed={failed} errors={errors} skipped={skipped} elapsed={elapsed}s"
    )
    if status != "OK":
        print(combined[-4000:])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
