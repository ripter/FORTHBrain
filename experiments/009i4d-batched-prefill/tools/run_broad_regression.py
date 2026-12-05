#!/usr/bin/env python3
"""Run the single broad unittest discovery run for Experiment 009I.4D and record regression-results.json."""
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
LOG_DIR = ROOT / "build/009i4d"
LOG_PATH = LOG_DIR / "unittest_discover.log"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = f"/Users/<user>/local/gforth-1.0.2/bin:{env.get('PATH', '')}"
    env["TERM"] = "xterm-256color"
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/gforth-cache-009")
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.pop("FORTHBRAIN_PORTABLE_CORE", None)
    env.pop("FORTHBRAIN_UPDATE_ARCHIVES", None)
    env.pop("FORTHBRAIN_BATCH_SIZE", None)

    cmd = ["python3", "-m", "unittest", "discover", "-s", "tests", "-v"]
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    elapsed = round(time.monotonic() - t0, 3)
    combined = proc.stdout + "\n" + proc.stderr
    LOG_PATH.write_text(combined)

    m_ran = re.search(r"Ran (\d+) tests in ([0-9.]+)s", combined)
    total = int(m_ran.group(1)) if m_ran else 0
    failed = 0
    errors = 0
    skipped = 0
    m_fail = re.search(r"FAILED \(([^)]+)\)", combined)
    if m_fail:
        parts = m_fail.group(1)
        mf = re.search(r"failures=(\d+)", parts)
        me = re.search(r"errors=(\d+)", parts)
        ms = re.search(r"skipped=(\d+)", parts)
        if mf:
            failed = int(mf.group(1))
        if me:
            errors = int(me.group(1))
        if ms:
            skipped = int(ms.group(1))
    else:
        ms = re.search(r"OK \(skipped=(\d+)\)", combined)
        if ms:
            skipped = int(ms.group(1))

    passed = total - failed - errors - skipped
    status = "OK" if (proc.returncode == 0 and failed == 0 and errors == 0 and skipped == 0 and total > 251) else "FAILED"

    res = {
        "experiment": "009I.4D",
        "starting_commit": "79dfd0ae178abe05821c005912a65a324f09a350",
        "milestone_commits": {
            "milestone_a_contract_and_baseline": "2253d3bac63e92674891d308ac654539c01713ee",
            "milestone_b_native_batched_gemm": "2899b803281fac609ea3e2730a472a67397431cb",
            "milestone_c_architecture_and_cli_integration": "d2083b6c3769be5320e699e622a3858865996d73",
        },
        "previous_broad_regression_baseline": {
            "total": 251,
            "passed": 251,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
        },
        "broad_unittest_discovery": {
            "command": "PATH=\"/Users/<user>/local/gforth-1.0.2/bin:$PATH\" TERM=xterm-256color FORTHBRAIN_LIBDIR=\"$PWD/build\" XDG_CACHE_HOME=\"$PWD/build/gforth-cache-009\" OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -v",
            "total": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped": skipped,
            "elapsed_seconds": elapsed,
            "status": status,
        },
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Broad regression finished: status={status} total={total} passed={passed} failed={failed} errors={errors} skipped={skipped} elapsed={elapsed}s")
    if status != "OK":
        print(combined[-4000:])
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
