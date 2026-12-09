#!/usr/bin/env python3
"""010C.2.R driver: run the bounded Qwen3.8-27B long-position probe with
process-ownership bookkeeping (tools/bench-pids.py)."""
from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)

GFORTH = os.environ.get(
    "FORTHBRAIN_GFORTH", "/Users/<user>/local/gforth-1.0.2/bin/gforth-fast")
SCRIPT = str(ROOT / "build" / "tmp" / "010c2r" / "scripts" / "long-position-27b.fs")
PID_DIR = bp.pid_dir_for("010c2r", ROOT)

env = os.environ.copy()
env["TERM"] = "dumb"
env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
env["XDG_CACHE_HOME"] = str(ROOT / "build" / "gforth-cache-010b")
env["OPENBLAS_NUM_THREADS"] = "1"

t0 = time.time()
rc, out = bp.run_recorded(
    [GFORTH, SCRIPT],
    env=env,
    cwd=str(ROOT),
    pid_dir=PID_DIR,
    timeout=5400,
    task="010c2r-long-position-27b",
)
elapsed = time.time() - t0
log = ROOT / "build" / "tmp" / "010c2r" / "logs" / "long-position-27b.out"
log.write_text(out)
print(f"rc={rc} elapsed_s={elapsed:.1f}")
print(out[-4000:])
sys.exit(rc)
