#!/usr/bin/env python3
"""Bounded, PID-tracked Gforth/Metal qualification driver for R003.F.4C.2.

Runs a Gforth qualification script attached to a pty (incremental capture,
line-buffered) with a wall-clock timeout.  On timeout: SIGTERM first, then
SIGKILL as a backstop.  All owned PIDs are recorded under
build/tmp/r003f4c2/pids via tools/bench-pids.py and verified at exit.

Environment set for the child:
  MTL_DEBUG_LAYER=1              (unless --no-debug-layer)
  FORTHBRAIN_LIBDIR=<root>/build/tmp/r003f4c2/lib   (this assignment's
                                   locally built bridge, isolated from the
                                   shared build/ library)
  XDG_CACHE_HOME=<root>/build/cache
  TMPDIR=<root>/build/tmp/r003f4c2

Usage:
  run_qual.py [label] [timeout_s] [script_path] [--no-debug-layer]
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import pty
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ASG = ROOT / "build/tmp/r003f4c3"
PIDS = ASG / "pids"
LOGS = ASG / "logs"
GFORTH = str(Path.home() / "local/gforth-1.0.2/bin/gforth-fast")
DEFAULT_SCRIPT = ("experiments/r003f4c3-metal-deltanet-integration/forth/"
                  "qualify-exceptional-fidelity.fs")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("label", nargs="?", default="repro")
    ap.add_argument("timeout_s", nargs="?", type=float, default=600.0)
    ap.add_argument("script_path", nargs="?", default=DEFAULT_SCRIPT)
    ap.add_argument("--no-debug-layer", action="store_true")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location(
        "bench_pids", ROOT / "tools/bench-pids.py")
    bp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bp)  # type: ignore[union-attr]

    ASG.mkdir(parents=True, exist_ok=True)
    PIDS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"qualify-{args.label}.log"
    err_path = LOGS / f"qualify-{args.label}.err"

    env = dict(os.environ)
    if not args.no_debug_layer:
        env["MTL_DEBUG_LAYER"] = "1"
    else:
        env.pop("MTL_DEBUG_LAYER", None)
    env["FORTHBRAIN_LIBDIR"] = str(ROOT / "build")
    env["XDG_CACHE_HOME"] = str(ROOT / "build/cache")
    env["TMPDIR"] = str(ASG)

    tracker = bp.OwnedProcessTracker(PIDS, task=f"r003f4c3-qualify-{args.label}")
    tracker.record_own()

    master, slave = pty.openpty()
    err_f = open(err_path, "wb")
    out_f = open(log_path, "wb")
    proc = subprocess.Popen(
        [GFORTH, args.script_path],
        cwd=str(ROOT), env=env, stdin=slave, stdout=slave, stderr=err_f,
        start_new_session=True,
    )
    os.close(slave)
    tracker.record_child(proc.pid, task=f"r003f4c3-qualify-{args.label}")

    deadline = time.monotonic() + args.timeout_s
    killed = None

    def drain(timeout: float = 0.2) -> None:
        while True:
            r, _, _ = select.select([master], [], [], timeout)
            timeout = 0.0
            if not r:
                return
            try:
                data = os.read(master, 65536)
            except OSError:
                return
            if not data:
                return
            out_f.write(data)
            out_f.flush()

    while proc.poll() is None and time.monotonic() < deadline:
        drain(0.5)

    if proc.poll() is None:
        killed = "term"
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        t0 = time.monotonic()
        while proc.poll() is None and time.monotonic() - t0 < 8:
            drain(0.3)
        if proc.poll() is None:
            killed = "kill"
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    drain(0.3)
    rc = proc.wait()
    out_f.close()
    err_f.close()
    os.close(master)
    tracker.cleanup_owned(kill=False)
    tracker.remove_own()
    ok = bp.verify_no_owned(PIDS)

    print(f"rc={rc} killed={killed} no_owned_remain={ok}")
    print(f"stdout_log={log_path} bytes={log_path.stat().st_size}")
    print(f"stderr_log={err_path} bytes={err_path.stat().st_size}")
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
