#!/usr/bin/env python3
"""R003.A thin orchestration wrapper with repository-standard PID ownership.

The command remains the Forth benchmark itself.  Python only records process
ownership, enforces a timeout, and preserves the exact combined output log.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
_PID_API = runpy.run_path(str(ROOT / "tools" / "bench-pids.py"))
run_recorded = _PID_API["run_recorded"]
verify_no_owned = _PID_API["verify_no_owned"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--task", default="r003-benchmark")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a command is required after --")
    pid_dir = ROOT / "build" / "tmp" / "r003" / "pids"
    returncode, output = run_recorded(
        command,
        env=os.environ.copy(),
        cwd=ROOT,
        pid_dir=pid_dir,
        timeout=args.timeout,
        task=args.task,
    )
    log = Path(args.log)
    if not log.is_absolute():
        log = ROOT / log
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(output)
    if not verify_no_owned(pid_dir):
        print("error: an R003-owned process is still running", file=sys.stderr)
        return 1
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
