#!/usr/bin/env python3
"""Summarize R003.F.4C Conv1D unit-qualification logs into structured JSON.

Parses PASS/FAIL check lines, benchmark lines, and the final SUMMARY line from
one or more qualification stdout logs and writes a reconciliation JSON next to
the raw logs. Derived JSON is for reconciliation only; the raw logs are the
authoritative evidence.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EV = ROOT / "experiments" / "r003f4c1-interrupted-session-recovery" / "evidence"

CHECK_RE = re.compile(r"^(PASS|FAIL)\s+(\S+)\s+diffs=(\d+)\s*$")
BENCH_RE = re.compile(
    r"^BENCH\s+conv1d\+commit\s+B=(\d+)\s+cd=(\d+)\s+us=([0-9.]+)\s*$")
BENCH_DELTA_RE = re.compile(
    r"^BENCH\s+delta\s+B=(\d+)\s+nv=(\d+)\s+nk=(\d+)\s+sk=(\d+)\s+us=([0-9.]+)\s*$")
SUM_RE = re.compile(
    r"^SUMMARY passed=(\d+) failed=(\d+) live_bufs=(\d+) live_grps=(\d+) "
    r"depth=(-?\d+) fdepth=(-?\d+)\s*$")


def parse_log(path: Path) -> dict:
    path = path.resolve()
    checks, benches = [], []
    summary = None
    markers = []
    text = path.read_bytes().decode("utf-8", errors="replace").replace("\r", "")
    for line in text.splitlines():
        line = line.strip()
        m = CHECK_RE.match(line)
        if m:
            checks.append({
                "name": m.group(2),
                "status": m.group(1).lower(),
                "diffs": int(m.group(3)),
            })
            continue
        m = BENCH_RE.match(line)
        if m:
            benches.append({
                "B": int(m.group(1)), "cd": int(m.group(2)),
                "us": float(m.group(3)),
            })
            continue
        m = BENCH_DELTA_RE.match(line)
        if m:
            benches.append({
                "B": int(m.group(1)), "nv": int(m.group(2)),
                "nk": int(m.group(3)), "sk": int(m.group(4)),
                "us": float(m.group(5)),
            })
            continue
        m = SUM_RE.match(line)
        if m:
            summary = {
                "passed": int(m.group(1)), "failed": int(m.group(2)),
                "live_bufs": int(m.group(3)), "live_grps": int(m.group(4)),
                "stack_depth_delta": int(m.group(5)),
                "stack_fdepth_delta": int(m.group(6)),
            }
            continue
        if line and not line.startswith(("in file", "Gforth", "Authors",
                                          "Copyright", "License", "Type")):
            markers.append(line)
    return {
        "log": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "checks": checks,
        "checks_passed": sum(1 for c in checks if c["status"] == "pass"),
        "checks_failed": sum(1 for c in checks if c["status"] == "fail"),
        "benches": benches,
        "summary": summary,
        "markers": markers,
    }


def main() -> int:
    argv = sys.argv[1:]
    out_name = "conv1d-qualification.json"
    if "--out" in argv:
        i = argv.index("--out")
        out_name = argv[i + 1]
        del argv[i:i + 2]
    logs = argv
    if not logs:
        logs = [
            str(EV / "qualify-conv1d-debug-r4.log"),
            str(EV / "qualify-conv1d-debug-repeat-r5.log"),
            str(EV / "qualify-conv1d-nodebug-r6.log"),
        ]
    runs = [parse_log(Path(p)) for p in logs]
    out = {
        "assignment": "r003f4c1-interrupted-session-recovery",
        "scope": (
            "R003.F.4C Milestone 3 Conv1D/gate/sigmoid/L2 unit qualification "
            "(repaired harness and repaired gx-rec-download-to-cpu)"
            if out_name.startswith("conv1d") else
            "R003.F.4C1 Milestone 4 DeltaNet recurrent-state unit qualification "
            "(ssm_delta_f32_exact GPU vs ssm_delta_f32_forth_neon contract)"
        ),
        "runs": runs,
    }
    EV.mkdir(parents=True, exist_ok=True)
    dest = EV / out_name
    dest.write_text(json.dumps(out, indent=2) + "\n")
    for r in runs:
        print(f"{r['log']}: passed={r['checks_passed']} "
              f"failed={r['checks_failed']} summary={r['summary']}")
    print(f"wrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
