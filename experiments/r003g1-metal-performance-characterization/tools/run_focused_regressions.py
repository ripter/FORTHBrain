#!/usr/bin/env python3
"""R003.G.1 — Focused regression runner for new profiling tools/evidence."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"


def main() -> int:
    EV.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "unittest", "-v", "tests.test_metal_performance_r003g1"]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = p.stdout + p.stderr
    (EV / "focused-regressions.log").write_text(out)
    # count tests
    lines = [ln for ln in out.splitlines() if ln.startswith("test_")]
    summary = {
        "command": " ".join(cmd),
        "exit_code": p.returncode,
        "tests_run": len(lines),
        "ok": p.returncode == 0,
        "log": "focused-regressions.log",
    }
    (EV / "focused-regressions.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(out[-2000:])
    print(f"FOCUSED_REGRESSIONS ok={summary['ok']} tests={summary['tests_run']}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
