#!/usr/bin/env python3
"""Verify that no PID-tracked R003.B/C benchmark/server process remains live."""
import importlib.util
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PID_DIR = ROOT / "build/tmp/r003bc/pids"
spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools/bench-pids.py")
module = importlib.util.module_from_spec(spec)
assert spec.loader
spec.loader.exec_module(module)
ok = module.verify_no_owned(PID_DIR)
records = sorted(PID_DIR.glob("*.json")) if PID_DIR.exists() else []
result = {"ok": ok, "pid_directory": str(PID_DIR),
          "remaining_records": [json.loads(path.read_text()) for path in records]}
print(json.dumps(result, indent=2))
raise SystemExit(0 if ok else 1)
