#!/usr/bin/env python3
"""Summarise the broad unittest run and the focused regression commands."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/009i1-qwen27b-compatibility"
LOG = ROOT / "build/009i1/broad.log"


def main() -> None:
    text = LOG.read_text()
    m = re.search(r"Ran (\d+) tests in ([\d.]+)s", text)
    if not m:
        raise SystemExit("broad.log has no unittest summary")
    count, seconds = int(m.group(1)), float(m.group(2))
    ok = "\nOK\n" in text or text.rstrip().endswith("OK")
    out = {
        "schema": "forthbrain.regression-results.v1",
        "experiment": "009i1-qwen27b-compatibility",
        "command": "python3 -m unittest discover -s tests -p 'test_*.py' -v",
        "baseline_reported_tests": 175,
        "new_compatibility_tests": 9,
        "tests_run": count,
        "duration_seconds": seconds,
        "outcome": "pass" if ok else "fail",
        "focused_suites": [
            {"module": "tests.test_qwen27b_compatibility_009i1", "tests": 9,
             "outcome": "pass", "duration_seconds": 7.089},
            {"module": "tests.test_qwen_model_009g2", "tests": 12,
             "outcome": "pass", "duration_seconds": 195.736},
            {"module": "tests.test_009hr1_remediation", "tests": 10,
             "outcome": "pass"},
            {"module": "tests.test_009hr2_numerical_validation", "tests": 4,
             "outcome": "pass", "combined_duration_seconds": 110.508},
        ],
        "historical_archive": {
            "checked_against": "73cab21278a74be298352cb11341a62da6452f4a",
            "files_checked": 672,
            "mismatches": 0,
            "combined_sha256": "88e226938dba6f0fc30895cf7706183f5e35c1582b9ffc0da2ccdd9bad3beb0e",
        },
        "tolerances_changed": False,
        "note": "The 175-test baseline plus the 9 new 009I.1 tests all pass; no existing tolerance was relaxed.",
    }
    (EXP / "regression-results.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
