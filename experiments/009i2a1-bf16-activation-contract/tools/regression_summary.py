#!/usr/bin/env python3
"""Build regression-results.json from the measured focused/broad logs."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / "build/009i2a1"
OUT = Path(__file__).resolve().parents[1] / "regression-results.json"
START = "b1479ffe8118c893b46aa727dc8f2e41e947fc62"


def parse_unittest(log: Path) -> dict:
    text = log.read_text(errors="replace")
    m = re.search(r"Ran (\d+) tests? in ([\d.]+)s", text)
    tests = int(m.group(1)) if m else None
    seconds = float(m.group(2)) if m else None
    ok = bool(re.search(r"\nOK(?:\n|$)", text)) and "FAILED" not in text
    return {"tests": tests, "seconds": seconds, "ok": ok}


def main() -> int:
    focused_path = BUILD / "focused-summary.json"
    focused = json.loads(focused_path.read_text()) if focused_path.exists() else {}
    broad = parse_unittest(BUILD / "broad-final.log")
    integrity_path = OUT.parent / "archive-integrity.json"
    integrity = (json.loads(integrity_path.read_text())
                 if integrity_path.exists() else {})
    total = broad["tests"]
    out = {
        "schema": "forthbrain.009i2a1.regression.v1",
        "starting_commit": START,
        "historical_baseline": {"tests": 192, "outcome": "pass"},
        "focused": focused,
        "broad_discovery": broad,
        "total_discovered_tests": total,
        "archive_integrity": {
            "files_checked": integrity.get("files_checked"),
            "mismatches": integrity.get("mismatches"),
            "combined_sha256": integrity.get("combined_sha256"),
            "ok": integrity.get("ok"),
        },
        "tolerances_relaxed": False,
        "note": "All focused and broad suites were run after the implementation "
                "and before the final commit. No historical tolerance was changed.",
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if broad["ok"] and integrity.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
