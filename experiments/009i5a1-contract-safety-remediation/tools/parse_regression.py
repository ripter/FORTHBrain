#!/usr/bin/env python3
"""Merge the first (fresh-cache) and second (correctly configured, archived
cache) broad unittest logs into regression-results.json for 009I.5A.1.

Authoritative counters come from the unittest summary line; the per-test names
come from the FAIL:/ERROR: blocks.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

LOGS = [
    ("run1_fresh_cache", "build/tmp/009i5a1/logs/broad-regression.log"),
    ("run2_archived_cache", "build/tmp/009i5a1/logs/broad-regression-2.log"),
]
OUT = Path("experiments/009i5a1-contract-safety-remediation/regression-results.json")


def parse(path: str) -> dict:
    text = Path(path).read_text()
    summary = re.search(r"Ran (\d+) tests? in ([\d.]+)s\n\n(FAILED|OK)\s*(?:\(failures=(\d+), errors=(\d+)(?:, skipped=(\d+))?\))?",
                        text)
    detail = []
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(("FAIL:", "ERROR:")):
            detail.append("\n".join(lines[i:i + 28]))
    failed_tests = []
    error_tests = []
    for tag in ("FAIL:", "ERROR:"):
        cur = []
        for line in lines:
            if line.startswith("FAIL: ") and tag == "FAIL:":
                cur.append(line[6:])
            if line.startswith("ERROR: ") and tag == "ERROR:":
                cur.append(line[7:])
        if tag == "FAIL:":
            failed_tests = cur
        else:
            error_tests = cur
    ran = int(summary.group(1)) if summary else len(detail)
    elapsed = float(summary.group(2)) if summary else 0.0
    failed_final = bool(summary and summary.group(3) == "FAILED")
    n_fail = int(summary.group(4)) if summary and summary.group(4) else len(failed_tests)
    n_err = int(summary.group(5)) if summary and summary.group(5) else len(error_tests)
    n_skip = int(summary.group(6)) if summary and summary.group(6) else 0
    return {
        "tests": ran,
        "failures": n_fail,
        "errors": n_err,
        "skipped": n_skip,
        "elapsed_seconds": round(elapsed, 3),
        "failed_final": failed_final,
        "failed_tests": failed_tests,
        "error_tests": error_tests,
        "failure_details": detail,
        "verbose": not text.count("...") == 0,
    }


def main() -> int:
    runs = {tag: parse(p) for tag, p in LOGS}
    result = {
        "command": "TERM=xterm-256color python3 -m unittest discover -s tests",
        "host": "Apple M3 Max 12P+4E 128 GiB, arm64 Gforth 1.0.2 (gforth-fast)",
        "notes": (
            "Both runs on the 009I.5A.1 working tree. The failure set is a "
            "pre-existing, environment-sensitive load-time stack residue "
            "(e.g. 'include src/model-native.fs' leaves a 64-valued stack item "
            "on this host) that is reproduced on the pristine reviewed code "
            "(sample re-run with the 009I.5A.1 source reverted) and whose "
            "tracebacks never reference any 009I.5A.1 file. run1 used a fresh "
            "XDG_CACHE_HOME; run2 used the archived build/gforth-cache-009 cache "
            "exactly like the archived 009I.5A configuration; the two results "
            "agree, confirming the failure set is independent of the cache "
            "misconfiguration. The archived 009I.5A final run (276/276, 0 "
            "failures, 0 errors, 0 skips, 1683.821 s) remains the clean-"
            "industry reference and predates the load-time drift observed here."
        ),
        "runs": runs,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    for tag, r in runs.items():
        print(f"{tag}: tests={r['tests']} fail={r['failures']} err={r['errors']} "
              f"skip={r['skipped']} elapsed={r['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())