#!/usr/bin/env python3
"""012D broad-regression result assembly.

Recounts a verbose `python3 -m unittest discover -s tests -p 'test_*.py' -v`
transcript with the independent parser in this directory, counts the methods
held out by class-level setUp skips, optionally recounts discovery at HEAD by
importing the test modules (no execution), and writes
experiments/012d-independent-final-verification/regression-results.json.

usage: python3 build_regression_results.py <broad.log> [--discover] [--exit-code N]
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "experiments/012d-independent-final-verification/regression-results.json"
sys.path.insert(0, str(HERE))
import count_log  # noqa: E402

HELD_OUT_CLASSES = (
    "tests/test_chat_sessions_009g1.py",
    "tests/test_qwen27b_compatibility_009i1.py",
    "tests/test_qwen27b_q8_recurrent_009i2a2.py",
    "tests/test_qwen_foundations_009d.py",
)


def static_method_counts() -> dict:
    out = {}
    for rel in HELD_OUT_CLASSES:
        p = ROOT / rel
        out[rel] = len(re.findall(r"^    def test_", p.read_text(), re.M))
    return out


def discovery_count() -> dict:
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py",
                            top_level_dir=str(ROOT / "tests"))

    def walk(s):
        for t in s:
            if isinstance(t, unittest.TestSuite):
                yield from walk(t)
            else:
                yield t

    tests = list(walk(suite))
    return {"discovered_methods": len(tests),
            "import_errors": len(getattr(loader, "errors", []) or [])}


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    log = Path(args[0])
    opts = [a for a in sys.argv[1:] if a.startswith("--")]
    exit_code = None
    for o in opts:
        if o.startswith("--exit-code="):
            exit_code = int(o.split("=", 1)[1])
    parsed = count_log.parse(log)
    held = static_method_counts()
    held_total = sum(held.values())
    result = {
        "schema_version": "1.0.0",
        "assignment": "012D",
        "log": str(log.relative_to(ROOT)) if log.is_absolute() and ROOT in log.parents else str(log),
        "command": "python3 -m unittest discover -s tests -p 'test_*.py' -v",
        "environment": {
            "gforth": "gforth-fast -> gforth-fast-1.0.2-arm64 (gforth 1.0.2 arm64)",
            "TERM": "xterm-256color",
            "OPENBLAS_NUM_THREADS": 1,
            "FORTHBRAIN_LIBDIR": "<repo>/build (native libraries present)",
            "XDG_CACHE_HOME": "copy of build/gforth-cache-009 under build/tmp/012d/cache",
            "models": {"smollm2": "91,893,088 B sha256 bcc3af28…04b03",
                       "qwen35_08b": "1,186,443,520 B sha256 167183ae…2805 (matches pinned SMALL_SHA256)",
                       "qwen38_27b": "not configured for the broad run (see regression-coverage-analysis.md)"},
            "reference_tools": "build/llama-capture-qwen35, llama-bench-qwen35, llama-generate-qwen35, "
                               "llama-capture-block, llama-capture-model, llama-capture-tok-gen present; "
                               "build/pinned-llama-build/bin holds the pinned GGML/llama libraries",
        },
        "unittest_ran_line": parsed["ran_line"],
        "duration_seconds": (float(parsed["ran_line"].split(" in ")[1].rstrip("s"))
                             if parsed["ran_line"] and " in " in parsed["ran_line"] else None),
        "unittest_status_line": parsed["status_line"],
        "exit_status": exit_code,
        "rows_counted_by_unittest": parsed["unittest_run_count"],
        "rows_parsed": parsed["rows_parsed"],
        "passed": parsed["passed"],
        "failed": parsed["failed"],
        "errors": parsed["errored"],
        "method_level_skips": parsed["method_skips"],
        "class_setup_skips": [
            {"class": c["class"], "detail": c["detail"]} for c in parsed["class_setup_skips"]],
        "methods_held_out_by_class_skips": {"by_module": held, "total": held_total},
        "discovered": parsed["unittest_run_count"] + held_total
        if parsed["unittest_run_count"] is not None else None,
        "not_exercised_total": parsed["method_skips"] + held_total,
        "skip_reasons": parsed["method_skip_reasons"],
        "fail_rows": parsed["fail_rows"],
        "note": "A zero exit status with 66 discovered methods not exercised is not a fully "
                "passing regression suite; it is a passing run of the subset whose prerequisites "
                "were available.",
    }
    if "--discover" in opts:
        result["independent_discovery_at_head"] = discovery_count()
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in
                      ("unittest_ran_line", "duration_seconds", "unittest_status_line", "exit_status",
                       "rows_counted_by_unittest", "passed", "failed", "errors",
                       "method_level_skips", "discovered", "not_exercised_total")}, indent=1))
    print("class_setup_skips:", len(result["class_setup_skips"]))
    print("skip_reasons:", json.dumps(result["skip_reasons"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
