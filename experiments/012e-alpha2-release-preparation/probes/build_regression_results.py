#!/usr/bin/env python3
"""012E broad-regression result assembly.

Usage:
  python3 build_regression_results.py <broad.log> --exit-code N [--discover]

Writes experiments/012e-alpha2-release-preparation/regression-results.json.
Uses the independent parser copy in this directory (same row handling as 012D).
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ASSIGN = ROOT / "experiments/012e-alpha2-release-preparation"
OUT = ASSIGN / "regression-results.json"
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
        if p.exists():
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
    log = Path(args[0]).resolve()
    opts = [a for a in sys.argv[1:] if a.startswith("--")]
    exit_code = None
    for o in opts:
        if o.startswith("--exit-code="):
            exit_code = int(o.split("=", 1)[1])
    parsed = count_log.parse(log)
    # Held-out counts apply only to classes whose setUpClass actually skipped.
    class_skip_modules = sorted({e["class"].rsplit(".", 1)[0] for e in parsed["class_setup_skips"]})
    all_static = static_method_counts()
    held = {k: v for k, v in all_static.items()
            if any(k.endswith("/" + mod + ".py") for mod in class_skip_modules)}
    held_total = sum(held.values())
    ran = parsed["unittest_run_count"]
    result = {
        "schema_version": "1.0.0",
        "assignment": "012E",
        "log": "raw/broad-012e.log",
        "command": "python3 -m unittest discover -s tests -p 'test_*.py' -v",
        "environment": {
            "gforth": "gforth-fast -> gforth-fast-1.0.2-arm64 (gforth 1.0.2 arm64)",
            "TERM": "xterm-256color",
            "OPENBLAS_NUM_THREADS": 1,
            "FORTHBRAIN_LIBDIR": "<repo>/build (native libraries present)",
            "XDG_CACHE_HOME": "copy of build/gforth-cache-009 under build/tmp/012e/cache",
            "models": {
                "smollm2": "91,893,088 B sha256 bcc3af28...04b03",
                "qwen35_08b": "1,186,443,520 B sha256 167183ae...2805 (matches pinned SMALL_SHA256)",
                "qwen38_27b": "31,457,991,680 B sha256 af36ecb6...0377 (verified provenance)",
            },
            "reference_tools": "build/llama-capture-qwen35, llama-bench-qwen35, llama-generate-qwen35, "
                               "llama-capture-block, llama-capture-model, llama-capture-tok-gen present; "
                               "build/pinned-llama-build/bin holds the pinned GGML/llama libraries",
        },
        "unittest_ran_line": parsed["ran_line"],
        "duration_seconds": (float(parsed["ran_line"].split(" in ")[1].rstrip("s"))
                             if parsed["ran_line"] and " in " in parsed["ran_line"] else None),
        "unittest_status_line": parsed["status_line"],
        "exit_status": exit_code,
        "rows_counted_by_unittest": ran,
        "rows_parsed": parsed["rows_parsed"],
        "passed": parsed["passed"],
        "failed": parsed["failed"],
        "errors": parsed["errored"],
        "method_level_skips": parsed["method_skips"],
        "class_setup_skips": [
            {"class": c["class"], "detail": c["detail"]} for c in parsed["class_setup_skips"]],
        "methods_held_out_by_class_skips": {"by_module": held, "total": held_total},
        "discovered": (ran + held_total) if ran is not None else None,
        "skipped_total": parsed["method_skips"] + held_total,
        "not_exercised_total": parsed["method_skips"] + held_total,
        "skip_reasons": parsed["method_skip_reasons"],
        "fail_rows": parsed["fail_rows"],
        "all_discovered_passed_no_skips": (
            parsed["method_skips"] == 0 and held_total == 0 and parsed["class_setup_skips"] == []
            and parsed["failed"] == 0 and parsed["errored"] == 0
            and ran is not None and parsed["passed"] == ran and ran == 380
        ),
        "raw_log_note": "Sanitized transcript archived at raw/broad-012e.log; "
                        "counts are invariant to path sanitization.",
    }
    if "--discover" in opts:
        disc = discovery_count()
        result["independent_discovery_at_head"] = disc
        result["discovered"] = disc["discovered_methods"]
    result["all_discovered_passed_no_skips"] = (
        parsed["method_skips"] == 0 and held_total == 0
        and parsed["class_setup_skips"] == []
        and parsed["failed"] == 0 and parsed["errored"] == 0
        and ran is not None and parsed["passed"] == ran
        and result["discovered"] == 380
    )
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in
                      ("unittest_ran_line", "duration_seconds", "unittest_status_line", "exit_status",
                       "rows_counted_by_unittest", "passed", "failed", "errors",
                       "method_level_skips", "discovered", "not_exercised_total",
                       "all_discovered_passed_no_skips")}, indent=1))
    print("class_setup_skips:", len(result["class_setup_skips"]))
    print("skip_reasons:", json.dumps(result["skip_reasons"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
