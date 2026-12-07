"""Summarize completed unittest logs and distinguish setup errors from executed tests."""

import argparse
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
EXPERIMENTS = ARCHIVE.parent


def summarize(path, discovered, source):
    raw = path.read_bytes()
    text = raw.decode()
    run = re.search(r"^Ran (\d+) tests? in ([\d.]+)s$", text, re.M)
    if run is None:
        raise ValueError(f"Missing final unittest count in {path}")
    executed, seconds = int(run[1]), float(run[2])
    failed = re.findall(r"^FAIL: (.+)$", text, re.M)
    errors = re.findall(r"^ERROR: (.+)$", text, re.M)
    setup_errors = [case for case in errors if case.startswith(("setUpClass ", "setUpModule "))]
    skipped = re.search(r"\bskipped=(\d+)", text)
    skips = int(skipped[1]) if skipped else 0
    overall = re.search(r"^(?:OK(?: \(.+\))?|FAILED \(.+\))$", text, re.M)
    if overall is None:
        raise ValueError(f"Missing final unittest status in {path}")
    return {
        "source": source,
        "discovered": discovered,
        "executed": executed,
        "passed": executed - len(failed) - len(errors) + len(setup_errors) - skips,
        "failures": len(failed),
        "errors": len(errors),
        "setup_errors": len(setup_errors),
        "skips": skips,
        "elapsed_seconds": seconds,
        "status_line": overall[0],
        "failed_tests": failed,
        "error_entries": errors,
        "log": str(path.relative_to(EXPERIMENTS.parent)),
        "log_sha256": hashlib.sha256(raw).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("discovered", type=int)
    parser.add_argument("exit_code", type=int)
    args = parser.parse_args()
    original = EXPERIMENTS / "009i5a/evidence/logs"
    remediation = EXPERIMENTS / "009i5a1-contract-safety-remediation/evidence"
    result = {
        "command": "TERM=xterm-256color python3 -m unittest discover -v -s tests",
        "environment": "environment-comparison.json",
        "native_and_reference_build": "evidence/native-and-reference-build.json",
        "runtime_cache_provenance": "evidence/regression-cache-provenance.json",
        "historical_clean": summarize(original / "broad-regression-post2.log", 276, "cb98303"),
        "remediation_fresh_cache": summarize(remediation / "broad-regression-run1.log", 276,
                                             "009I.5A.1 working tree"),
        "remediation_existing_cache": summarize(remediation / "broad-regression-run2.log", 276,
                                                "009I.5A.1 working tree"),
        "verified_current": summarize(ARCHIVE / "evidence/broad-regression.log", args.discovered,
                                      "5649f74 source with the diagnostic allocation fix and its regression"),
    }
    current = result["verified_current"]
    current["exit_code"] = args.exit_code
    current["clean"] = (
        args.exit_code == 0 and current["discovered"] == current["executed"] == current["passed"]
        and not (current["failures"] or current["errors"] or current["skips"])
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
