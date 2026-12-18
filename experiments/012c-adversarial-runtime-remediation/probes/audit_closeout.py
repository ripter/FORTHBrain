"""Read-only reconciliation of the 012C report against archived evidence.

Run from the repository root. If the optional retained full-vector captures are
present under build/tmp/012c, also compare their bytes and archived hashes.
This is an evidence audit, not a source-code review or an inference test run.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import runpy
import subprocess
import unittest

ROOT = Path.cwd()
ARCHIVE = ROOT / "experiments/012c-adversarial-runtime-remediation"
OUTPUT = ARCHIVE / "raw/follow-up-audit.json"
TMP = ROOT / "build/tmp/012c"
FINAL_BROAD_REV = "3100df11f75e3969a80007858e60f266b9a292e8"
REQUIRED = [
    "REPORT.md",
    "finding-dispositions.md",
    "before-after-reproductions.json",
    "stack-integrity-validation.json",
    "model-lifecycle-validation.json",
    "allocation-failure-validation.json",
    "sampling-seed-contract.md",
    "sampling-validation.json",
    "stop-processing-validation.json",
    "numerical-equivalence-results.json",
    "focused-regression-results.json",
    "broad-regression-results.json",
    "archive-integrity.json",
    "independent-review-handoff.md",
]


def discover_methods():
    loader = unittest.TestLoader()
    suite = loader.discover("tests", pattern="test_*.py")
    if loader.errors:
        raise ValueError(loader.errors)
    classes = Counter()
    todo = [suite]
    while todo:
        item = todo.pop()
        if isinstance(item, unittest.TestSuite):
            todo.extend(item)
        else:
            name = item.id().rsplit(".", 1)[0].removeprefix("tests.")
            classes[name] += 1
    return classes


def reconcile_broad_log(classes):
    text = (ARCHIVE / "raw/broad-final.log").read_text()
    summary = re.search(
        r"^Ran (\d+) tests? in ([\d.]+)s\s+OK \(skipped=(\d+)\)\s*$",
        text, re.M)
    assert summary, "final broad log is incomplete or unsuccessful"
    ran, seconds, reported_skips = summary.groups()
    passed = len(re.findall(r"\.\.\. ok\s*$", text, re.M))
    errors = len(re.findall(r"\.\.\. ERROR\s*$", text, re.M))
    failures = len(re.findall(r"\.\.\. FAIL\s*$", text, re.M))
    holders = []
    for name, outcome in re.findall(
            r"^setUpClass \(([^)]+)\) \.\.\. (.+)$", text, re.M):
        key = name.removeprefix("tests.")
        holders.append({"name": name, "methods": classes[key],
                        "result": outcome})
    class_skips = sum(h["result"].startswith("skipped") for h in holders)
    class_errors = sum(h["result"] == "ERROR" for h in holders)
    all_skip_outcomes = len(re.findall(r"\.\.\. skipped", text))
    method_skips = all_skip_outcomes - class_skips
    method_errors = errors - class_errors
    held_out = sum(h["methods"] for h in holders
                   if h["result"].startswith(("skipped", "ERROR")))
    assert int(reported_skips) == method_skips + class_skips
    assert passed + method_skips + method_errors + failures == int(ran)
    assert sum(classes.values()) == int(ran) + held_out
    return {
        "seconds": float(seconds),
        "unittest_ran": int(ran),
        "passed": passed,
        "failures": failures,
        "method_errors": method_errors,
        "method_skips": method_skips,
        "class_setup_results": holders,
        "methods_held_out_by_class_setup": held_out,
        "discovered": sum(classes.values()),
    }


def reconcile_parity():
    rows = json.loads((ARCHIVE / "raw/parity.json").read_text())
    assert len(rows) == 24
    assert sum(row["bytes"] for row in rows) == 14278656
    assert all(row["differing_bytes"] == 0 for row in rows)
    assert all(row["baseline_sha256"] == row["candidate_sha256"]
               for row in rows)
    expected = [(model, mode)
                for model in ("smollm2", "qwen08b")
                for mode in ("native", "optimized", "portable")]
    captures_available = all(
        (TMP / f"{model}-{mode}-{tag}.bin").is_file()
        for model, mode in expected for tag in ("before", "after"))
    checked = 0
    if captures_available:
        for model, mode in expected:
            before = (TMP / f"{model}-{mode}-before.bin").read_bytes()
            after = (TMP / f"{model}-{mode}-after.bin").read_bytes()
            selected = [row for row in rows
                        if row["model"] == model and row["mode"] == mode]
            assert len(selected) == 4
            size = selected[0]["bytes"]
            assert len(before) == len(after) == 4 * size
            for index, phase in enumerate(
                    ("prefill", "decode", "continuation", "edit")):
                row = next(row for row in selected if row["phase"] == phase)
                a = before[index * size:(index + 1) * size]
                b = after[index * size:(index + 1) * size]
                assert a == b
                assert hashlib.sha256(a).hexdigest() == row["baseline_sha256"]
                assert hashlib.sha256(b).hexdigest() == row["candidate_sha256"]
                assert sum(x != y for x, y in zip(a, b)) == 0
                checked += 1
    return {
        "archived_paired_vectors": len(rows),
        "compared_bytes_per_revision": sum(row["bytes"] for row in rows),
        "archived_differing_bytes": sum(row["differing_bytes"] for row in rows),
        "archived_hash_pairs_match": True,
        "retained_captures_available": captures_available,
        "retained_capture_vectors_checked": checked,
        "retained_capture_bytes_and_hashes_match": (
            True if captures_available else None),
    }


def session_accounting():
    data = json.loads(
        (ARCHIVE / "raw/follow-up-session-accounting.json").read_text())
    events = data["events"]
    overall = (events["final_provider_quota_ms"]
               - events["session_created_ms"]) / 1000
    early = (events["early_engaged_window_end_ms"]
             - events["session_created_ms"]) / 1000
    morning = (events["final_provider_quota_ms"]
               - events["morning_continue_ms"]) / 1000
    gap = (events["morning_continue_ms"]
           - events["early_engaged_window_end_ms"]) / 1000
    assert round(overall) == 37540
    assert round(early + morning) == 4856
    assert round(gap) == 32684
    return {
        "overall_wall_seconds": overall,
        "engaged_session_windows_seconds": early + morning,
        "overnight_gap_seconds": gap,
        "provider_only_active_time_available": False,
    }


def report_links():
    missing = []
    report = ARCHIVE / "REPORT.md"
    for target in re.findall(r"\[[^]]*\]\(([^)]+)\)", report.read_text()):
        path = target.split("#", 1)[0]
        if not path or "://" in path:
            continue
        if not (report.parent / path).exists():
            missing.append(target)
    return missing


def main():
    missing_required = [name for name in REQUIRED
                        if not (ARCHIVE / name).is_file()]
    assert not missing_required, missing_required
    json_paths = [path for path in ARCHIVE.rglob("*.json") if path != OUTPUT]
    for path in json_paths:
        json.loads(path.read_text())
    missing_links = report_links()
    assert not missing_links, missing_links
    integrity = runpy.run_path(str(ARCHIVE / "probes/integrity.py"))["verify"]()
    non_experiment_diff = subprocess.check_output([
        "git", "diff", "--name-only", FINAL_BROAD_REV, "HEAD", "--", ".",
        ":(exclude)experiments",
    ], text=True).splitlines()
    pid_dir = TMP / "pids"
    pid_records = list(pid_dir.iterdir()) if pid_dir.exists() else []
    result = {
        "auditor": "OpenRouter ~moonshotai/kimi-pro-latest",
        "audit_scope": "Read-only evidence reconciliation; not full source review or independent inference sign-off",
        "required_deliverables_present": True,
        "json_files_parsed_excluding_this_output": len(json_paths),
        "missing_report_links": missing_links,
        "broad_final": reconcile_broad_log(discover_methods()),
        "direct_engine_parity": reconcile_parity(),
        "astra_session_accounting": session_accounting(),
        "follow_up_host": json.loads(
            (ARCHIVE / "raw/follow-up-host.json").read_text()),
        "historical_integrity": integrity,
        "non_experiment_diff_from_final_broad_revision_to_HEAD": non_experiment_diff,
        "live_assignment_pid_records": len(pid_records),
        "not_performed": [
            "full production-source and test-code review",
            "a new broad regression run",
            "27B or long-context inference",
            "OS-level unmap/free failure injection",
        ],
    }
    assert not non_experiment_diff
    assert not pid_records
    print(json.dumps(result, indent=2) + "\n", end="")


if __name__ == "__main__":
    main()
