"""Reconcile verbose unittest logs with the discovered methods in this checkout.

Run from the repository root: python3 <this script> raw-log [raw-log ...].
A skipped or failed setUpClass contributes a result to unittest but doesn't
increment testsRun. Count its methods separately to avoid reporting false passes.
"""
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unittest


def discover():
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
            classes[item.id().rsplit(".", 1)[0]] += 1
    return classes


def summarize(path, classes):
    text = path.read_text()
    summary = re.search(r"^Ran (\d+) tests? in ([\d.]+)s\s+"
                        r"(OK|FAILED)(?: \(([^)]*)\))?\s*$", text, re.M)
    if summary is None:
        raise ValueError(f"incomplete unittest log: {path}")
    ran, elapsed, status, details = summary.groups()
    counts = dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", details or ""))
    holders = []
    for name, outcome in re.findall(r"^setUpClass \(([^)]+)\) \.\.\. (.+)$", text, re.M):
        holders.append(dict(name=name, methods=classes[name.removeprefix("tests.")],
                            result=outcome))
    skipped = counts.get("skipped", 0) - sum(h["result"].startswith("skipped") for h in holders)
    errors = counts.get("errors", 0) - sum(h["result"] == "ERROR" for h in holders)
    failures = counts.get("failures", 0)
    row = dict(log=path.name, seconds=float(elapsed), unittest_status=status,
               unittest_ran=int(ran), passed=int(ran)-skipped-errors-failures,
               failed=failures, method_errors=errors, method_skips=skipped,
               class_setup_results=holders)
    if path.name.startswith("broad-"):
        discovery = sum(classes.values())
        assert discovery == int(ran) + sum(h["methods"] for h in holders)
        row["discovered"] = discovery
        row["skip_events_by_reason"] = dict(Counter(
            re.findall(r"\.\.\. skipped '([^'\n]*)'\s*$", text, re.M)))
    return row


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    classes = discover()
    print(json.dumps([summarize(Path(arg), classes) for arg in sys.argv[1:]], indent=2))
