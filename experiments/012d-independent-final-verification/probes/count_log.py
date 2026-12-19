#!/usr/bin/env python3
"""012D independent reconciliation of a verbose unittest log.

Handles both unittest row shapes:
  name (module.Class.method) ... <result>
  name (module.Class.method)          <- identity line
  <docstring> ... <result>            <- result line

Counts executed / passed / failed / errored / method-skipped rows, class-level
setUp skip events, and attributes every non-exercised method to its module and
reason. Independent of 012C probes/test_results.py.

usage: python3 count_log.py <log> [<log> ...]
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

IDENT_ONLY = re.compile(r"^(?P<name>\S.*?) \((?P<id>[\w.]+)\)\s*$")
IDENT_RESULT = re.compile(r"^(?P<name>\S.*?) \((?P<id>[\w.]+)\) \.\.\. (?P<res>.+)$")
BARE_RESULT = re.compile(r"^(?P<pre>.*?) \.\.\. (?P<res>ok|skipped .*|FAIL.*|ERROR.*)$")
SUBRESULT = re.compile(r"^(?P<kind>setUpClass|setUpModule|tearDownClass) \((?P<id>[\w.]+)\) \.\.\. (?P<res>.+)$")
RESULT_OK = re.compile(r"^(ok|skipped|FAIL|ERROR)")


def parse(path: Path) -> dict:
    lines = path.read_text(errors="replace").splitlines()
    methods: list[dict] = []
    class_events: list[dict] = []
    pending = None
    ran = None
    status = None
    tail: list[str] = []
    for line in lines:
        if line.startswith("Ran ") and " test" in line:
            ran = line.strip()
            continue
        if line.startswith("OK") or line.startswith("FAILED"):
            status = line.strip()
            tail = []
            continue
        if status is not None:
            tail.append(line)
            continue
        m = SUBRESULT.match(line)
        if m:
            class_events.append({"class": m.group("id"), "kind": m.group("kind"),
                                 "detail": m.group("res")})
            pending = None
            continue
        m = IDENT_RESULT.match(line)
        if m and RESULT_OK.match(m.group("res")):
            methods.append({"test": m.group("name"), "class": m.group("id"),
                            "result": m.group("res").strip()})
            pending = None
            continue
        m = IDENT_ONLY.match(line)
        if m:
            pending = (m.group("name"), m.group("id"))
            continue
        m = BARE_RESULT.match(line)
        if m and pending is not None:
            methods.append({"test": pending[0], "class": pending[1],
                            "result": m.group("res").strip()})
            pending = None
            continue
        pending = None

    passed = [m for m in methods if m["result"] == "ok"]
    skipped = [m for m in methods if m["result"].startswith("skipped")]
    failed = [m for m in methods if m["result"].startswith("FAIL")]
    errored = [m for m in methods if m["result"].startswith("ERROR")]
    cls_skips = [e for e in class_events
                 if e["kind"] == "setUpClass" and "skipped" in (e["detail"] or "")]
    by_reason: dict[str, int] = {}
    for m in skipped:
        by_reason[m["result"]] = by_reason.get(m["result"], 0) + 1
    run_count = None
    if ran:
        try:
            run_count = int(ran.split()[1])
        except (IndexError, ValueError):
            run_count = None
    return {
        "log": str(path),
        "ran_line": ran,
        "unittest_run_count": run_count,
        "status_line": status,
        "status_tail": tail[:20],
        "rows_parsed": len(methods),
        "passed": len(passed),
        "failed": len(failed),
        "errored": len(errored),
        "method_skips": len(skipped),
        "class_setup_skips": cls_skips,
        "method_skip_reasons": by_reason,
        "method_skip_rows": skipped,
        "fail_rows": failed + errored,
    }


if __name__ == "__main__":
    print(json.dumps([parse(Path(p)) for p in sys.argv[1:]], indent=1))
