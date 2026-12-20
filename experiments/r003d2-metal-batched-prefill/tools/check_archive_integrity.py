#!/usr/bin/env python3
"""Verify earlier experiment archives remain untouched relative to starting commit."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"
BASE_COMMIT = "2d166f4127e298f6208df64d4c948593a3fa647e"


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["git", "diff", "--name-status", BASE_COMMIT, "--",
         "experiments/", ":(exclude)experiments/r003d2-metal-batched-prefill"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    changed = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    report = {
        "ok": len(changed) == 0,
        "base_commit": BASE_COMMIT,
        "excluded": ["experiments/r003d2-metal-batched-prefill"],
        "modified_or_missing_files": changed,
    }
    (EVIDENCE / "archive-integrity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"archive integrity vs {BASE_COMMIT[:7]}: {'PASS' if not changed else 'FAIL'} ({len(changed)} changes)")
    assert not changed, f"historical archive modified: {changed}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())