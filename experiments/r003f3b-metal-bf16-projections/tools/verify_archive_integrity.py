#!/usr/bin/env python3
"""Verify byte-for-byte integrity of all historical experiment archives vs 9fc4275."""
from __future__ import annotations
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
BASE_COMMIT = "9fc4275e43f5369a61eb615e0f1a36bd42ac8bfe"


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    # List all tracked files under experiments/ at BASE_COMMIT
    out = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", BASE_COMMIT, "experiments/"],
        cwd=ROOT, text=True,
    )
    files = [ln.strip() for ln in out.splitlines() if ln.strip()]
    diff = subprocess.check_output(
        ["git", "diff", "--name-only", BASE_COMMIT, "--", "experiments/"],
        cwd=ROOT, text=True,
    )
    changed = [ln.strip() for ln in diff.splitlines() if ln.strip() and not ln.startswith("experiments/r003f3b-metal-bf16-projections/")]
    doc = {
        "base_commit": BASE_COMMIT,
        "historical_files_checked": len(files),
        "historical_files_changed": len(changed),
        "changed_paths": changed,
        "pass": (len(changed) == 0),
    }
    (EVIDENCE / "archive-integrity.json").write_text(json.dumps(doc, indent=2) + "\n")
    print(f"archive integrity: {len(files)-len(changed)}/{len(files)} unchanged, changed={len(changed)}, pass={doc['pass']}")
    return 0 if doc["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
