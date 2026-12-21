#!/usr/bin/env python3
"""Verify all historical experiment archives are byte-for-byte unchanged vs starting main."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EVIDENCE = EXP / "evidence"
BASE = "32e6b9da241546c696e91dbee348bae77c99ec9e"


def main() -> int:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    p = subprocess.run(
        ["git", "diff", "--name-status", BASE, "--", "experiments/", ":!experiments/r003f2-metal-tiled-prefill/"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    changed = [ln for ln in p.stdout.splitlines() if ln.strip()]
    count_p = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", BASE, "--", "experiments/"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    checked = len([ln for ln in count_p.stdout.splitlines() if ln.strip()])
    out = {
        "baseline_commit": BASE,
        "historical_files_checked": checked,
        "modified_or_missing": changed,
        "ok": len(changed) == 0,
    }
    (EVIDENCE / "archive-integrity.json").write_text(json.dumps(out, indent=2) + "\n")
    assert out["ok"], f"archive integrity violation: {changed}"
    print(f"ARCHIVE INTEGRITY: {checked} files unchanged vs {BASE[:7]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
