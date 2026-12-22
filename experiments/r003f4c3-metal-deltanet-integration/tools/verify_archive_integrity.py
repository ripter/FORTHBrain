#!/usr/bin/env python3
"""Verify byte-for-byte preservation of all historical experiment archives.

Baseline is the assignment starting commit (r003f4c2 tip). Every file tracked
under experiments/ at the baseline (excluding the new R003.F.4C.3 directory)
is compared by SHA-256 against the current working-tree bytes; untracked files
under historical experiment directories are also reported.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
EV = EXP / "evidence"
BASE_COMMIT = "9447007"
EXCLUDE = "experiments/r003f4c3-metal-deltanet-integration/"


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, check=True).stdout


def main() -> int:
    base_full = git("rev-parse", BASE_COMMIT).decode().strip()
    files = [ln for ln in git("ls-tree", "-r", "--name-only", base_full, "--", "experiments").decode().splitlines() if ln]
    files = [f for f in files if not f.startswith(EXCLUDE)]
    changed = []
    missing = []
    for f in files:
        try:
            cur = (ROOT / f).read_bytes()
        except FileNotFoundError:
            missing.append(f)
            continue
        base = git("show", f"{base_full}:{f}")
        if hashlib.sha256(base).hexdigest() != hashlib.sha256(cur).hexdigest():
            changed.append(f)
    untracked_raw = git("ls-files", "--others", "--exclude-standard", "--", "experiments").decode().splitlines()
    untracked_hist = [f for f in untracked_raw if f and not f.startswith(EXCLUDE)]
    ok = not changed and not missing and not untracked_hist
    res = {
        "baseline_commit": base_full,
        "baseline_short": BASE_COMMIT,
        "historical_tracked_files_checked": len(files),
        "changed": changed,
        "missing": missing,
        "untracked_historical": untracked_hist,
        "ok": ok,
        "method": "SHA-256 of every baseline-tracked file under experiments/ (excluding experiments/r003f4c3-metal-deltanet-integration/) vs current file bytes",
    }
    (EV / "archive-integrity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"ARCHIVE_INTEGRITY ok={ok} checked={len(files)} changed={len(changed)} missing={len(missing)} untracked={len(untracked_hist)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
