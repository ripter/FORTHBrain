#!/usr/bin/env python3
"""Verify byte-for-byte preservation of all historical experiment archives.

Baseline is the R003.F.4D starting commit (R003.F.4C.3 closeout on local main).
Every file tracked under experiments/ at the baseline (excluding the new
R003.F.4D directory) is compared by SHA-256 against current working-tree bytes;
untracked files under historical experiment directories are also reported.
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
BASE_COMMIT = "e0e70117f14f3425212d51e10a5e3621e3bd89e4"
EXCLUDE = "experiments/r003f4d-metal-full-attention/"


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, check=True).stdout


def main() -> int:
    base_full = git("rev-parse", BASE_COMMIT).decode().strip()
    files = [
        ln for ln in git("ls-tree", "-r", "--name-only", base_full, "--", "experiments").decode().splitlines()
        if ln
    ]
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
    # Top-level production hooks are intentionally additive; record their diff stat.
    top_diff = git("diff", "--name-only", base_full, "--", "src", "backends", "tools/cli", "tools/server", "forthbrain.fs").decode().splitlines()
    ok = not changed and not missing and not untracked_hist
    res = {
        "baseline_commit": base_full,
        "baseline_short": BASE_COMMIT[:7],
        "historical_tracked_files_checked": len(files),
        "changed": changed,
        "missing": missing,
        "untracked_historical": untracked_hist,
        "top_level_production_hook_files_changed": top_diff,
        "ok": ok,
        "method": "SHA-256 of every baseline-tracked file under experiments/ (excluding experiments/r003f4d-metal-full-attention/) vs current file bytes",
    }
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "archive-integrity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"ARCHIVE_INTEGRITY ok={ok} checked={len(files)} changed={len(changed)} missing={len(missing)} untracked={len(untracked_hist)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
