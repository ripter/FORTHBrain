#!/usr/bin/env python3
"""R003.G.1 — Verify byte-for-byte preservation of historical experiment archives.

Baseline is R003.G.1 starting commit f7f2bb0 on local main. Every baseline
tracked file under experiments/ excluding experiments/r003g1-metal-performance-
characterization/ is compared by SHA-256 against current working-tree bytes;
untracked files in historical experiment directories are reported.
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
BASE_COMMIT = "f7f2bb0"
EXCLUDE = "experiments/r003g1-metal-performance-characterization/"


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, check=True).stdout


def main() -> int:
    base_full = git("rev-parse", BASE_COMMIT).decode().strip()
    files = [ln for ln in git("ls-tree", "-r", "--name-only", base_full, "--", "experiments").decode().splitlines() if ln]
    files = [f for f in files if not f.startswith(EXCLUDE)]
    changed, missing = [], []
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
    top_diff = git("diff", "--name-only", base_full, "--", "src", "backends", "tools/cli", "tools/server", "forthbrain.fs", "Makefile").decode().splitlines()
    # Historical archive manifest checksums for the specific cited source files
    cited = [
        "experiments/r003f4d-metal-full-attention/REPORT.md",
        "experiments/r003f4d-metal-full-attention/PROFILE-ANALYSIS.md",
        "experiments/r003f4d-metal-full-attention/R003G-HANDOFF.md",
        "experiments/r003f4d-metal-full-attention/evidence/performance-summary.json",
        "experiments/r003f4c3-metal-deltanet-integration/REPORT.md",
        "experiments/r003f4c3-metal-deltanet-integration/PROFILE-ANALYSIS.md",
    ]
    cited_ok = {}
    for f in cited:
        base = git("show", f"{base_full}:{f}")
        cited_ok[f] = hashlib.sha256(base).hexdigest() == hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
    ok = not changed and not missing and not untracked_hist and all(cited_ok.values())
    res = {
        "baseline_commit": base_full,
        "baseline_short": BASE_COMMIT,
        "historical_tracked_files_checked": len(files),
        "changed": changed, "missing": missing, "untracked_historical": untracked_hist,
        "cited_prior_evidence_unchanged": cited_ok,
        "top_level_production_files_changed": top_diff,
        "ok": ok,
        "method": "SHA-256 of every baseline-tracked file under experiments/ (excluding experiments/r003g1-metal-performance-characterization/) vs current file bytes",
    }
    EV.mkdir(parents=True, exist_ok=True)
    (EV / "archive-integrity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"ARCHIVE_INTEGRITY ok={ok} checked={len(files)} changed={len(changed)} missing={len(missing)} "
          f"untracked={len(untracked_hist)} top_diff={top_diff}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
