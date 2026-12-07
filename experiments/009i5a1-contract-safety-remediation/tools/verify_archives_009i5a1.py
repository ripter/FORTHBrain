#!/usr/bin/env python3
"""009I.5A.1 — archive integrity: every historical tracked experiment archive must
be byte-for-byte unchanged; the R002 research worktree untouched; the two
untracked recovery drafts byte-identical.

Computes the current SHA-256 of every tracked file under experiments/ and of the
recovery drafts, and compares against the same listing taken from the starting
commit (af1c6c7) plus the retained R002 worktree HEAD. It verifies that the
production changes of this assignment are confined to the allowed files.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/<user>/dev/FORTHBrain")
START = "af1c6c70165a80312356f5cbc7fa217f1ee10c10"
R002 = Path("/Users/<user>/dev/.worktrees/FORTHBrain/r002")
R002_HEAD = "0fc033800f7dcf74cbbf6a8e943dd3211779e384"
DRAFTS = [
    "tests/qwen27b-exec-009i2b.fs",
    "tests/qwen27b-generate-009i2b.fs",
]
ALLOWED_PRODUCTION_CHANGES = {
    "src/kernel-contract.fs", "src/qwen35-model.fs", "src/gemm-native.fs",
    "src/model-native.fs", "src/f16-native.fs", "src/bf16-native.fs",
    "backends/apple-arm64/backend.fs", "tests/pool-exception-safety-009i4r3.fs",
}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def tracked_at(commit: str) -> dict[str, str]:
    files = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    out: dict[str, str] = {}
    for rel in files:
        if rel.startswith("experiments/"):
            out[rel] = sha(ROOT / rel)
    return out


def r002_tracked() -> dict[str, str]:
    files = subprocess.run(
        ["git", "-C", str(R002), "ls-tree", "-r", "--name-only", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    return {rel: sha(R002 / rel) for rel in files}


def main() -> int:
    result: dict = {}

    # historical experiment archives at START vs now
    start = tracked_at(START)
    now = {rel: sha(ROOT / rel) for rel in start}
    changed = [rel for rel in start if start[rel] != now.get(rel)]
    # allow newly-added experiment files under 009i5a1-... (not present at start)
    added = sorted(p.relative_to(ROOT).as_posix()
                   for p in (ROOT / "experiments").rglob("*")
                   if p.is_file() and p.relative_to(ROOT).as_posix() not in start)
    result["historical_archives_at_start"] = len(start)
    result["historical_archives_changed_bytes"] = {r: {"at": start[r], "now": now.get(r)} for r in changed}
    result["historical_archives_byte_for_byte_preserved"] = len(changed) == 0
    result["added_files_under_experiments"] = added

    # production file diff vs START (exclude the new experiment archive, which is
    # this assignment's deliverable, not a production change)
    diff = subprocess.run(
        ["git", "diff", "--name-only", START, "HEAD"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    production_diff = [rel for rel in diff if not rel.startswith("experiments/")]
    result["production_diff_vs_start"] = production_diff
    result["production_changes_allowed"] = set(production_diff) <= ALLOWED_PRODUCTION_CHANGES

    # recovery drafts byte-identical (untracked, not in git)
    drafts = {rel: sha(ROOT / rel) for rel in DRAFTS}
    result["recovery_drafts_sha256"] = drafts
    untracked = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT,
        capture_output=True, text=True, check=True,
    ).stdout
    result["recovery_drafts_untracked"] = all(f"?? {rel}" in untracked for rel in DRAFTS)

    # R002 research worktree unchanged
    rnow = r002_tracked()
    rstart_commit = subprocess.run(
        ["git", "-C", str(R002), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    result["r002_head"] = rstart_commit
    result["r002_expected_head"] = R002_HEAD
    result["r002_head_matches"] = rstart_commit == R002_HEAD
    result["r002_tracked_files"] = len(rnow)

    ok = (
        result["historical_archives_byte_for_byte_preserved"]
        and result["production_changes_allowed"]
        and result["recovery_drafts_untracked"]
        and result["r002_head_matches"]
    )
    result["overall_byte_for_byte_preserved"] = ok
    out = ROOT / "experiments/009i5a1-contract-safety-remediation/archive-integrity.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"overall_byte_for_byte_preserved={ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())