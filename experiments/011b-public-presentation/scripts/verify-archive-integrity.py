#!/usr/bin/env python3
"""Verify byte-for-byte historical archive integrity, R002 worktree tip, and protected drafts."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
START_COMMIT = "9216312e3473c6376f7e85d7cde9bd4141e1b5fa"
EXPECTED_R002_TIP = "0fc033800f7dcf74cbbf6a8e943dd3211779e384"
PROTECTED_DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}


def git_tree_blobs(commit: str, path_prefix: str) -> dict[str, str]:
    out = subprocess.check_output(["git", "ls-tree", "-r", "-z", commit, "--", path_prefix], cwd=ROOT)
    res: dict[str, str] = {}
    for entry in out.split(b"\0"):
        if not entry:
            continue
        meta, rel_b = entry.split(b"\t", 1)
        blob_sha = meta.decode().split()[2]
        res[rel_b.decode()] = blob_sha
    return res


def main() -> None:
    baseline = git_tree_blobs(START_COMMIT, "experiments")
    current = git_tree_blobs("HEAD", "experiments")

    missing = [p for p in baseline if p not in current]
    modified = [p for p, sha in baseline.items() if current.get(p) != sha]
    added = [p for p in current if p not in baseline]

    assert not missing, f"Missing baseline experiment files: {missing}"
    assert not modified, f"Modified baseline experiment files: {modified}"

    r002_tip = subprocess.check_output(["git", "rev-parse", "research/m3-max-optimization-r002"], cwd=ROOT).decode().strip()
    assert r002_tip == EXPECTED_R002_TIP, f"R002 tip mismatch: {r002_tip}"

    untracked = set(subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT).decode().splitlines())
    tracked = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT).decode().splitlines())
    draft_status = {}
    for rel, expected_sha in PROTECTED_DRAFTS.items():
        actual_sha = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Draft hash mismatch for {rel}: {actual_sha}"
        assert rel in untracked and rel not in tracked, f"Draft tracking violation for {rel}"
        draft_status[rel] = {"sha256": actual_sha, "untracked": True, "byte_identical": True}

    report = {
        "starting_commit": START_COMMIT,
        "head_commit_at_check": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip(),
        "baseline_experiment_files_checked": len(baseline),
        "baseline_missing": 0,
        "baseline_modified": 0,
        "new_011b_experiment_files": len(added),
        "r002_branch_tip": r002_tip,
        "r002_tip_matches_expected": True,
        "protected_recovery_drafts": draft_status,
        "status": "PASS",
    }
    out_path = ROOT / "experiments" / "011b-public-presentation" / "archive-integrity.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
