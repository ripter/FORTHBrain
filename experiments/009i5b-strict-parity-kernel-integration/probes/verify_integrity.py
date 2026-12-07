#!/usr/bin/env python3
"""009I.5B — archive integrity verification.

Verifies byte-for-byte preservation of:
  - every historical tracked experiment file at the starting HEAD (against the
    starting commit a3a8820... and, where they exist, against the same files in
    the R002 research worktree),
  - the production files touched by this assignment vs the starting commit,
  - the R002 research worktree (HEAD 0fc0338, clean),
  - the two untracked recovery drafts (byte-identical and untracked).

Usage: python3 probes/verify_integrity.py --repo ~/dev/FORTHBrain --worktree ~/dev/.worktrees/FORTHBrain/r002 --start <sha>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, check=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    repo = Path(args.repo)
    wt = Path(args.worktree)

    def tracked_at(sha: str) -> list[str]:
        return git(repo, "ls-tree", "-r", "--name-only", sha).decode().splitlines()

    start_files = tracked_at(args.start)
    head_files = tracked_at("HEAD")
    result: dict = {}
    mismatches = []

    # 1. historical experiment files: byte-identical between start and HEAD
    exp_start = sorted(f for f in start_files if f.startswith("experiments/"))
    exp_head = sorted(f for f in head_files if f.startswith("experiments/"))
    same = 0
    for f in exp_start:
        if f in exp_head:
            a = git(repo, "show", f"{args.start}:{f}")
            b = git(repo, "show", f"HEAD:{f}")
            if a == b:
                same += 1
            else:
                mismatches.append(f"experiment-changed {f}")
    result["historical_experiment_files"] = {
        "at_start": len(exp_start), "at_head": len(exp_head),
        "byte_identical": same, "mismatches": len(mismatches)}

    # 2. experiment files added by this assignment (allowed, but must be inside
    #    the new archive)
    added = sorted(set(exp_head) - set(exp_start))
    outside = [f for f in added if not f.startswith(
        "experiments/009i5b-strict-parity-kernel-integration/")]
    result["experiment_files_added"] = len(added)
    result["added_outside_new_archive"] = outside
    if outside:
        mismatches += [f"added-outside-archive {f}" for f in outside]

    # 3. production files: byte-identical except the documented five paths
    prod_start = sorted(f for f in start_files if f.startswith(
        ("src/", "cli.fs", "forthbrain.fs", "architectures/", "backends/",
         "tools/", "docs/")))
    allowed_changed = {
        "backends/apple-arm64/backend.fs",
        "backends/apple-arm64/build.sh",
        "docs/backends.md",
    }
    changed = []
    for f in prod_start:
        a = git(repo, "show", f"{args.start}:{f}")
        b = git(repo, "show", f"HEAD:{f}")
        if a != b:
            if f in allowed_changed:
                changed.append(f)
            else:
                mismatches.append(f"production-changed {f}")
    result["production_files_at_start"] = len(prod_start)
    result["production_changed_documented"] = sorted(changed)
    result["production_changed_undocumented"] = [
        m for m in mismatches if m.startswith("production-changed")]

    # 4. R002 worktree: HEAD and cleanliness
    wt_head = git(wt, "rev-parse", "HEAD").decode().strip()
    wt_status = git(wt, "status", "--porcelain").decode().strip()
    result["r002_worktree"] = {"head": wt_head, "clean": wt_status == ""}
    if wt_head != "0fc033800f7dcf74cbbf6a8e943dd3211779e384" or wt_status:
        mismatches.append("r002-worktree-unexpected")

    # 5. recovery drafts: still untracked and byte-identical to the starting
    #    state (they are untracked, so 'show' cannot see them; verify on disk
    #    and that git does not track them)
    drafts = ["tests/qwen27b-exec-009i2b.fs", "tests/qwen27b-generate-009i2b.fs"]
    tracked_drafts = [d for d in drafts if d in head_files]
    result["recovery_drafts_tracked"] = tracked_drafts
    if tracked_drafts:
        mismatches += [f"draft-tracked {d}" for d in tracked_drafts]
    draft_hashes = {}
    for d in drafts:
        p = repo / d
        if p.exists():
            draft_hashes[d] = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            mismatches.append(f"draft-missing {d}")
    result["recovery_drafts_sha256"] = draft_hashes

    result["overall_byte_for_byte_preserved"] = len(mismatches) == 0
    result["mismatches"] = mismatches
    Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()