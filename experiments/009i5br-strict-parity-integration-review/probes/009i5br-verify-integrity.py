#!/usr/bin/env python3
"""009I.5B.R — archive and workspace integrity verification.

Independently of the archived 009I.5B verifier, this script verifies:

  1. every historical tracked `experiments/` file is byte-identical between the
     integration starting commit and HEAD;
  2. the FULL non-experiment production surface change between the integration
     starting commit and HEAD (both modified AND added files). The archived
     009I.5B verifier only iterated files that already existed at the start
     commit, so newly added production/test files were outside its scope;
  3. the R002 research worktree is unchanged (HEAD + clean);
  4. the two untracked recovery drafts are byte-identical and still untracked;
  5. the archived 009I.5B capture manifest matches the recomputed SHA-256 of
     every archived capture.

Usage:
  python3 probes/009i5br-verify-integrity.py \
      --repo ~/dev/FORTHBrain \
      --worktree ~/dev/.worktrees/FORTHBrain/r002 \
      --start a3a8820fad8ce7040a4cf3f3efc64515b399b4d7 \
      --out archive-integrity.json
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

R002_HEAD = "0fc033800f7dcf74cbbf6a8e943dd3211779e384"
DRAFTS = ["tests/qwen27b-exec-009i2b.fs", "tests/qwen27b-generate-009i2b.fs"]
DRAFT_SHA = {
    "tests/qwen27b-exec-009i2b.fs":
        "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs":
        "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}


def git(repo: Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args],
                          capture_output=True, check=True).stdout


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    repo, wt = Path(a.repo), Path(a.worktree)
    mismatches: list[str] = []
    res: dict = {"review": "009I.5B.R", "start": a.start,
                 "head": git(repo, "rev-parse", "HEAD").decode().strip()}

    def tracked(sha: str) -> list[str]:
        return git(repo, "ls-tree", "-r", "--name-only", sha).decode().splitlines()

    start_files, head_files = tracked(a.start), tracked("HEAD")

    # 1. historical experiment files byte-identical
    exp_start = sorted(f for f in start_files if f.startswith("experiments/"))
    same = 0
    for f in exp_start:
        if git(repo, "show", f"{a.start}:{f}") == git(repo, "show", f"HEAD:{f}"):
            same += 1
        else:
            mismatches.append(f"experiment-changed {f}")
    exp_head = sorted(f for f in head_files if f.startswith("experiments/"))
    res["historical_experiment_files"] = {
        "at_start": len(exp_start), "at_head": len(exp_head),
        "byte_identical": same, "mismatches": len(exp_start) - same}

    # 2. FULL non-experiment surface: modified and added
    non_exp_start = {f for f in start_files if not f.startswith("experiments/")}
    non_exp_head = {f for f in head_files if not f.startswith("experiments/")}
    modified, added = [], []
    for f in sorted(non_exp_start & non_exp_head):
        if git(repo, "show", f"{a.start}:{f}") != git(repo, "show", f"HEAD:{f}"):
            modified.append(f)
    for f in sorted(non_exp_head - non_exp_start):
        added.append(f)
    removed = sorted(non_exp_start - non_exp_head)
    if removed:
        mismatches += [f"non-experiment-removed {f}" for f in removed]
    res["non_experiment_surface"] = {
        "tracked_at_start": len(non_exp_start),
        "tracked_at_head": len(non_exp_head),
        "modified": modified,
        "added": added,
        "removed": removed}

    # 3. R002 worktree
    wt_head = git(wt, "rev-parse", "HEAD").decode().strip()
    wt_status = git(wt, "status", "--porcelain").decode().strip()
    res["r002_worktree"] = {"head": wt_head, "clean": wt_status == "",
                            "expected_head": R002_HEAD}
    if wt_head != R002_HEAD or wt_status:
        mismatches.append("r002-worktree-unexpected")

    # 4. recovery drafts
    tracked_drafts = [d for d in DRAFTS if d in head_files]
    drafts = {}
    for d in DRAFTS:
        p = repo / d
        if p.exists():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            drafts[d] = {"sha256": h, "matches_recorded": h == DRAFT_SHA[d]}
            if h != DRAFT_SHA[d]:
                mismatches.append(f"draft-changed {d}")
        else:
            mismatches.append(f"draft-missing {d}")
    if tracked_drafts:
        mismatches += [f"draft-tracked {d}" for d in tracked_drafts]
    res["recovery_drafts"] = {"tracked": tracked_drafts, "files": drafts}

    # 5. archived capture manifest
    cap = repo / "experiments/009i5b-strict-parity-kernel-integration/evidence/captures"
    man = json.loads((cap / "manifest.json").read_text())
    cap_bad = []
    cap_n = 0
    for p in sorted(cap.glob("*.bin.gz")):
        name = p.name[:-3]
        data = gzip.decompress(p.read_bytes())
        h = hashlib.sha256(data).hexdigest()
        cap_n += 1
        m = man.get(name)
        if m is None or m["sha256"] != h or m["file_size"] != len(data):
            cap_bad.append(name)
    if cap_bad:
        mismatches += [f"capture-manifest-mismatch {n}" for n in cap_bad]
    res["archived_captures"] = {"checked": cap_n, "manifest_mismatches": cap_bad}

    res["overall_ok"] = not mismatches
    res["mismatches"] = mismatches
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
