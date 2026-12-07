"""009I.5A.4 archive-integrity verification.

Checks, by raw bytes:
  1. Every historical tracked experiment archive file is unchanged relative to
     the starting commit 935991d14fec85c8b77e1c5b832792aeedf224b2, except for
     the directories this assignment is allowed to add.
  2. The R002 research worktree is unchanged at its pinned HEAD.
  3. Both untracked recovery drafts are unchanged and still untracked.
  4. No production source outside experiments/ changed during this assignment.
"""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

def _find_root(start):
    for candidate in [start, *start.parents]:
        if (candidate / "AGENTS.md").is_file() and (candidate / "forthbrain.fs").is_file():
            return candidate
    raise SystemExit("cannot locate the FORTHBrain repository root")


ROOT = _find_root(Path(__file__).resolve().parent)
START = "935991d14fec85c8b77e1c5b832792aeedf224b2"
R002 = Path("/Users/<user>/dev/.worktrees/FORTHBrain/r002")
R002_HEAD = "0fc033800f7dcf74cbbf6a8e943dd3211779e384"
DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs":
        "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs":
        "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}
ALLOWED_NEW = "experiments/009i5a4-final-contract-verification/"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout


def main():
    out = {"start_commit": START, "checks": {}}

    # 1. historical tracked experiment archives unchanged
    tracked = git(["ls-tree", "-r", "--name-only", START, "experiments/"]).split()
    mismatches = []
    checked = 0
    for rel in tracked:
        p = ROOT / rel
        if not p.is_file():
            mismatches.append({"path": rel, "problem": "missing"})
            continue
        expected = subprocess.run(["git", "hash-object", str(p)], cwd=ROOT,
                                  capture_output=True, text=True, check=True).stdout.strip()
        tree = git(["rev-parse", f"{START}:{rel}"]).strip()
        checked += 1
        if expected != tree:
            mismatches.append({"path": rel, "expected_blob": tree, "observed_blob": expected})
    out["checks"]["historical_experiment_archives"] = {
        "files_checked": checked,
        "mismatches": mismatches,
        "preserved": not mismatches,
    }

    # 2. no production source outside experiments/ changed since the start commit
    changed = git(["diff", "--name-only", START, "--", "src/", "tests/", "tools/",
                   "forthbrain.fs", "backends/", "docs/"]).split()
    out["checks"]["production_diff_since_start"] = {
        "changed_paths": changed,
        "clean": not changed,
    }

    # 3. R002 worktree unchanged
    r002_head = git(["rev-parse", "HEAD"], cwd=R002).strip()
    r002_status = git(["status", "--porcelain=v1"], cwd=R002).strip()
    r002_files = git(["ls-tree", "-r", "--name-only", R002_HEAD], cwd=R002).split()
    r002_mismatch = []
    for rel in r002_files:
        p = R002 / rel
        if not p.is_file():
            r002_mismatch.append({"path": rel, "problem": "missing"})
            continue
        observed = subprocess.run(["git", "hash-object", str(p)], cwd=R002,
                                  capture_output=True, text=True, check=True).stdout.strip()
        tree = git(["rev-parse", f"{R002_HEAD}:{rel}"], cwd=R002).strip()
        if observed != tree:
            r002_mismatch.append({"path": rel, "expected_blob": tree, "observed_blob": observed})
    out["checks"]["r002_worktree"] = {
        "expected_head": R002_HEAD,
        "actual_head": r002_head,
        "head_matches": r002_head == R002_HEAD,
        "status": r002_status,
        "files_checked": len(r002_files),
        "mismatches": r002_mismatch,
        "preserved": r002_head == R002_HEAD and not r002_status and not r002_mismatch,
    }

    # 4. untracked recovery drafts preserved
    drafts = {}
    for rel, expected in DRAFTS.items():
        p = ROOT / rel
        observed = sha256(p) if p.is_file() else None
        drafts[rel] = {
            "expected_sha256": expected,
            "observed_sha256": observed,
            "preserved": observed == expected,
        }
    status = git(["status", "--porcelain=v1"]).splitlines()
    untracked = {line[3:] for line in status if line.startswith("?? ")}
    drafts_untracked = all(rel in untracked for rel in DRAFTS)
    out["checks"]["recovery_drafts"] = {
        "files": drafts,
        "still_untracked": drafts_untracked,
        "preserved": all(d["preserved"] for d in drafts.values()) and drafts_untracked,
    }

    # 5. working tree: only the new experiment archive and the drafts are new
    new_paths = sorted(p for p in untracked if not p.startswith(ALLOWED_NEW))
    out["checks"]["working_tree"] = {
        "untracked_outside_new_archive": new_paths,
        "only_expected_untracked": new_paths == sorted(DRAFTS),
    }

    out["all_preserved"] = (
        out["checks"]["historical_experiment_archives"]["preserved"]
        and out["checks"]["production_diff_since_start"]["clean"]
        and out["checks"]["r002_worktree"]["preserved"]
        and out["checks"]["recovery_drafts"]["preserved"]
        and out["checks"]["working_tree"]["only_expected_untracked"]
    )
    print(json.dumps(out, indent=2))
    return 0 if out["all_preserved"] else 1


if __name__ == "__main__":
    sys.exit(main())
