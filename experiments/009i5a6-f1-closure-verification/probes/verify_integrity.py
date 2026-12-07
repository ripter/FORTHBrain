"""009I.5A.6 — archive integrity for the F-1 closure verification.

Reuses the raw-byte tree verification approach of the archived
009I.5A.5 probes/verify_integrity.py, extended to also pin the starting HEAD
(72f8e52) so that the 009I.5A.5 archive itself is covered.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
PREVIOUS_REVIEW = "e9aaaf82c0d0412b2c89298d2a08f58a0c374930"
START_HEAD = "72f8e527acdeeacea206bd468df096c7c14a8c7f"
R002 = ROOT.parent / ".worktrees/FORTHBrain/r002"
R002_HEAD = "0fc033800f7dcf74cbbf6a8e943dd3211779e384"
DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs":
        "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs":
        "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}


def git(root, *args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=root)


def verify_tree(root, rev, *scope):
    object_format = git(root, "rev-parse", "--show-object-format").decode().strip()
    manifest = hashlib.sha256()
    mismatches = []
    entries = git(root, "ls-tree", "-rz", rev, "--", *scope).split(b"\0")[:-1]
    for entry in entries:
        meta, name = entry.split(b"\t", 1)
        mode, kind, expected = meta.decode().split()
        path = root / os.fsdecode(name)
        assert kind == "blob", entry
        try:
            if mode == "120000":
                raw = os.fsencode(os.readlink(path))
            elif not path.is_symlink():
                raw = path.read_bytes()
            else:
                raise OSError("regular file replaced by a symlink")
        except OSError as err:
            mismatches.append({"path": os.fsdecode(name), "problem": str(err)})
            continue
        actual = hashlib.new(object_format, f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if actual != expected:
            mismatches.append({"path": os.fsdecode(name), "expected": expected, "actual": actual})
        manifest.update(name + b"\0" + hashlib.sha256(raw).digest())
    return {
        "tree": rev,
        "tracked_files": len(entries),
        "manifest_sha256": manifest.hexdigest(),
        "mismatches": mismatches,
        "preserved": bool(entries) and not mismatches,
    }


def main():
    previous = verify_tree(ROOT, PREVIOUS_REVIEW, "experiments/")
    start = verify_tree(ROOT, START_HEAD, "experiments/")
    production = verify_tree(ROOT, START_HEAD, "src/", "forthbrain.fs", "architectures/",
                             "backends/", "tools/", "docs/")
    r002 = verify_tree(R002, R002_HEAD)
    r002["head"] = git(R002, "rev-parse", "HEAD").decode().strip()
    r002["status"] = git(R002, "status", "--porcelain=v1").decode().splitlines()
    r002["preserved"] &= r002["head"] == R002_HEAD and not r002["status"]
    untracked = git(ROOT, "ls-files", "-z", "--others", "--exclude-standard").split(b"\0")
    drafts = {}
    for path, expected in DRAFTS.items():
        actual = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        drafts[path] = {
            "expected_sha256": expected,
            "actual_sha256": actual,
            "still_untracked": os.fsencode(path) in untracked,
            "preserved": actual == expected and os.fsencode(path) in untracked,
        }
    status = git(ROOT, "status", "--porcelain=v1").decode().splitlines()
    head = git(ROOT, "rev-parse", "HEAD").decode().strip()
    result = {
        "repository_head": head,
        "working_tree_status": status,
        "experiments_at_previous_review": previous,
        "experiments_at_start_head": start,
        "production_at_start_head": production,
        "r002": r002,
        "recovery_drafts": drafts,
    }
    result["all_preserved"] = bool(
        previous["preserved"] and start["preserved"] and production["preserved"]
        and r002["preserved"] and all(d["preserved"] for d in drafts.values()))
    print(json.dumps(result, indent=2))
    return 0 if result["all_preserved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
