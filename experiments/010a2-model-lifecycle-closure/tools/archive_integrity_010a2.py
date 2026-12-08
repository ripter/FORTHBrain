#!/usr/bin/env python3
"""010A.2 — archive integrity computation.

Computes, with a fully documented recipe, per-file SHA-256 aggregates over
tracked experiment files at two revisions, so the byte-for-byte preservation
of the historical archives can be checked independently.

Recipe (documented so it is reproducible):
  1. paths = `git ls-tree -r --name-only <rev> -- experiments/`, in git's
     own sorted order, filtered to exclude the assignment archives
     010a-unified-model-loading, 010ar-model-graduation-review,
     010a1-model-lifecycle-completion and 010a2-model-lifecycle-closure.
  2. digest_i = SHA-256 of `git cat-file blob <rev>:<path_i>`
  3. aggregate = SHA-256 of the concatenation of the ASCII lines
     "<digest_i>  <path_i>\\n" in that order.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
EXCLUDE = (
    "experiments/010a-unified-model-loading/",
    "experiments/010ar-model-graduation-review/",
    "experiments/010a1-model-lifecycle-completion/",
    "experiments/010a2-model-lifecycle-closure/",
)


def ls_tree(rev: str, exclude: bool = True) -> list[str]:
    out = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", rev, "--", "experiments/"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    paths = [p for p in out.splitlines() if p]
    if exclude:
        paths = [p for p in paths if not p.startswith(EXCLUDE)]
    return paths


def digest(rev: str, path: str) -> tuple[str, int]:
    data = subprocess.run(
        ["git", "cat-file", "blob", f"{rev}:{path}"],
        cwd=ROOT, capture_output=True, check=True).stdout
    return hashlib.sha256(data).hexdigest(), len(data)


def aggregate(rev: str, paths: list[str]) -> dict:
    lines = []
    total = 0
    for p in paths:
        d, n = digest(rev, p)
        total += n
        lines.append(f"{d}  {p}\n")
    return {
        "rev": rev,
        "files": len(paths),
        "total_bytes": total,
        "aggregate_sha256": hashlib.sha256("".join(lines).encode()).hexdigest(),
    }


def main() -> int:
    base = "d18870e448de67879a94d2535e2516769c0dae1d"   # 010A.R review HEAD
    head = "62b3fb8cb52033d2baa5b95f7986c01a897d2a12"   # 010A.2 start HEAD
    paths_base = ls_tree(base)
    paths_head = ls_tree(head)
    result = {
        "recipe": "see module docstring",
        "excluded_archives": list(EXCLUDE),
        "baseline_010ar_review_head": aggregate(base, paths_base),
        "start_head": aggregate(head, paths_head),
    }
    result["path_sets_identical"] = paths_base == paths_head
    result["aggregates_identical"] = (
        result["baseline_010ar_review_head"]["aggregate_sha256"]
        == result["start_head"]["aggregate_sha256"])
    # per-file digests for the two immediately preceding archives at HEAD
    for name in ("010ar-model-graduation-review",
                 "010a1-model-lifecycle-completion"):
        prefix = f"experiments/{name}/"
        files = [p for p in ls_tree(head, exclude=False) if p.startswith(prefix)]
        lines = []
        total = 0
        for p in files:
            d, n = digest(head, p)
            total += n
            lines.append(f"{d}  {p}\n")
        result[name] = {
            "files": len(files),
            "total_bytes": total,
            "aggregate_sha256": hashlib.sha256(
                "".join(lines).encode()).hexdigest(),
        }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
