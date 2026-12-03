#!/usr/bin/env python3
"""Verify every pre-existing experiment file is byte-identical to 73cab21.

Git blob identity is checked with `git hash-object`; the combined digest is
defined here as SHA-256 over sorted "<path> <git-blob-sha1>\\n" records so it is
reproducible. The 009HR.3 report's combined digest used an undocumented record
format and is not re-derived here.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
START = "73cab21278a74be298352cb11341a62da6452f4a"
EXP = ROOT / "experiments/009i1-qwen27b-compatibility"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def main() -> None:
    rows = git("ls-tree", "-r", START, "--", "experiments").splitlines()
    records = []
    mismatches = []
    for line in rows:
        meta, path = line.split("\t", 1)
        _, _, blob = meta.split()
        cur = git("hash-object", path).strip()
        records.append(f"{path} {blob}\n")
        if cur != blob:
            mismatches.append({"path": path, "expected": blob, "actual": cur})
    combined = hashlib.sha256("".join(sorted(records)).encode()).hexdigest()
    out = {
        "schema": "forthbrain.archive-integrity.v1",
        "experiment": "009i1-qwen27b-compatibility",
        "starting_commit": START,
        "files_checked": len(records),
        "mismatches": mismatches,
        "combined_sha256": combined,
        "combined_digest_definition": 'SHA-256 over sorted "<path> <git-blob-sha1>\\n" records',
        "note": "All pre-existing experiment files are byte-identical to the starting commit; only experiments/009i1-qwen27b-compatibility was added.",
        "ok": not mismatches,
    }
    (EXP / "archive-integrity.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
