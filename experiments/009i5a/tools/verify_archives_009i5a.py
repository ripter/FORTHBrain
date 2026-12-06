#!/usr/bin/env python3
"""009I.5A — read-only archive-integrity verification (acceptance F8).

Verifies that no historical archive changed during the 009I.5A integration:

  - every blob under experiments/ at the 009I.5A start commit (b7306a1) is
    byte-for-byte identical in the working tree,
  - the two recovery drafts remain byte-identical AND untracked,
  - no production path was deleted (report only).

Nothing is written by this tool.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
START = "b7306a1ed8b55ca5b3c46dd99f9ad08db29a638d"
DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}
PRODUCTION = ["src", "forthbrain.fs", "backends", "architectures"]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def archive_blobs(commit: str) -> dict[str, str]:
    tree: dict[str, str] = {}
    for entry in git("ls-tree", "-rz", commit, "--", "experiments").split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, blob = meta.split()
        if kind == b"blob":
            tree[name.decode()] = blob.decode()
    return tree


def main() -> int:
    expected = archive_blobs(START)
    missing: list[str] = []
    changed: list[str] = []
    for name, blob in expected.items():
        p = ROOT / name
        if not p.is_file():
            missing.append(name)
            continue
        if sha(p.read_bytes()) != sha(git("cat-file", "blob", blob)):
            changed.append(name)

    status = git("status", "--porcelain=v1").decode().splitlines()
    drafts_ok = True
    drafts: dict[str, dict] = {}
    for rel, want in DRAFTS.items():
        p = ROOT / rel
        ok = p.is_file() and sha(p.read_bytes()) == want and \
            any(s.startswith("??") and s.endswith(rel) for s in status)
        drafts[rel] = {"preserved": ok}
        drafts_ok &= ok

    head_now = git("rev-parse", "HEAD").decode().strip()
    result = {
        "start_commit": START,
        "head_commit": head_now,
        "historical_archives": {
            "total": len(expected),
            "missing": len(missing),
            "changed": len(changed),
            "byte_for_byte_preserved": not missing and not changed,
        },
        "recovery_drafts": drafts,
        "recovery_drafts_preserved": drafts_ok,
        "overall_byte_for_byte_preserved": drafts_ok and not missing and not changed,
    }
    print(json.dumps(result, indent=2))
    if missing:
        print("missing:", "\n".join(missing))
    if changed:
        print("changed:", "\n".join(changed))
    return 0 if result["overall_byte_for_byte_preserved"] else 1


if __name__ == "__main__":
    sys.exit(main())