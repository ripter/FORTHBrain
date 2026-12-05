#!/usr/bin/env python3
"""Verify historical experiment archives and both recovery drafts byte-for-byte."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT_JSON = Path(__file__).resolve().parents[1] / "archive-integrity.json"
START_COMMIT = "fee3357ca0063775954ed61b0c6280b2b3edb26f"

EXPECTED_DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", START_COMMIT, "--", "experiments"],
        cwd=ROOT,
        text=True,
    ).splitlines()

    missing, changed = [], []
    manifest = hashlib.sha256()
    for rel in sorted(tracked):
        fp = ROOT / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        original = subprocess.check_output(["git", "show", f"{START_COMMIT}:{rel}"], cwd=ROOT)
        current = fp.read_bytes()
        manifest.update(f"{sha256(current)}  {rel}\n".encode())
        if sha256(original) != sha256(current):
            changed.append(rel)

    drafts = {}
    drafts_ok = True
    for rel, expected in EXPECTED_DRAFTS.items():
        fp = ROOT / rel
        actual = sha256(fp.read_bytes()) if fp.is_file() else None
        ok = actual == expected
        drafts_ok = drafts_ok and ok
        drafts[rel] = {
            "expected_sha256": expected,
            "actual_sha256": actual,
            "unchanged": ok,
        }

    ok_all = not missing and not changed and drafts_ok
    result = {
        "starting_commit": START_COMMIT,
        "historical_files_checked": len(tracked),
        "archive_manifest_sha256": manifest.hexdigest(),
        "missing": len(missing),
        "changed": len(changed),
        "missing_files": missing,
        "changed_files": changed,
        "recovery_drafts": drafts,
        "byte_for_byte_preserved": ok_all,
    }
    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"Checked {len(tracked)} historical files: missing={len(missing)}, "
        f"changed={len(changed)}, drafts_ok={drafts_ok}"
    )
    if not ok_all:
        raise AssertionError(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
