#!/usr/bin/env python3
"""Verify all historical experiment archive files and untracked recovery drafts are byte-identical."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
OUT_JSON = Path(__file__).resolve().parents[1] / "archive-integrity.json"
START_COMMIT = "79dfd0ae178abe05821c005912a65a324f09a350"

EXPECTED_DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    tracked = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", START_COMMIT, "--", "experiments"],
        cwd=ROOT,
        text=True,
    ).splitlines()

    missing = []
    changed = []
    manifest_h = hashlib.sha256()

    for rel in sorted(tracked):
        fp = ROOT / rel
        if not fp.is_file():
            missing.append(rel)
            continue
        orig = subprocess.check_output(["git", "show", f"{START_COMMIT}:{rel}"], cwd=ROOT)
        cur = fp.read_bytes()
        s_orig = sha256_bytes(orig)
        s_cur = sha256_bytes(cur)
        manifest_h.update(f"{s_cur}  {rel}\n".encode())
        if s_orig != s_cur:
            changed.append(rel)

    draft_res = {}
    drafts_ok = True
    for rel, exp_sha in EXPECTED_DRAFTS.items():
        fp = ROOT / rel
        act_sha = sha256_bytes(fp.read_bytes()) if fp.is_file() else None
        ok = act_sha == exp_sha
        if not ok:
            drafts_ok = False
        draft_res[rel] = {
            "expected_sha256": exp_sha,
            "actual_sha256": act_sha,
            "unchanged": ok,
        }

    ok_all = len(missing) == 0 and len(changed) == 0 and drafts_ok
    res = {
        "starting_commit": START_COMMIT,
        "historical_files_checked": len(tracked),
        "archive_manifest_sha256": manifest_h.hexdigest(),
        "missing": len(missing),
        "changed": len(changed),
        "missing_files": missing,
        "changed_files": changed,
        "recovery_drafts": draft_res,
        "byte_for_byte_preserved": ok_all,
    }
    OUT_JSON.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Checked {len(tracked)} historical archive files: missing={len(missing)}, changed={len(changed)}, drafts_ok={drafts_ok}")
    if not ok_all:
        raise AssertionError(f"Archive integrity failure: {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
