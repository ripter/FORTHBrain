#!/usr/bin/env python3
"""Verify pre-existing experiment archives are byte-identical to the start commit."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
START = "b1479ffe8118c893b46aa727dc8f2e41e947fc62"
SELF = "experiments/009i2a1-bf16-activation-contract/"


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


def main() -> int:
    rows = []
    for line in git("ls-tree", "-r", START, "experiments").splitlines():
        meta, path = line.split("\t", 1)
        if path.startswith(SELF):
            continue
        rows.append((path, meta.split()[2]))

    mismatches = []
    missing = []
    records = []
    for path, want in sorted(rows):
        p = ROOT / path
        if not p.exists():
            missing.append(path)
            continue
        got = git("hash-object", path).strip()
        records.append(f"{path} {want}\n")
        if got != want:
            mismatches.append({"path": path, "expected": want, "actual": got})

    # New files under pre-existing experiment directories must not appear.
    tracked = {p for p, _ in rows}
    extra = []
    for p in (ROOT / "experiments").rglob("*"):
        if not p.is_file():
            continue
        rel = str(p.relative_to(ROOT))
        if (rel.startswith(SELF) or "__pycache__" in rel
                or rel.endswith(".DS_Store")):
            continue
        if rel not in tracked:
            extra.append(rel)

    digest = hashlib.sha256("".join(records).encode()).hexdigest()
    out = {
        "schema": "forthbrain.009i2a1.archive-integrity.v1",
        "starting_commit": START,
        "files_checked": len(rows) - len(missing),
        "mismatches": mismatches,
        "missing": missing,
        "extra_untracked_files_in_old_archives": sorted(extra),
        "combined_sha256": digest,
        "definition": "SHA-256 over sorted '<path> <git-blob-sha1>\\n' at the start commit",
        "ok": not mismatches and not missing and not extra,
    }
    dest = Path(__file__).resolve().parents[1] / "archive-integrity.json"
    dest.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
