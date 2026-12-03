#!/usr/bin/env python3
"""Verify pre-existing experiment archives are byte-identical to the start commit."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
START = "50bd4223c8cc87ab5136e1407a93b004b3784933"
SELF = "experiments/009i2a2-q8-recurrent-compatibility/"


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
        "schema": "forthbrain.009i2a2.archive-integrity.v1",
        "starting_commit": START,
        "files_checked": len(rows) - len(missing),
        "mismatches": mismatches,
        "missing": missing,
        "extra_untracked_files_in_old_archives": sorted(extra),
        "combined_sha256": digest,
    }
    dest = Path(__file__).resolve().parents[1] / "archive-integrity.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"checked={out['files_checked']} mismatches={len(mismatches)} "
          f"missing={len(missing)} extra={len(extra)} sha256={digest}")
    return 0 if (not mismatches and not missing and not extra) else 1


if __name__ == "__main__":
    raise SystemExit(main())
