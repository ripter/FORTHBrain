#!/usr/bin/env python3
"""Verify every pre-R003.B/C experiment blob byte-for-byte against fecb0cc."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess

START = "fecb0cc3d6678d5c0aaa6aa5c9d10096a5c3f840"
EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def main() -> int:
    listing = subprocess.check_output(
        ["git", "ls-tree", "-r", START, "--", "experiments"], cwd=ROOT, text=True)
    entries = []
    for line in listing.splitlines():
        metadata, path = line.split("\t", 1)
        _mode, kind, blob = metadata.split()
        if kind == "blob":
            entries.append((blob, path))
    cat = subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                           stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert cat.stdin and cat.stdout
    missing, changed = [], []
    manifest = hashlib.sha256()
    for blob, path in entries:
        cat.stdin.write(blob.encode() + b"\n")
        cat.stdin.flush()
        header = cat.stdout.readline().decode().split()
        if len(header) != 3 or header[1] != "blob":
            raise RuntimeError(f"unexpected cat-file header for {path}: {header}")
        size = int(header[2])
        expected_bytes = cat.stdout.read(size)
        cat.stdout.read(1)
        expected = hashlib.sha256(expected_bytes).hexdigest()
        manifest.update(path.encode() + b"\0" + expected.encode() + b"\n")
        current_path = ROOT / path
        if not current_path.is_file():
            missing.append(path)
            continue
        actual = hashlib.sha256(current_path.read_bytes()).hexdigest()
        if actual != expected:
            changed.append({"path": path, "expected_sha256": expected,
                            "actual_sha256": actual})
    cat.stdin.close()
    if cat.wait() != 0:
        raise RuntimeError("git cat-file failed")
    result = {
        "experiment": "R003.B/C",
        "verification_start": START,
        "method": "Every experiment blob at the starting commit, streamed from git cat-file and SHA-256 compared with the current working tree; new R003.B/C files are outside this baseline population.",
        "historical_archive_count": len(entries),
        "historical_archive_manifest_sha256": manifest.hexdigest(),
        "missing": missing, "changed": changed,
        "r003a_file_count": sum(path.startswith("experiments/r003a-first-metal-computation/") for _, path in entries),
        "ok": not missing and not changed,
    }
    output = EXP / "evidence/archive-integrity.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
