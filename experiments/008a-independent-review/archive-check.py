#!/usr/bin/env python3
"""Verify earlier archive files against the immutable Experiment 008 Git tree."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = "eea1518b9382cb41a64ba783b2123860ed2fa74a"


def git(*args, input_bytes=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, input=input_bytes)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    tree = git("ls-tree", "-r", "-z", BASE, "--", "experiments").split(b"\0")
    entries = [item.split(b"\t", 1) for item in tree if item]
    requests = b"".join(item[0].split()[2] + b"\n" for item in entries)
    raw = git("cat-file", "--batch", input_bytes=requests)
    cursor = 0
    checksums = {}
    archive_counts = {}
    for meta, name in entries:
        end = raw.index(b"\n", cursor)
        size = int(raw[cursor:end].split()[2])
        data = raw[end + 1:end + 1 + size]
        cursor = end + 2 + size
        path = name.decode()
        expected = digest(data)
        actual = digest((ROOT / path).read_bytes())
        if expected != actual:
            raise SystemExit(f"archive mismatch: {path}")
        checksums[path] = expected
        archive = path.split("/")[1]
        archive_counts[archive] = archive_counts.get(archive, 0) + 1
    old = json.loads((ROOT / "experiments/008-activation-research/environment.json").read_text())
    previous = old["previous_archive_sha256"]
    mismatches = [path for path, value in previous.items() if checksums.get(path) != value]
    if mismatches:
        raise SystemExit(f"Experiment 008 historical manifest mismatches: {mismatches}")
    for archive in archive_counts:
        if git("diff", "--name-only", BASE, "HEAD", "--", f"experiments/{archive}"):
            raise SystemExit(f"committed archive change: {archive}")
        if git("ls-files", "--others", "--exclude-standard", "--", f"experiments/{archive}"):
            raise SystemExit(f"untracked archive change: {archive}")
    manifest = "".join(f"{value}  {path}\n" for path, value in sorted(checksums.items()))
    print(json.dumps({
        "baseline_commit": BASE,
        "files_verified": len(checksums),
        "experiment_008_recorded_hashes_verified": len(previous),
        "manifest_sha256": digest(manifest.encode()),
        "archive_file_counts": archive_counts,
        "unchanged": True,
    }, indent=2))


if __name__ == "__main__":
    main()
