#!/usr/bin/env python3
"""Read-only SHA-256 comparison of all pre-008C tracked archives with 008B."""
import collections
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BASE = "9dbd531eaf57eed1e2f0840467f6f593879bdea6"


def git(*args, input_bytes=None):
    return subprocess.check_output(["git", *args], cwd=ROOT, input=input_bytes)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    entries = [
        entry.split(b"\t", 1)
        for entry in git("ls-tree", "-rz", BASE, "--", "experiments").split(b"\0")
        if entry
    ]
    raw = git("cat-file", "--batch",
              input_bytes=b"".join(meta.split()[2] + b"\n" for meta, _ in entries))
    cursor = 0
    hashes = {}
    problems = []
    counts = collections.Counter()
    for meta, encoded_path in entries:
        end = raw.index(b"\n", cursor)
        size = int(raw[cursor:end].split()[2])
        data = raw[end + 1:end + 1 + size]
        cursor = end + 2 + size
        path = encoded_path.decode()
        expected = digest(data)
        hashes[path] = expected
        counts[path.split("/")[1]] += 1
        try:
            actual = digest((ROOT / path).read_bytes())
        except FileNotFoundError:
            actual = None
        if expected != actual:
            problems.append({"path": path, "expected": expected, "actual": actual})
    manifest = "".join(f"{value}  {path}\n" for path, value in sorted(hashes.items()))
    previous = json.loads((ROOT / "experiments/008-activation-research/environment.json").read_text())
    old = previous["previous_archive_sha256"]
    old_mismatches = [p for p, h in old.items() if hashes.get(p) != h]
    result = {
        "baseline_commit": BASE,
        "tracked_archive_files": len(hashes),
        "sha256_manifest": digest(manifest.encode()),
        "archive_counts": dict(sorted(counts.items())),
        "files_mismatched_or_missing": problems,
        "experiment_008_historical_checksums_checked": len(old),
        "experiment_008_historical_mismatches": old_mismatches,
        "scope": "Tracked archive files at 008B baseline; excludes ignored caches and pre-existing untracked audit scripts.",
    }
    print(json.dumps(result, indent=2))
    if problems or old_mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
