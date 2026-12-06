#!/usr/bin/env python3
"""Read-only SHA-256 verification of the historical archive at the R002.E start.

Same method and manifest format as the 009I.4R.3 / R002.S / R002.P / R002.V tools;
only the start commit and the new-experiment directory differ. Nothing under
experiments/ is written by this tool.

The historical population is the set of tracked files under experiments/ at the
start commit, so the R002.E directory (which does not exist in that tree) is
excluded by construction rather than by a name filter.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
START = "bca6d3c81ebf34e6d8a231ddf1fc5a586d7f7459"
NEW_DIRS = ["experiments/r002e-research-errata"]
DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def archive_tree(commit: str) -> dict[str, str]:
    tree = {}
    for entry in git("ls-tree", "-rz", commit, "--", "experiments").split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, blob = meta.split()
        assert kind == b"blob" and mode in (b"100644", b"100755"), entry
        tree[name.decode()] = blob.decode()
    return tree


def blob_hashes(tree: dict[str, str]) -> dict[str, str]:
    hashes = {}
    with subprocess.Popen(
        ["git", "cat-file", "--batch"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as process:
        for blob in dict.fromkeys(tree.values()):
            process.stdin.write(blob.encode() + b"\n")
            process.stdin.flush()
            actual, kind, size = process.stdout.readline().split()
            assert actual.decode() == blob and kind == b"blob"
            hashes[blob] = sha(process.stdout.read(int(size)))
            assert process.stdout.read(1) == b"\n"
        process.stdin.close()
        assert process.wait() == 0
    return {name: hashes[blob] for name, blob in tree.items()}


def manifest_hash(hashes: dict[str, str]) -> str:
    return sha("".join(f"{digest}  {name}\n" for name, digest in hashes.items()).encode())


def main() -> int:
    tree = archive_tree(START)
    expected = blob_hashes(tree)
    missing, changed = [], []
    for name, digest in expected.items():
        path = ROOT / name
        if not path.is_file():
            missing.append(name)
        elif path.is_symlink() or sha(path.read_bytes()) != digest:
            changed.append(name)

    untracked = set(git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0"))
    drafts = {
        name: {
            "expected_sha256": digest,
            "current_sha256": sha((ROOT / name).read_bytes()) if (ROOT / name).is_file() else None,
            "untracked": name in untracked,
        }
        for name, digest in DRAFTS.items()
    }

    new_experiment = sorted(
        p.relative_to(ROOT).as_posix()
        for directory in NEW_DIRS
        for p in (ROOT / directory).rglob("*")
        if p.is_file()
    )
    preserved = (
        not missing
        and not changed
        and all(row["expected_sha256"] == row["current_sha256"] and row["untracked"]
                for row in drafts.values())
    )
    result = {
        "experiment": "R002.E",
        "verification_start": START,
        "method": "Git tree blobs at the verification start compared with working-tree SHA-256; manifest format '<hash>  <path>\\n' in Git tree order",
        "historical_archive_population": "tracked files under experiments/ at the verification start (this experiment's directory does not exist in that tree)",
        "historical_archive_count": len(expected),
        "historical_archive_manifest_sha256": manifest_hash(expected),
        "missing": missing,
        "changed": changed,
        "recovery_drafts": drafts,
        "new_experiment_files_excluded_from_historical_population": new_experiment,
        "byte_for_byte_preserved": preserved,
    }
    print(json.dumps(result, indent=2))
    return 0 if preserved else 1


if __name__ == "__main__":
    raise SystemExit(main())
