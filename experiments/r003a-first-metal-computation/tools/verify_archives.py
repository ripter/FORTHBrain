#!/usr/bin/env python3
"""Verify every tracked pre-R003 experiment file against alpha.2 SHA-256."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
START = "c6605c794962a5511eb15900fdac25a21bc7bc16"
OUT = ROOT / "experiments/r003a-first-metal-computation/evidence/archive-integrity.json"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def archive_tree() -> dict[str, str]:
    tree = {}
    for entry in git("ls-tree", "-rz", START, "--", "experiments").split(b"\0"):
        if not entry:
            continue
        meta, name = entry.split(b"\t", 1)
        mode, kind, blob = meta.split()
        assert kind == b"blob" and mode in (b"100644", b"100755"), entry
        tree[name.decode()] = blob.decode()
    return tree


def blob_hashes(tree: dict[str, str]) -> dict[str, str]:
    hashes = {}
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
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


def main() -> int:
    expected = blob_hashes(archive_tree())
    missing, changed = [], []
    for name, digest in expected.items():
        path = ROOT / name
        if not path.is_file():
            missing.append(name)
        elif path.is_symlink() or sha(path.read_bytes()) != digest:
            changed.append(name)
    manifest = sha("".join(f"{digest}  {name}\n" for name, digest in expected.items()).encode())
    result = {
        "experiment": "R003.A",
        "verification_start": START,
        "method": "Every tracked experiments/ blob at alpha.2, SHA-256 compared with the current working tree; R003.A is absent from the baseline population by construction.",
        "historical_archive_count": len(expected),
        "historical_archive_manifest_sha256": manifest,
        "missing": missing,
        "changed": changed,
        "ok": not missing and not changed,
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
