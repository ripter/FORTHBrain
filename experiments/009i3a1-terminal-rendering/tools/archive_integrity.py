"""Verify all earlier experiment archives and recovery drafts remain unchanged."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
START = "c7956e14388a52c45336e18abee9b90425756a95"

listing = subprocess.check_output(
    ["git", "ls-tree", "-rz", START, "--", "experiments"], cwd=ROOT
)
entries = [entry.split(b"\t", 1) for entry in listing.split(b"\0") if entry]
manifest = hashlib.sha256()
changed: list[str] = []
missing: list[str] = []

with subprocess.Popen(
    ["git", "cat-file", "--batch"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    cwd=ROOT,
) as git:
    assert git.stdin is not None and git.stdout is not None
    for meta, name in entries:
        _, kind, oid = meta.split()
        assert kind == b"blob"
        git.stdin.write(oid + b"\n")
        git.stdin.flush()
        size = int(git.stdout.readline().split()[2])
        digest = hashlib.sha256(git.stdout.read(size)).hexdigest()
        assert git.stdout.read(1) == b"\n"
        manifest.update(digest.encode() + b"  " + name + b"\n")
        path = ROOT / name.decode()
        if not path.exists():
            missing.append(name.decode())
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            changed.append(name.decode())
    git.stdin.close()
    assert git.wait() == 0

drafts = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}
for name, digest in drafts.items():
    p = ROOT / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, f"draft changed: {name}"
    assert not subprocess.check_output(["git", "ls-files", "--", name], cwd=ROOT), f"draft tracked: {name}"

report = dict(
    starting_commit=START,
    files_checked=len(entries),
    missing=missing,
    changed=changed,
    sha256_manifest=manifest.hexdigest(),
    unchanged_untracked_drafts=drafts,
)
out_path = ROOT / "experiments/009i3a1-terminal-rendering/archive-integrity.json"
out_path.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
assert not changed and not missing
