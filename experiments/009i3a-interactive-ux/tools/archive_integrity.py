"""Compare every earlier experiment file to its 009I.3A starting commit bytes."""
import hashlib
import json
import subprocess
from pathlib import Path

START = "c20655e861d717b2676f50f31df0c4c2c1d70488"
listing = subprocess.check_output(["git", "ls-tree", "-rz", START, "--", "experiments"])
entries = [entry.split(b"\t", 1) for entry in listing.split(b"\0") if entry]
manifest = hashlib.sha256()
changed = []
missing = []
with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE,
                      stdout=subprocess.PIPE) as git:
    for meta, name in entries:
        _, kind, oid = meta.split()
        assert kind == b"blob"
        git.stdin.write(oid + b"\n")
        git.stdin.flush()
        size = int(git.stdout.readline().split()[2])
        digest = hashlib.sha256(git.stdout.read(size)).hexdigest()
        assert git.stdout.read(1) == b"\n"
        manifest.update(digest.encode() + b"  " + name + b"\n")
        path = Path(name.decode())
        if not path.exists():
            missing.append(str(path))
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            changed.append(str(path))
    git.stdin.close()
    assert git.wait() == 0

drafts = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}
for name, digest in drafts.items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest
    assert not subprocess.check_output(["git", "ls-files", "--", name])

report = dict(starting_commit=START, files_checked=len(entries), missing=missing,
              changed=changed, sha256_manifest=manifest.hexdigest(),
              unchanged_untracked_drafts=drafts)
print(json.dumps(report, indent=2))
assert not changed and not missing
