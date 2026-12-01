"""Compare every earlier archive blob with the Experiment 008 baseline and its recorded hashes."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess


BASE = "eea1518b9382cb41a64ba783b2123860ed2fa74a"


def git(*args, data=None):
    return subprocess.check_output(["git", *args], input=data)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    root = Path(git("rev-parse", "--show-toplevel").decode().strip())
    entries = [line.split(b"\t", 1) for line in git("ls-tree", "-rz", BASE, "experiments").split(b"\0") if line]
    objects = git("cat-file", "--batch", data=b"".join(meta.split()[2] + b"\n" for meta, _ in entries))
    hashes = {}
    manifest = []
    each = defaultdict(list)
    cursor = 0
    for _, name_bytes in entries:
        end = objects.index(b"\n", cursor)
        size = int(objects[cursor:end].split()[2])
        blob = objects[end + 1:end + 1 + size]
        cursor = end + 2 + size
        name = name_bytes.decode()
        checksum = sha(blob)
        assert sha((root / name).read_bytes()) == checksum, f"Working-tree change: {name}"
        hashes[name] = checksum
        line = f"{checksum}  {name}\n".encode()
        manifest.append(line)
        each[name.split("/")[1]].append(line)
    archive_env = root / "experiments/008-activation-research/environment.json"
    previous = json.loads(archive_env.read_text())["previous_archive_sha256"]
    mismatches = sorted(name for name, checksum in previous.items() if hashes.get(name) != checksum)
    assert not mismatches, mismatches
    for directory in each:
        path = f"experiments/{directory}"
        assert not git("diff", "--name-only", BASE, "HEAD", "--", path), f"Committed change: {path}"
        assert not git("ls-files", "--others", "--exclude-standard", "--", path), f"Untracked change: {path}"
    print(json.dumps({
        "baseline": BASE,
        "files": len(hashes),
        "checked_against_008_manifest": len(previous),
        "manifest_sha256": sha(b"".join(manifest)),
        "archives": {name: {"files": len(lines), "sha256": sha(b"".join(lines))} for name, lines in each.items()},
    }, indent=2))


if __name__ == "__main__":
    main()
