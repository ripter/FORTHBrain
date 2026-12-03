"""Verify bytes against immutable Git blobs, allowing later experiment directories."""
import hashlib
import json
import subprocess
from pathlib import Path

start = "c3d4cf12729c93259b322ecbc642a56e523a28db"
tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", start, "--", "experiments"])
digest = hashlib.sha256()
bad = []
records = [r.split(b"\t", 1) for r in tree.split(b"\0") if r]
for header, name in records:
    data = Path(name.decode()).read_bytes()
    oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest().encode()
    if oid != header.split()[-1]:
        bad.append(name.decode())
    digest.update(hashlib.sha256(data).hexdigest().encode() + b"  " + name + b"\n")
h1 = json.loads(Path("experiments/009h1-native-recurrent/regression-results.json").read_text())
expected = h1["archive_integrity"]["new_archive_sha256"]
wrong = [p for p, h in expected.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
print(json.dumps(dict(start=start, historical_files=len(records), blob_mismatches=bad,
                      manifest_sha256=digest.hexdigest(), h1_stored_hashes=len(expected),
                      h1_hash_mismatches=wrong), indent=2))
raise SystemExit(bool(bad or wrong))
