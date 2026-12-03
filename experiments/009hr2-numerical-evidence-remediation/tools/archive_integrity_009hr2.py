"""009HR.2 historical archive integrity check.

Compares every experiment file tracked at the assignment's starting commit
against the current working tree using Git blob identity, and cross-checks the
SHA-256 values stored by Experiment 009H.1.
"""
import hashlib
import json
import subprocess
from pathlib import Path

START = "a352cfc12086337b237591f63db38dcdf71bb469"
OUT = Path("experiments/009hr2-numerical-evidence-remediation/evidence/archive-integrity.json")

tree = subprocess.check_output(["git", "ls-tree", "-r", "-z", START, "--", "experiments"])
records = [r.split(b"\t", 1) for r in tree.split(b"\0") if r]
digest = hashlib.sha256()
bad = []
for header, name in records:
    path = Path(name.decode())
    if not path.exists():
        bad.append({"path": str(path), "reason": "missing"})
        continue
    data = path.read_bytes()
    oid = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest().encode()
    if oid != header.split()[-1]:
        bad.append({"path": str(path), "reason": "blob mismatch"})
    digest.update(hashlib.sha256(data).hexdigest().encode() + b"  " + name + b"\n")

h1 = json.loads(Path("experiments/009h1-native-recurrent/regression-results.json").read_text())
expected = h1["archive_integrity"]["new_archive_sha256"]
wrong = []
for path, sha in expected.items():
    p = Path(path)
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        wrong.append(path)

result = {
    "start": START,
    "historical_files": len(records),
    "blob_mismatches": bad,
    "manifest_sha256": digest.hexdigest(),
    "h1_stored_hashes": len(expected),
    "h1_hash_mismatches": wrong,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
raise SystemExit(bool(bad or wrong))
