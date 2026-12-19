#!/usr/bin/env python3
"""012D independent archive-integrity verification.

Checks, without trusting the index:
  1. every tracked path under experiments/ in each historical milestone commit
     still matches its blob in the working tree (byte-for-byte, and mode);
  2. the ten original adversarial-review documents match the digests recorded
     in the 012A evidence manifest;
  3. the protected untracked staging directory is unchanged against the
     baseline recorded at the start of 012C (build/tmp/012c/colon.sha, read
     only) and against the fingerprint 012C published;
  4. main, the alpha.1 release branch and the annotated alpha.1 tag still
     resolve to the published commit.

usage: python3 experiments/012d-independent-final-verification/probes/archive_integrity.py
Writes experiments/012e-alpha2-release-preparation/archive-integrity.json
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/012e-alpha2-release-preparation/archive-integrity.json"
REVIEW = ROOT / "experiments/012a-adversarial-public-review"
PROTECTED = REVIEW.parent / (REVIEW.name + ":")
BASELINE = ROOT / "build/tmp/012c/colon.sha"

PUBLISHED = "00cc7b73dc85ee37de948a1273708928ffdbb232"
MILESTONES = {
    "published_alpha1": PUBLISHED,
    "012a_completion": "dbbc816d83692989f4a8a9d7f6e1b51622c0f711",
    "012b_completion": "b661e97204ec6fcd0fd4b25917cc95a8d9e5f4b4",
    "012c_implementation": "517d3f48f020d83c2a9f131f866f4283661109b0",
    "012c_completion": "cc808d004197e76ec23077a29c81604976ab3f74",
    "012d_completion": "777688f64e6f66cbf54cd1753ab4fe618c598848",
}
TAG = "v0.1.0-alpha.1"
TAG_OBJECT = "24609968c5a12da944995e32b018a2608746b084"
PROTECTED_FINGERPRINT_012C = "e9405ad17a48192cb8a941f8e01d4e82717e5c74972b13b8e6852136bc224128"


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_tree(commit: str) -> dict:
    tree = git("ls-tree", "-rz", commit, "--", "experiments")
    checked = 0
    mismatches = []
    for row in tree.split(b"\0"):
        if not row:
            continue
        meta, name = row.split(b"\t", 1)
        mode, kind, oid = meta.split()
        path = ROOT / os.fsdecode(name)
        if not path.exists():
            mismatches.append({"path": os.fsdecode(name), "problem": "missing from working tree"})
            continue
        data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        actual = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode()
        bits = path.lstat().st_mode
        actual_mode = (b"120000" if stat.S_ISLNK(bits)
                       else b"100755" if bits & stat.S_IXUSR else b"100644")
        if kind != b"blob" or actual != oid or mode != actual_mode:
            mismatches.append({"path": os.fsdecode(name), "problem": "blob or mode differs",
                               "expected_mode": mode.decode(), "actual_mode": actual_mode.decode()})
        checked += 1
    return {"commit": commit, "paths_checked": checked, "mismatches": mismatches,
            "manifest_sha256": hashlib.sha256(tree).hexdigest()}


def main() -> None:
    out: dict = {
        "schema_version": "1.0.0",
        "assignment": "012E",
        "head": git("rev-parse", "HEAD").decode().strip(),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD").decode().strip(),
        "milestone_commits_present": {},
        "ancestry": {},
        "trees": {},
        "review_documents": {},
        "protected_untracked": {},
        "published_refs": {},
    }
    for label, commit in MILESTONES.items():
        exists = subprocess.run(["git", "cat-file", "-e", commit + "^{commit}"],
                                cwd=ROOT, capture_output=True).returncode == 0
        out["milestone_commits_present"][label] = {"commit": commit, "exists": exists}
        if exists:
            anc = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"],
                                 cwd=ROOT, capture_output=True).returncode == 0
            out["ancestry"][label] = anc
            out["trees"][label] = verify_tree(commit)

    # ten original review documents
    manifest = json.loads((REVIEW / "evidence-manifest.json").read_text())
    docs = []
    for doc in manifest["documents"]:
        p = ROOT / doc["archive_path"]
        digest = sha256_file(p) if p.is_file() else None
        docs.append({"id": doc["id"], "archive_path": doc["archive_path"],
                     "expected_sha256": doc["sha256"], "actual_sha256": digest,
                     "expected_bytes": doc["bytes"],
                     "actual_bytes": p.stat().st_size if p.is_file() else None,
                     "match": digest == doc["sha256"]})
    out["review_documents"] = {"count": len(docs), "all_match": all(d["match"] for d in docs),
                               "documents": docs}

    # protected untracked staging directory
    if PROTECTED.is_dir():
        files = sorted(p for p in PROTECTED.rglob("*") if p.is_file())
        rows = sorted(f"{sha256_file(p)}  {p.relative_to(ROOT)}" for p in files)
        fingerprint = hashlib.sha256("\n".join(rows).encode()).hexdigest()
        tracked = git("ls-files", "--", str(PROTECTED.relative_to(ROOT))).decode().split()
        baseline_match = None
        if BASELINE.is_file():
            baseline = sorted(BASELINE.read_text().splitlines())
            baseline_match = baseline == rows
        out["protected_untracked"] = {
            "directory": str(PROTECTED.relative_to(ROOT)),
            "files": len(files),
            "tracked_paths": len(tracked),
            "fingerprint_sha256": fingerprint,
            "fingerprint_matches_012c_published": fingerprint == PROTECTED_FINGERPRINT_012C,
            "matches_012c_start_baseline_file": baseline_match,
            "baseline_file": str(BASELINE.relative_to(ROOT)) if BASELINE.is_file() else None,
            "rows": rows,
        }
    else:
        out["protected_untracked"] = {"directory": str(PROTECTED.relative_to(ROOT)),
                                      "present": False}

    # published refs
    refs = {
        "refs/heads/main": git("rev-parse", "refs/heads/main").decode().strip(),
        "refs/heads/release/" + TAG: git("rev-parse", "refs/heads/release/" + TAG).decode().strip(),
        "refs/tags/" + TAG: git("rev-parse", "refs/tags/" + TAG).decode().strip(),
        "refs/tags/" + TAG + "^{}": git("rev-parse", "refs/tags/" + TAG + "^{}").decode().strip(),
    }
    out["published_refs"] = {
        "resolved": refs,
        "all_at_published_commit": all(v == PUBLISHED for k, v in refs.items()
                                       if not k.endswith(TAG) or k.endswith("^{}")),
        "tag_object_matches_012c": refs["refs/tags/" + TAG] == TAG_OBJECT,
        "main_is_published": refs["refs/heads/main"] == PUBLISHED,
        "release_branch_is_published": refs["refs/heads/release/" + TAG] == PUBLISHED,
        "peeled_tag_is_published": refs["refs/tags/" + TAG + "^{}"] == PUBLISHED,
    }
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({
        "trees": {k: {"paths_checked": v["paths_checked"], "mismatches": len(v["mismatches"])}
                  for k, v in out["trees"].items()},
        "ancestry": out["ancestry"],
        "review_documents": {"count": out["review_documents"]["count"],
                             "all_match": out["review_documents"]["all_match"]},
        "protected": {k: v for k, v in out["protected_untracked"].items() if k != "rows"},
        "refs": {k: v for k, v in out["published_refs"].items() if k != "resolved"},
    }, indent=1))


if __name__ == "__main__":
    main()
