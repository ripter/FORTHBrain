"""Verify historical worktree bytes against the start tree without trusting the index."""
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess

START = "b661e97204ec6fcd0fd4b25917cc95a8d9e5f4b4"
RELEASE = "00cc7b73dc85ee37de948a1273708928ffdbb232"
TAG = "v0.1.0-alpha.1"
REVIEW = Path("experiments/012a-adversarial-public-review")


def git(*args):
    return subprocess.check_output(["git", *args])


def verify():
    tree = git("ls-tree", "-rz", START, "--", "experiments")
    count = 0
    for row in tree.split(b"\0"):
        if not row:
            continue
        meta, name = row.split(b"\t", 1)
        mode, kind, oid = meta.split()
        path = Path(os.fsdecode(name))
        data = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        actual = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode()
        bits = path.lstat().st_mode
        actual_mode = (b"120000" if stat.S_ISLNK(bits) else
                       b"100755" if bits & stat.S_IXUSR else b"100644")
        if kind != b"blob" or actual != oid or mode != actual_mode:
            raise ValueError(f"historical blob differs: {path}")
        count += 1
    documents = json.loads((REVIEW / "evidence-manifest.json").read_text())["documents"]
    for doc in documents:
        data = Path(doc["archive_path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == doc["sha256"]
    tag = git("rev-parse", "refs/tags/" + TAG).decode().strip()
    assert tag == "24609968c5a12da944995e32b018a2608746b084"
    for ref in ("refs/heads/main", "refs/heads/release/" + TAG, f"refs/tags/{TAG}^{{}}"):
        assert git("rev-parse", ref).decode().strip() == RELEASE
    protected = str(REVIEW) + ":"
    assert not git("ls-files", "--", protected)
    result = dict(start=START, historical_tracked_blobs=count,
                  historical_tree_manifest_sha256=hashlib.sha256(tree).hexdigest(),
                  original_review_documents_verified_sha256=len(documents),
                  tag_object=tag, main_release_and_peeled_tag=RELEASE)
    local = Path("build/tmp/012c/colon.sha")
    if Path(protected).exists() or local.is_file():
        files = sorted(p for p in Path(protected).rglob("*") if p.is_file())
        now = sorted(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}" for p in files)
        if local.is_file():
            assert sorted(local.read_text().splitlines()) == now
        fingerprint = hashlib.sha256("\n".join(now).encode()).hexdigest()
        assert fingerprint == "e9405ad17a48192cb8a941f8e01d4e82717e5c74972b13b8e6852136bc224128"
        result["protected_untracked_files_unchanged"] = len(files)
        result["protected_manifest_sha256"] = fingerprint
    else:
        result["protected_directory"] = "absent from this checkout; local bytes not verified"
    return result


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
