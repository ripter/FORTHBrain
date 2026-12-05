"""Read-only SHA-256 verification of the pre-review archive and recovery drafts."""

import hashlib
import json
from pathlib import Path
import subprocess

START = "4366f55c1dcf699717900064795d8c316e49ff58"
BASELINES = {
    "009I.4A": ("07a838c45d89864ffcaf0f9031b5a96a563e9797", 883),
    "009I.4C": ("ca0b0d0fbf93b9a06a2ca1e8235fc86be918841a", 1011),
    "009I.4D": ("79dfd0ae178abe05821c005912a65a324f09a350", 1010),
    "009I.4D.1": ("fee3357ca0063775954ed61b0c6280b2b3edb26f", 1033),
}
DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args])


def archive_tree(commit):
    tree = {}
    for entry in git("ls-tree", "-rz", commit, "--", "experiments").split(b"\0"):
        if entry:
            meta, name = entry.split(b"\t", 1)
            mode, kind, blob = meta.split()
            assert kind == b"blob" and mode in (b"100644", b"100755"), entry
            tree[name.decode()] = blob
    return tree


def blob_hashes(tree):
    hashes = {}
    with subprocess.Popen(
        ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as process:
        for blob in dict.fromkeys(tree.values()):
            process.stdin.write(blob + b"\n")
            process.stdin.flush()
            actual_blob, kind, size = process.stdout.readline().split()
            assert actual_blob == blob and kind == b"blob"
            hashes[blob] = sha(process.stdout.read(int(size)))
            assert process.stdout.read(1) == b"\n"
        process.stdin.close()
        assert process.wait() == 0
    return {name: hashes[blob] for name, blob in tree.items()}


def manifest_hash(hashes):
    return sha("".join(f"{digest}  {name}\n" for name, digest in hashes.items()).encode())


def main():
    start_tree = archive_tree(START)
    expected = blob_hashes(start_tree)
    missing, changed = [], []
    for name, digest in expected.items():
        path = Path(name)
        if not path.is_file():
            missing.append(name)
        elif path.is_symlink() or sha(path.read_bytes()) != digest:
            changed.append(name)

    historical = {}
    for label, (commit, reported) in BASELINES.items():
        tree = archive_tree(commit)
        historical[label] = {
            "start": commit,
            "reported_count": reported,
            "tracked_count": len(tree),
            "sha256_manifest": manifest_hash({name: expected[name] for name in tree}),
            "paths_with_different_blobs_at_review_start": [
                name for name, blob in tree.items() if start_tree.get(name) != blob
            ],
        }

    # The original 4C generator used a filesystem manifest outside Git.
    # The local copy is additional evidence, not required for core verification.
    manifest_path = Path("build/009i4c/start-manifest.json")
    reconciliation = {"original_local_manifest_found": manifest_path.is_file()}
    if manifest_path.is_file():
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        tree = archive_tree(BASELINES["009I.4C"][0])
        files = manifest["experiments"]
        extras = sorted(files.keys() - tree.keys())
        reconciliation.update(
            original_manifest_sha256=sha(raw),
            listed_count=len(files),
            original_tracked_files_covered=len(files.keys() & tree.keys()),
            tracked_hash_mismatches=[
                name for name in tree if files.get(name) != expected[name]
            ],
            ignored_extras={
                name: {
                    "expected_sha256": files[name],
                    "current_sha256": sha(Path(name).read_bytes()) if Path(name).is_file() else None,
                    "ignored": subprocess.run(
                        ["git", "check-ignore", "-q", "--", name], check=False
                    ).returncode == 0,
                }
                for name in extras
            },
            tracked_additions_during_4c=sorted(
                archive_tree(BASELINES["009I.4D"][0]).keys() - tree.keys()
            ),
        )

    untracked = set(git("ls-files", "--others", "--exclude-standard", "-z").decode().split("\0"))
    drafts = {
        name: {
            "expected_sha256": digest,
            "current_sha256": sha(Path(name).read_bytes()) if Path(name).is_file() else None,
            "untracked": name in untracked,
        }
        for name, digest in DRAFTS.items()
    }
    preserved = not (missing or changed or any(
        row["paths_with_different_blobs_at_review_start"] for row in historical.values()
    )) and all(
        row["expected_sha256"] == row["current_sha256"] and row["untracked"]
        for row in drafts.values()
    )
    print(json.dumps({
        "review_start": START,
        "method": "Git-blob SHA-256 compared with working-tree SHA-256; historical manifests use '<hash>  <path>\\n' in Git tree order",
        "historical_archive_count": len(expected),
        "historical_archive_manifest_sha256": manifest_hash(expected),
        "missing": missing,
        "changed": changed,
        "historical_baselines": historical,
        "009i4c_count_reconciliation": reconciliation,
        "recovery_drafts": drafts,
        "byte_for_byte_preserved": preserved,
    }, indent=2))
    return 0 if preserved else 1


if __name__ == "__main__":
    raise SystemExit(main())
