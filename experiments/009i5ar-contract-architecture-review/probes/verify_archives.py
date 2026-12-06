"""Compare raw working-tree bytes with commit blob IDs, without Git filters."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

from run_model import ROOT, START


REVIEW_START = "cb98303283b3ebd68d2effd89e035be385acdd53"
R002_HEAD = "0fc033800f7dcf74cbbf6a8e943dd3211779e384"
R002 = ROOT.parent / ".worktrees/FORTHBrain/r002"
DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs": "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs": "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}


def git(root, *args):
    return subprocess.check_output(
        ["git", "-C", str(root), *args],
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
    )


def compare(root, commit, *pathspec):
    entries = git(root, "ls-tree", "-rz", commit, "--", *pathspec).split(b"\0")
    mismatches = []
    digest = hashlib.sha256()
    files = 0
    for entry in filter(None, entries):
        meta, name = entry.split(b"\t", 1)
        mode, kind, expected = meta.split()
        assert kind == b"blob", entry
        path = root / os.fsdecode(name)
        try:
            content = (
                os.fsencode(os.readlink(path)) if mode == b"120000" else path.read_bytes()
            )
        except OSError:
            mismatches.append(os.fsdecode(name))
            continue
        git_blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        if git_blob != expected.decode():
            mismatches.append(os.fsdecode(name))
        digest.update(name + b"\0" + hashlib.sha256(content).digest())
        files += 1
    return {
        "reference_commit": commit,
        "files_checked": files,
        "ordered_path_and_file_sha256": digest.hexdigest(),
        "mismatches": mismatches,
    }


def main():
    historical = compare(ROOT, START, "experiments")
    reviewed = compare(ROOT, REVIEW_START, "experiments")
    implementation = compare(ROOT, REVIEW_START, "src", "backends", "architectures", "forthbrain.fs")
    research = compare(R002, R002_HEAD)
    research["actual_head"] = git(R002, "rev-parse", "HEAD").decode().strip()
    research["status"] = git(R002, "status", "--porcelain=v1", "--untracked-files=all").decode().splitlines()
    drafts = {
        name: {
            "initial_sha256": expected,
            "observed_sha256": hashlib.sha256((ROOT / name).read_bytes()).hexdigest(),
            "status": git(ROOT, "status", "--porcelain=v1", "--", name).decode().strip(),
        }
        for name, expected in DRAFTS.items()
    }
    preserved = (
        not any(item["mismatches"] for item in (historical, reviewed, implementation, research))
        and research["actual_head"] == R002_HEAD and not research["status"]
        and all(item["observed_sha256"] == item["initial_sha256"]
                and item["status"] == f"?? {name}" for name, item in drafts.items())
        and not git(ROOT, "diff", "--name-only", REVIEW_START, "--", ".", ":(exclude)experiments/009i5ar-contract-architecture-review")
    )
    print(json.dumps({
        "implementation_start_archives": historical,
        "review_start_archives_including_009i5a": reviewed,
        "production_paths": implementation,
        "r002_checkout": research,
        "recovery_drafts": drafts,
        "only_tracked_changes_in_review_archive": preserved,
        "overall_byte_for_byte_preserved": preserved,
    }, indent=2))
    return not preserved


if __name__ == "__main__":
    raise SystemExit(main())
