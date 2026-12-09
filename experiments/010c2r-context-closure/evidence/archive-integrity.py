#!/usr/bin/env python3
"""010C.2.R — archive integrity check.

Verifies that every historical tracked file under experiments/ still matches
its git blob at the starting commit, that the R002 research worktree is
unchanged, that the two protected recovery drafts remain untracked and
byte-identical, and that no assignment-owned processes remain running.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
START = "9034adb6d423b924353e60c30b7811d1bd31f496"
R002 = Path("/Users/<user>/dev/.worktrees/FORTHBrain/r002")
R002_EXPECTED = "0fc033800f7dcf74cbbf6a8e943dd3211779e384"
DRAFTS = {
    "tests/qwen27b-exec-009i2b.fs":
        "14538532d98d0bccbf5ddc957b3b8dfca0fce7b03936aecf410cb96117645005",
    "tests/qwen27b-generate-009i2b.fs":
        "4f91d6a682983a5c56a026b1bdca9576d96b332677395470504cc6a1abe2fde1",
}

spec = importlib.util.spec_from_file_location("bench_pids", ROOT / "tools" / "bench-pids.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


def git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    out: dict = {"starting_commit": START}

    # 1. historical experiments/ blobs
    ls = git("ls-tree", "-r", START, "--", "experiments")
    entries = []
    for line in ls.stdout.splitlines():
        meta, path = line.split("\t", 1)
        _mode, kind, blob = meta.split()
        if kind != "blob":
            continue
        entries.append((path, blob))
    mismatches = []
    missing = []
    for path, blob in entries:
        p = ROOT / path
        if not p.exists():
            missing.append(path)
            continue
        got = subprocess.run(
            ["git", "hash-object", str(p)], cwd=str(ROOT),
            capture_output=True, text=True).stdout.strip()
        if got != blob:
            mismatches.append({"path": path, "expected": blob, "actual": got})
    out["historical_experiments_checked"] = len(entries)
    out["historical_mismatches"] = mismatches
    out["historical_missing"] = missing
    out["all_historical_archives_byte_identical"] = (not mismatches and not missing)

    # 2. R002 worktree
    if R002.exists():
        head = git("rev-parse", "HEAD", cwd=R002).stdout.strip()
        status = git("status", "--porcelain=v1", "-uall", cwd=R002).stdout.strip()
        out["r002_worktree"] = {
            "path": str(R002),
            "head": head,
            "expected_head": R002_EXPECTED,
            "matches_expected_head": head == R002_EXPECTED,
            "clean": status == "",
            "status_output": status[:500],
        }
    else:
        out["r002_worktree"] = {"path": str(R002), "exists": False}

    # 3. protected recovery drafts
    drafts = {}
    tracked = set(git("ls-files", "--", "tests/qwen27b-exec-009i2b.fs",
                      "tests/qwen27b-generate-009i2b.fs").stdout.split())
    for rel, expected in DRAFTS.items():
        p = ROOT / rel
        info = {"exists": p.exists()}
        if p.exists():
            info["sha256"] = sha256(p)
            info["bytes"] = p.stat().st_size
            info["matches_baseline"] = info["sha256"] == expected
        info["untracked"] = rel not in tracked
        drafts[rel] = info
    out["protected_recovery_drafts"] = drafts

    # 4. owned processes
    pid_dir = ROOT / "build" / "tmp" / "010c2r" / "pids"
    records = sorted(p.name for p in pid_dir.glob("*.json")) if pid_dir.exists() else []
    out["owned_pid_files"] = records
    out["owned_pids_remaining"] = len(records)
    out["no_owned_processes_running"] = (
        bp.verify_no_owned(pid_dir) if pid_dir.exists() else True)

    # 5. working tree status
    st = git("status", "--porcelain=v1", "-uall").stdout.strip()
    out["working_tree_status"] = st.splitlines()

    dest = ROOT / "experiments" / "010c2r-context-closure" / "archive-integrity.json"
    dest.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    ok = (out["all_historical_archives_byte_identical"]
          and out["r002_worktree"].get("matches_expected_head", False)
          and out["r002_worktree"].get("clean", False)
          and all(d.get("matches_baseline") and d.get("untracked")
                  for d in drafts.values())
          and out["no_owned_processes_running"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
