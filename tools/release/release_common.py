#!/usr/bin/env python3
"""Shared stdlib-only helpers for FORTHBrain release tooling."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY_REL = "tools/release/release-policy.json"


def load_policy(root: Path) -> dict:
    path = root / POLICY_REL
    if not path.is_file():
        raise FileNotFoundError(f"missing release policy: {POLICY_REL}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != "1.0.0":
        raise ValueError(f"unsupported release policy schema: {data.get('schema_version')!r}")
    return data


def git(root: Path, *args: str, timeout: int = 120,
        check: bool = False) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    proc = subprocess.run(["git", *args], cwd=root, env=env, capture_output=True,
                          text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {(proc.stderr or proc.stdout).strip()}")
    return proc


def git_out(root: Path, *args: str, timeout: int = 120) -> str:
    proc = git(root, *args, timeout=timeout, check=True)
    return proc.stdout.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def protected_untracked_detail(root: Path, policy: dict) -> dict:
    """Inspect explicitly documented pre-existing untracked material.

    Returns a mapping by configured path with fingerprint, file rows, tracked
    status, and whether the configured expectation matched.
    """
    entries = {}
    for spec in policy.get("protected_untracked", []) or []:
        rel = spec["path"]
        base = root / rel
        files = sorted(p for p in base.rglob("*") if p.is_file()) if base.is_dir() else []
        rows = sorted(
            f"{sha256_file(p)}  {p.relative_to(root).as_posix()}" for p in files
        )
        fingerprint = sha256_bytes("\n".join(rows).encode("utf-8"))
        tracked_raw = git(root, "ls-files", "-z", "--", rel).stdout
        tracked = [p for p in tracked_raw.split("\0") if p]
        expected_files = spec.get("expected_files")
        expected_fp = spec.get("sha256_fingerprint")
        entries[rel] = {
            "path": rel,
            "exists": base.exists(),
            "files": len(files),
            "fingerprint_sha256": fingerprint,
            "expected_files": expected_files,
            "expected_fingerprint_sha256": expected_fp,
            "fingerprint_matches": expected_fp == fingerprint if expected_fp else None,
            "file_count_matches": (len(files) == expected_files) if expected_files is not None else None,
            "tracked_paths": len(tracked),
            "note": spec.get("note", ""),
            "rows": rows,
        }
    return entries


def path_list_from_policy(policy: dict, key: str) -> list[str]:
    return list(policy.get(key, []) or [])


def resolve_gh() -> str:
    return os.environ.get("FORTHBRAIN_RELEASE_GH", "gh")
