#!/usr/bin/env python3
"""Idempotently create a GitHub Release for an existing version tag.

Uses the preinstalled ``gh`` CLI only (no extra action or secret).  A release
that already exists for the tag is left completely untouched, so repeated
workflow runs cannot create duplicates or rewrite historical releases.
Prerelease semantic versions are created with ``--prerelease``; stable versions
are not.  ``--verify-tag`` prevents GitHub from creating a missing tag.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from semver import InvalidVersion, parse_tag  # noqa: E402


def run_gh(gh_bin: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([gh_bin, *args], capture_output=True, text=True, timeout=120)


def release_exists(gh_bin: str, repo: str | None, tag: str) -> tuple[bool, dict | None, str]:
    cmd = ["release", "view", tag, "--json", "tagName,isPrerelease,isDraft,url"]
    if repo:
        cmd += ["--repo", repo]
    proc = run_gh(gh_bin, *cmd)
    if proc.returncode == 0:
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            return True, data, ""
        return True, None, ""
    return False, None, (proc.stderr or proc.stdout).strip()


def create_release(tag: str, notes_file: str, repo: str | None, gh_bin: str = "gh",
                   title: str | None = None, dry_run: bool = False) -> tuple[int, dict]:
    detail: dict = {"tag": tag, "notes_file": notes_file, "repository": repo}
    try:
        sv = parse_tag(tag)
    except InvalidVersion as exc:
        return 1, {**detail, "error": f"invalid tag: {exc}"}
    detail["is_prerelease"] = sv.is_prerelease
    if not tag.startswith("v"):
        return 1, {**detail, "error": "release tag must start with v"}
    notes_path = Path(notes_file)
    if not notes_path.is_file():
        return 1, {**detail, "error": f"matching release-notes document not found: {notes_file}"}
    text = notes_path.read_text(encoding="utf-8")
    if not text.strip() or tag not in text:
        return 1, {**detail, "error": f"release-notes document {notes_file} is empty or does not mention {tag}"}

    exists, existing, err = release_exists(gh_bin, repo, tag)
    if exists:
        detail["action"] = "unchanged-existing-release"
        detail["existing_release"] = existing or {}
        return 0, detail
    if err and "not found" not in err.lower() and "release not found" not in err.lower():
        # Do not assume a not-found condition on unexpected API/auth failures.
        detail["view_error"] = err[:500]
        # Fall through only to report a clear creation failure; gh create will
        # fail the same way without modifying anything.

    cmd = ["release", "create", tag, "--verify-tag",
           "--title", title or f"FORTHBrain {tag}",
           "--notes-file", notes_file]
    if repo:
        cmd += ["--repo", repo]
    if sv.is_prerelease:
        cmd.append("--prerelease")
    detail["create_command"] = [gh_bin, *cmd]
    if dry_run:
        detail["action"] = "dry-run-create"
        return 0, detail
    proc = run_gh(gh_bin, *cmd)
    if proc.returncode == 0:
        detail["action"] = "created"
        detail["output"] = (proc.stdout or "").strip()[:500]
        return 0, detail

    # Handle a concurrent creation race idempotently: if the release now
    # exists for this tag, treat it as success without modifying it.
    exists_after, existing_after, _ = release_exists(gh_bin, repo, tag)
    if exists_after:
        detail["action"] = "unchanged-existing-release-after-race"
        detail["existing_release"] = existing_after or {}
        return 0, detail
    detail["action"] = "failed"
    detail["error"] = (proc.stderr or proc.stdout or "gh release create failed").strip()[:1000]
    return 1, detail


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--notes-file", required=True)
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--gh", default="gh", help="gh executable (default: gh)")
    parser.add_argument("--title", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    code, detail = create_release(
        args.tag, args.notes_file, args.repo, gh_bin=args.gh,
        title=args.title, dry_run=args.dry_run,
    )
    print(json.dumps({"validator": "github_release", "all_passed": code == 0, **detail}, indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
