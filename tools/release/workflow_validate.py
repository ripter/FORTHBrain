#!/usr/bin/env python3
"""Pre-publication validation for tag-triggered GitHub Actions workflows.

Runs inside both release workflows before any Pages upload/deployment or GitHub
Release creation.  Validates the triggering ref and semantic version, checks
that the remote tag resolves to the exact checked-out commit, verifies matching
release-notes documents at that commit, and (for Pages deployment) refuses to
deploy a tag older than the highest semantic version tag already published.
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
from workflow_config import parse_on_block  # noqa: E402


def git(repo: Path, *args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.setdefault("GIT_TERMINAL_PROMPT", "0")
    return subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True,
                          text=True, timeout=timeout)


def parse_remote_tags(output: str) -> tuple[dict, dict]:
    """Return (refs without peeled suffix -> object sha, peeled -> commit sha)."""
    refs: dict[str, str] = {}
    peeled: dict[str, str] = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        sha, ref = line.split("\t", 1)
        if ref.endswith("^{}"):
            peeled[ref[:-3]] = sha
        else:
            refs[ref] = sha
    return refs, peeled


def validate(mode: str, tag: str, ref: str, repo: Path, expected_sha: str | None,
             notes_dir: Path | None = None, ref_type: str | None = None) -> tuple[list[str], dict]:
    errors: list[str] = []
    detail: dict = {"mode": mode, "tag": tag, "ref": ref, "repo": str(repo)}
    try:
        sv = parse_tag(tag)
    except InvalidVersion as exc:
        return [f"invalid release tag: {exc}"], detail
    detail["is_prerelease"] = sv.is_prerelease
    if ref_type is not None and ref_type not in ("", "tag"):
        errors.append(f"workflow ref type must be tag, got {ref_type!r}")
    if ref != f"refs/tags/{tag}":
        errors.append(f"workflow must be triggered by tag ref refs/tags/{tag}, got {ref!r}")

    head = git(repo, "rev-parse", "--verify", "HEAD^{commit}")
    if head.returncode != 0:
        errors.append(f"cannot resolve checked-out HEAD commit: {head.stderr.strip()}")
        candidate = None
    else:
        candidate = head.stdout.strip()
    detail["checked_out_commit"] = candidate
    if expected_sha:
        if expected_sha != candidate:
            errors.append(
                f"checked-out commit {candidate} does not match triggering commit {expected_sha}"
            )
        detail["triggering_commit"] = expected_sha
    if candidate is None:
        return errors, detail

    # Verify the remote tag exists and peels to the exact checked-out commit.
    ls = git(repo, "ls-remote", "--tags", "origin", f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}")
    if ls.returncode != 0:
        errors.append(f"git ls-remote failed: {ls.stderr.strip()[:300]}")
        remote_commit = None
        tag_object = None
    else:
        refs, peeled = parse_remote_tags(ls.stdout)
        tag_ref = f"refs/tags/{tag}"
        tag_object = refs.get(tag_ref)
        remote_commit = peeled.get(tag_ref, tag_object)
        if remote_commit is None:
            errors.append(f"remote tag {tag} does not exist")
        elif remote_commit != candidate:
            errors.append(
                f"remote tag {tag} resolves to {remote_commit}, not checked-out commit {candidate}"
            )
        elif peeled.get(tag_ref) is None:
            # Lightweight tags are allowed for defensive validation only if they
            # resolve directly to the commit; release automation always creates
            # annotated tags before pushing.
            detail["annotated_remote_tag"] = False
        else:
            detail["annotated_remote_tag"] = True
    detail["remote_tag_commit"] = remote_commit
    detail["remote_tag_object"] = tag_object

    # Validate the workflow trigger configuration itself matches this tag.
    wf_rel = {
        "pages": ".github/workflows/deploy-pages.yml",
        "release": ".github/workflows/create-github-release.yml",
    }[mode]
    wf_path = repo / wf_rel
    if not wf_path.is_file():
        errors.append(f"missing workflow file {wf_rel}")
    else:
        parsed = parse_on_block(wf_path.read_text(encoding="utf-8"))
        if "v*" not in parsed["push_tags"] or "push" not in parsed["events"]:
            errors.append(f"{wf_rel} is not configured with a push tag trigger 'v*'")
        if parsed["push_branches"]:
            errors.append(f"{wf_rel} unexpectedly has a branch trigger")

    # Matching release notes must be committed at the tagged commit.
    notes_root = notes_dir if notes_dir is not None else repo
    for rel in (f"docs/releases/{tag}.md", f"docs/releases/github-release-{tag}.md"):
        if git(repo, "cat-file", "-e", f"{candidate}:{rel}").returncode != 0:
            errors.append(f"matching release-notes document missing at candidate commit: {rel}")
            continue
        p = notes_root / rel
        if not p.is_file():
            errors.append(f"matching release-notes document missing from checkout: {rel}")
            continue
        text = p.read_text(encoding="utf-8")
        if not text.strip() or tag not in text:
            errors.append(f"release-notes document {rel} is empty or does not mention {tag}")

    if mode == "pages":
        all_tags = git(repo, "ls-remote", "--tags", "origin")
        if all_tags.returncode != 0:
            errors.append(f"git ls-remote --tags failed: {all_tags.stderr.strip()[:300]}")
        else:
            refs, _ = parse_remote_tags(all_tags.stdout)
            valid = {}
            for refname in refs:
                if not refname.startswith("refs/tags/"):
                    continue
                name = refname[len("refs/tags/"):]
                try:
                    sv2 = parse_tag(name)
                except InvalidVersion:
                    continue
                valid[name] = sv2
            if valid:
                max_key = max(v.precedence_key for v in valid.values())
                leaders = sorted(name for name, v in valid.items() if v.precedence_key == max_key)
                detail["highest_remote_semver_tag"] = leaders[0]
                if leaders != [tag]:
                    errors.append(
                        f"refusing to deploy {tag}: published remote semantic-version tags "
                        f"rank it below or tied with {leaders}"
                    )
            else:
                errors.append("no valid semantic-version tags found on remote")
    detail["validation_errors"] = errors
    return errors, detail


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pages", "release"), required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--ref", default=os.environ.get("GITHUB_REF", ""))
    parser.add_argument("--ref-type", default=os.environ.get("GITHUB_REF_TYPE"))
    parser.add_argument("--repo", default=os.getcwd())
    parser.add_argument("--expected-sha", default=os.environ.get("GITHUB_SHA"))
    parser.add_argument("--notes-dir", default=None)
    parser.add_argument("--require-latest", action="store_true",
                        help="kept for workflow clarity; Pages mode always checks latest tag")
    args = parser.parse_args(argv)
    errors, detail = validate(
        args.mode, args.tag, args.ref, Path(args.repo).resolve(), args.expected_sha,
        Path(args.notes_dir).resolve() if args.notes_dir else None, args.ref_type,
    )
    print(json.dumps({
        "validator": "workflow_validate",
        "all_passed": not errors,
        "errors": errors,
        **detail,
    }, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
