#!/usr/bin/env python3
"""FORTHBrain tag-based release driver.

Subcommands:
  check   Non-publishing preflight for ``make release-check VERSION=...``.
  release Repeat all preflight checks, then fast-forward local main, create an
          annotated version tag at the exact validated candidate, and atomically
          push main plus the new tag to the verified public remote.
  status  Optional read-only release status probe (``make release-status``).

No force-push, rebase, blanket staging, tag replacement, or branch/tag deletion
is ever performed.  A failed preflight cannot create/push refs or deploy.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_common import (  # noqa: E402
    load_policy,
    protected_untracked_detail,
    resolve_gh,
    git,
    git_out,
)
from semver import InvalidVersion, compare, parse_tag  # noqa: E402
from workflow_config import check_workflow_configuration, workflow_detail  # noqa: E402

FULL_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
PERSONAL_EMAIL_RE = re.compile(r"@(?:gmail\.com|proton\.me)$", re.I)


class Preflight:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.checks: list[dict] = []
        self.info: dict[str, Any] = {}

    def check(self, name: str, ok: bool, detail: Any = None, error: str | None = None) -> None:
        self.checks.append({"name": name, "status": "pass" if ok else "fail",
                            "detail": detail})
        if not ok:
            self.errors.append(f"{name}: {error or name + ' failed'}")


def parse_remote_refs(output: str) -> dict[str, str]:
    refs = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        sha, ref = line.split("\t", 1)
        refs[ref] = sha
    return refs


def remote_tag_commit(refs: dict[str, str], name: str) -> str | None:
    return refs.get(f"refs/tags/{name}^{{}}") or refs.get(f"refs/tags/{name}")


def list_local_tags(root: Path) -> list[str]:
    proc = git(root, "tag", "-l")
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def run_preflight(root: Path, version: str, require_clean_for_publish: bool = True) -> Preflight:
    p = Preflight()
    if not version or not version.strip():
        p.check("version_provided", False, error="VERSION was not provided; use VERSION=vX.Y.Z[-prerelease]")
        return p
    if version != version.strip():
        p.check("version_valid", False, error="VERSION must not contain surrounding whitespace")
        return p
    try:
        sv = parse_tag(version)
    except InvalidVersion as exc:
        p.check("version_valid", False, error=str(exc))
        return p
    p.check("version_valid", True, {"version": version, "is_prerelease": sv.is_prerelease})

    try:
        policy = load_policy(root)
    except Exception as exc:  # noqa: BLE001
        p.check("release_policy", False, error=f"cannot load release policy: {exc}")
        return p
    p.check("release_policy", True, {"policy": "tools/release/release-policy.json"})
    p.info["policy"] = policy

    # Candidate selection: current checked-out branch HEAD, never auto-selected.
    head_proc = git(root, "rev-parse", "--verify", "HEAD^{commit}")
    if head_proc.returncode != 0 or not FULL_COMMIT_RE.fullmatch(head_proc.stdout.strip()):
        p.check("candidate_commit", False, error="cannot resolve an unambiguous HEAD commit")
        return p
    candidate = head_proc.stdout.strip()
    p.info["candidate"] = candidate
    branch_proc = git(root, "symbolic-ref", "--quiet", "--short", "HEAD")
    branch = branch_proc.stdout.strip() if branch_proc.returncode == 0 else None
    p.info["branch"] = branch
    if not branch:
        p.check("candidate_branch", False,
                error="HEAD is detached; check out an eligible branch (main, development/*, or release/*)")
    else:
        patterns = policy.get("candidate_branch_patterns", [])
        eligible = any(fnmatch.fnmatchcase(branch, pat) for pat in patterns)
        p.check(
            "candidate_branch", eligible,
            {"branch": branch, "patterns": patterns},
            error=f"branch {branch!r} is not an eligible release candidate branch "
                  f"(expected {patterns}); research/* and other branches are not publishable",
        )
        if eligible:
            tip = git(root, "rev-parse", "--verify", f"refs/heads/{branch}")
            if tip.returncode != 0 or tip.stdout.strip() != candidate:
                p.check("candidate_commit", False, error="branch tip does not match HEAD commit")

    # Privacy-compliant Git author/committer identity.
    author = policy.get("author", {})
    cfg_name = git(root, "config", "--get", "user.name").stdout.strip()
    cfg_email = git(root, "config", "--get", "user.email").stdout.strip()
    identity_errors = []
    if author.get("name") and cfg_name != author["name"]:
        identity_errors.append(f"git user.name {cfg_name!r} != required {author['name']!r}")
    if author.get("email") and cfg_email != author["email"]:
        identity_errors.append(f"git user.email {cfg_email!r} != required {author['email']!r}")
    tip_meta = git(root, "show", "-s", "--format=%an%x00%ae%x00%cn%x00%ce", candidate)
    if tip_meta.returncode == 0:
        parts = tip_meta.stdout.strip().split("\x00")
        if len(parts) == 4:
            for label, email in (("candidate author email", parts[1]),
                                 ("candidate committer email", parts[3])):
                if PERSONAL_EMAIL_RE.search(email):
                    identity_errors.append(f"{label} uses personal email domain: {email}")
            p.info["candidate_identity"] = {"author_name": parts[0], "author_email": parts[1],
                                            "committer_name": parts[2], "committer_email": parts[3]}
    else:
        identity_errors.append("cannot inspect candidate commit identity")
    p.check("git_author_identity", not identity_errors,
            {"user_name": cfg_name, "user_email": cfg_email}, error="; ".join(identity_errors))

    # Remote identity and current references.
    remote = policy.get("remote", "origin")
    p.info["remote"] = remote
    expected_urls = policy.get("expected_remote_urls", [])
    fetch_urls_proc = git(root, "remote", "get-url", "--all", remote)
    push_urls_proc = git(root, "remote", "get-url", "--push", "--all", remote)
    fetch_urls = [u.strip() for u in fetch_urls_proc.stdout.splitlines() if u.strip()]
    push_urls = [u.strip() for u in push_urls_proc.stdout.splitlines() if u.strip()]
    remote_errors = []
    if fetch_urls_proc.returncode != 0 or not fetch_urls:
        remote_errors.append(f"remote {remote!r} fetch URL missing")
    if push_urls_proc.returncode != 0 or not push_urls:
        remote_errors.append(f"remote {remote!r} push URL missing")
    for label, urls in (("fetch", fetch_urls), ("push", push_urls)):
        for url in urls:
            if url not in expected_urls:
                remote_errors.append(
                    f"unexpected {label} URL for remote {remote!r}: {url!r}; expected one of {expected_urls}"
                )
    p.info["remote_urls"] = {"fetch": fetch_urls, "push": push_urls}
    p.check("remote_url", not remote_errors, p.info["remote_urls"], error="; ".join(remote_errors))
    if remote_errors:
        return p

    # Fetch remote branch references only (never creates local tags).
    fetch_proc = git(
        root, "fetch", "--prune", "--no-tags", remote,
        f"+refs/heads/*:refs/remotes/{remote}/*", timeout=120,
    )
    if fetch_proc.returncode != 0:
        p.check("remote_fetch", False,
                error=f"could not refresh remote references: {(fetch_proc.stderr or fetch_proc.stdout).strip()[:500]}")
        return p
    p.check("remote_fetch", True, {"remote": remote, "tags_fetched": False})

    ls_proc = git(root, "ls-remote", remote, timeout=120)
    if ls_proc.returncode != 0:
        p.check("remote_refs", False,
                error=f"git ls-remote failed: {(ls_proc.stderr or ls_proc.stdout).strip()[:500]}")
        return p
    remote_refs = parse_remote_refs(ls_proc.stdout)
    p.info["remote_refs_count"] = len(remote_refs)

    # No staged or unstaged tracked modifications.
    status_proc = git(root, "status", "--porcelain=v1", "--untracked-files=no")
    dirty_lines = [ln for ln in status_proc.stdout.splitlines() if ln.strip()]
    p.check("no_tracked_or_staged_changes", not dirty_lines,
            {"status": dirty_lines}, error=f"tracked/staged working-tree changes: {dirty_lines}")

    # Untracked material: documented protected artifact preserved; everything else blocks.
    untracked_raw = git(root, "ls-files", "--others", "--exclude-standard", "-z").stdout
    untracked = sorted(x for x in untracked_raw.split("\0") if x)
    protected = protected_untracked_detail(root, policy)
    protected_paths = list(protected.keys())
    protected_issues = []
    for rel, entry in protected.items():
        if entry["tracked_paths"]:
            protected_issues.append(f"protected material has tracked paths: {rel}")
        if entry["expected_fingerprint_sha256"]:
            if not entry["exists"]:
                protected_issues.append(f"protected material missing: {rel}")
            elif not entry["fingerprint_matches"]:
                protected_issues.append(f"protected material fingerprint changed: {rel}")
            if entry["expected_files"] is not None and not entry["file_count_matches"]:
                protected_issues.append(f"protected material file count changed: {rel}")
    protected_untracked = [
        rel for rel in untracked
        if any(rel == pth or rel.startswith(pth.rstrip("/") + "/") for pth in protected_paths)
    ]
    unexpected_untracked = [
        rel for rel in untracked
        if not any(rel == pth or rel.startswith(pth.rstrip("/") + "/") for pth in protected_paths)
    ]
    p.info["protected_untracked"] = {
        k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in protected.items()
    }
    p.info["protected_untracked_files"] = protected_untracked
    p.info["unexpected_untracked"] = unexpected_untracked
    p.check("protected_untracked", not protected_issues,
            {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in protected.items()},
            error="; ".join(protected_issues))
    p.check("no_unexpected_untracked", not unexpected_untracked,
            {"unexpected": unexpected_untracked},
            error=f"unexpected untracked material blocks publication: {unexpected_untracked}")

    # Tag absence (local and remote) and published-tag integrity/precedence.
    local_tags = list_local_tags(root)
    local_tag_set = set(local_tags)
    remote_tags = sorted({
        ref[len("refs/tags/"):] for ref in remote_refs
        if ref.startswith("refs/tags/") and not ref.endswith("^{}")
    })
    local_has = version in local_tag_set
    remote_has = version in remote_tags
    p.check("tag_not_local", not local_has,
            error=f"version tag already exists locally: {version}")
    p.check("tag_not_remote", not remote_has,
            error=f"version tag already exists on remote {remote}: {version}")
    existing_tags = sorted(set(local_tags) | set(remote_tags))
    semver_existing = {}
    invalid_existing = []
    for tag in existing_tags:
        try:
            semver_existing[tag] = parse_tag(tag)
        except InvalidVersion:
            invalid_existing.append(tag)
    p.info["existing_semver_tags"] = sorted(
        semver_existing, key=lambda t: semver_existing[t].precedence_key
    )
    if invalid_existing:
        p.warnings.append(f"non-semver tags ignored for precedence: {invalid_existing}")

    # If the same published tag exists locally and remotely, it must not have moved.
    tag_mismatches = []
    for tag in sorted(set(local_tags) & set(remote_tags)):
        local_commit = git(root, "rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}").stdout.strip()
        r_commit = remote_tag_commit(remote_refs, tag)
        if local_commit and r_commit and local_commit != r_commit:
            tag_mismatches.append({"tag": tag, "local": local_commit, "remote": r_commit})
        if not r_commit:
            tag_mismatches.append({"tag": tag, "local": local_commit, "remote": None})
    p.check("existing_tags_consistent", not tag_mismatches, {"mismatches": tag_mismatches},
            error=f"existing tags differ between local and remote: {tag_mismatches}")

    precedence_errors = []
    for tag, other in semver_existing.items():
        cmp = compare(sv, other)
        if cmp <= 0:
            precedence_errors.append(
                f"requested {version} does not have higher SemVer precedence than existing {tag}"
            )
    p.info["highest_existing_tag"] = max(
        semver_existing, key=lambda t: semver_existing[t].precedence_key
    ) if semver_existing else None
    p.check("version_precedence", not precedence_errors,
            {"requested": version, "highest_existing": p.info["highest_existing_tag"]},
            error="; ".join(precedence_errors))

    # Latest published remote semver tag must be an ancestor of the candidate.
    remote_semver = {t: parse_tag(t) for t in remote_tags if t in semver_existing}
    latest_remote_tag = max(
        remote_semver, key=lambda t: remote_semver[t].precedence_key
    ) if remote_semver else None
    p.info["latest_remote_tag"] = latest_remote_tag
    if latest_remote_tag:
        latest_commit = remote_tag_commit(remote_refs, latest_remote_tag)
        p.info["latest_remote_tag_commit"] = latest_commit
        anc = (latest_commit is not None
               and git(root, "merge-base", "--is-ancestor", latest_commit, candidate).returncode == 0)
        p.check("descends_from_latest_published_tag", anc,
                {"tag": latest_remote_tag, "commit": latest_commit},
                error=f"candidate {candidate} does not descend from latest published tag "
                      f"{latest_remote_tag} ({latest_commit})")
    else:
        p.check("descends_from_latest_published_tag", True,
                {"latest_remote_tag": None, "note": "no existing remote semantic-version tags"})

    # Local and remote main must both fast-forward to the candidate.
    local_main_proc = git(root, "rev-parse", "--verify", "refs/heads/main")
    local_main = local_main_proc.stdout.strip() if local_main_proc.returncode == 0 else None
    p.info["local_main"] = local_main
    remote_main = remote_refs.get("refs/heads/main")
    p.info["remote_main"] = remote_main
    tracking_proc = git(root, "rev-parse", "--verify", f"refs/remotes/{remote}/main")
    tracking_main = tracking_proc.stdout.strip() if tracking_proc.returncode == 0 else None
    p.info["tracking_main"] = tracking_main
    main_errors = []
    if not local_main:
        main_errors.append("local main ref missing")
    elif git(root, "merge-base", "--is-ancestor", local_main, candidate).returncode != 0:
        main_errors.append(f"local main {local_main} is not an ancestor of candidate {candidate} "
                           "(divergent main; fast-forward impossible)")
    if not remote_main:
        main_errors.append(f"remote {remote}/main ref missing")
    elif git(root, "merge-base", "--is-ancestor", remote_main, candidate).returncode != 0:
        main_errors.append(f"remote main {remote_main} is not an ancestor of candidate {candidate} "
                           "(divergent remote main; fast-forward impossible)")
    if remote_main and tracking_main != remote_main:
        main_errors.append(
            f"remote-tracking main {tracking_main} does not match fetched remote main {remote_main}"
        )
    p.check("main_fast_forward", not main_errors,
            {"local_main": local_main, "remote_main": remote_main, "candidate": candidate},
            error="; ".join(main_errors))

    # Immutable published refs must remain intact locally and remotely.
    immutable_errors = []
    for ref, expected in (policy.get("immutable_refs") or {}).items():
        local_proc = git(root, "rev-parse", "--verify", ref)
        local_val = local_proc.stdout.strip() if local_proc.returncode == 0 else None
        if local_val != expected:
            immutable_errors.append(f"local immutable ref {ref} actual={local_val} expected={expected}")
        if ref in remote_refs:
            if remote_refs[ref] != expected:
                immutable_errors.append(
                    f"remote immutable ref {ref} actual={remote_refs[ref]} expected={expected}"
                )
        elif ref.startswith(("refs/heads/", "refs/tags/")):
            immutable_errors.append(f"remote immutable ref missing: {ref}")
    p.check("immutable_published_refs", not immutable_errors,
            {"refs": policy.get("immutable_refs", {})}, error="; ".join(immutable_errors))

    # Matching release materials must exist and be committed at the candidate.
    notes_cfg = policy["release_notes"]
    required_materials = [
        notes_cfg["full"].format(version=version),
        notes_cfg["github"].format(version=version),
        notes_cfg["evidence"].format(version=version),
    ]
    material_errors = []
    for rel in required_materials:
        if git(root, "cat-file", "-e", f"{candidate}:{rel}").returncode != 0:
            material_errors.append(f"missing committed release material: {rel}")
        pth = root / rel
        if not pth.is_file():
            material_errors.append(f"missing working-tree release material: {rel}")
            continue
        text = pth.read_text(encoding="utf-8")
        if not text.strip():
            material_errors.append(f"empty release material: {rel}")
        elif rel in required_materials[:2] and version not in text:
            material_errors.append(f"release notes do not mention {version}: {rel}")
    ev_path = root / required_materials[2]
    if ev_path.is_file():
        try:
            manifest = json.loads(ev_path.read_text(encoding="utf-8"))
            if manifest.get("version") != version:
                material_errors.append(
                    f"evidence manifest version {manifest.get('version')!r} != {version!r}"
                )
        except Exception as exc:  # noqa: BLE001
            material_errors.append(f"invalid evidence manifest JSON: {exc}")
    p.check("release_materials", not material_errors,
            {"materials": required_materials}, error="; ".join(material_errors))
    p.info["release_materials"] = required_materials

    # Tag-triggered deployment/release workflow configuration for this tag.
    wf_errors = check_workflow_configuration(root, version, policy)
    p.check("workflow_configuration", not wf_errors,
            workflow_detail(root, policy), error="; ".join(wf_errors))

    # Required publication validators (established site/publication validators).
    validator_results = []
    validator_errors = []
    for spec in policy.get("validators", []):
        name = spec.get("name", "validator")
        cmd = [
            part.format(version=version, candidate=candidate)
            for part in spec.get("command", [])
        ]
        if not cmd:
            validator_errors.append(f"validator {name} has empty command")
            continue
        try:
            proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=300)
            ok = proc.returncode == 0
            tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
            summary = ""
            if not ok:
                summary = (proc.stderr or "").strip()
                try:
                    decoder = json.JSONDecoder()
                    stdout = proc.stdout.strip()
                    idx = stdout.find("{")
                    if idx >= 0:
                        data, _ = decoder.raw_decode(stdout[idx:])
                        if isinstance(data, dict):
                            if data.get("errors"):
                                summary = "; ".join(str(e) for e in data["errors"])
                            elif data.get("error"):
                                summary = str(data["error"])
                except Exception:  # noqa: BLE001
                    summary = summary or tail
            validator_results.append({"name": name, "command": cmd, "status": "pass" if ok else "fail",
                                      "output_tail": tail if not ok else ""})
            if not ok:
                validator_errors.append(f"validator {name} failed (exit {proc.returncode}): {summary[:1200]}")
        except Exception as exc:  # noqa: BLE001
            validator_results.append({"name": name, "command": cmd, "status": "fail",
                                      "output_tail": str(exc)})
            validator_errors.append(f"validator {name} could not run: {exc}")
    p.info["validators"] = validator_results
    p.check("publication_validators", not validator_errors,
            {"validators": validator_results}, error="; ".join(validator_errors))

    p.info["intended_operations"] = [
        f"Fast-forward local main {local_main or '<missing>'} -> {candidate}",
        f"Create annotated tag {version} at {candidate}",
        f"Atomically push main and tag {version} to {remote} ({', '.join(fetch_urls)})",
        "Tag push asynchronously triggers GitHub Pages deployment and GitHub Release creation (both must subsequently succeed)",
    ]
    return p


def print_preflight(p: Preflight, version: str, publishing: bool) -> None:
    mode = "release publication" if publishing else "release preflight (non-publishing)"
    print(f"FORTHBrain {mode}: {'PASS' if not p.errors else 'FAIL'}")
    info = p.info
    if info.get("candidate"):
        print(f"  Candidate commit: {info['candidate']} on {info.get('branch') or '<detached>'}")
    if info.get("local_main"):
        print(f"  Current local main: {info['local_main']}")
    if info.get("remote_main"):
        print(f"  Current remote main: {info['remote_main']}")
    print(f"  Proposed version: {version}")
    if info.get("latest_remote_tag"):
        print(f"  Latest published tag: {info['latest_remote_tag']} -> {info.get('latest_remote_tag_commit')}")
    if info.get("highest_existing_tag"):
        print(f"  Highest existing semantic tag: {info['highest_existing_tag']}")
    if info.get("protected_untracked_files"):
        print(f"  Protected untracked material (preserved, not included): "
              f"{len(info['protected_untracked_files'])} file(s)")
    if info.get("validators"):
        for v in info["validators"]:
            print(f"  Validator [{v['status'].upper()}]: {v['name']}")
    if info.get("intended_operations"):
        print("  Intended publication operations:" if not publishing else "  Publication operations:")
        for i, op in enumerate(info["intended_operations"], 1):
            print(f"    {i}. {op}")
    for w in p.warnings:
        print(f"  Warning: {w}")
    if p.errors:
        print("  Errors:")
        for e in p.errors:
            print(f"    - {e}")
    if not publishing:
        print("  No tags, merges, pushes, publications, or deployments were performed.")


def cmd_check(root: Path, version: str) -> int:
    if not version or not version.strip():
        print("FORTHBrain release preflight (non-publishing): FAIL")
        print("  Errors:\n    - VERSION was not provided; use VERSION=vX.Y.Z[-prerelease]")
        print("  No tags, merges, pushes, publications, or deployments were performed.")
        return 2
    p = run_preflight(root, version)
    print_preflight(p, version, publishing=False)
    return 0 if not p.errors else 1


def _recovery_text(root: Path, remote: str, version: str, candidate: str, detail: str) -> str:
    return (
        "ERROR: atomic push failed — publication did NOT succeed.\n"
        f"Detail: {detail}\n"
        f"The local annotated tag {version} and local main at {candidate} were retained "
        "(not deleted or replaced).\n"
        "Inspect the remote before any retry:\n"
        f"  git ls-remote {remote} refs/heads/main refs/tags/{version} 'refs/tags/{version}^{{}}'\n"
        "Do NOT force-push; do not delete or recreate the local tag.\n"
        "If remote main is still an ancestor of (or equal to) the candidate and the remote "
        f"tag {version} does not exist, recover by repeating only the atomic push:\n"
        f"  git push --atomic {remote} refs/heads/main:refs/heads/main "
        f"refs/tags/{version}:refs/tags/{version}\n"
        "If remote refs differ, stop and reconcile manually; never move or rewrite published tags."
    )


def cmd_release(root: Path, version: str) -> int:
    if not version or not version.strip():
        print("FORTHBrain release publication: FAIL")
        print("  Errors:\n    - VERSION was not provided; use VERSION=vX.Y.Z[-prerelease]")
        print("  No tags, merges, pushes, publications, or deployments were performed.")
        return 2
    # All preflight checks are repeated immediately before publishing.
    p = run_preflight(root, version)
    print_preflight(p, version, publishing=True)
    if p.errors:
        print("  Aborted before any local or remote modification.")
        print("  Publication did NOT occur; no tag, main update, or push was performed.")
        return 1
    info = p.info
    policy = info["policy"]
    candidate = info["candidate"]
    remote = info["remote"]
    local_main = info["local_main"]
    version_tag = version

    # Re-guard candidate/branch/tag immediately before mutation.
    head = git(root, "rev-parse", "--verify", "HEAD^{commit}").stdout.strip()
    if head != candidate:
        print(f"ERROR: HEAD changed from validated candidate {candidate} to {head}; aborting without changes.")
        return 1
    if git(root, "rev-parse", "-q", "--verify", f"refs/tags/{version_tag}").returncode == 0:
        print(f"ERROR: local tag {version_tag} appeared after preflight; aborting without changes.")
        return 1

    # 1. Capture exact validated candidate commit (already captured).
    # 2. Fast-forward local main to that candidate (compare-and-swap, never force).
    main_proc = git(root, "rev-parse", "--verify", "refs/heads/main")
    current_main = main_proc.stdout.strip() if main_proc.returncode == 0 else None
    if current_main != candidate:
        upd = git(root, "update-ref", "refs/heads/main", candidate, current_main)
        if upd.returncode != 0:
            print("ERROR: failed to fast-forward local main; no tag was created and nothing was pushed.")
            print((upd.stderr or upd.stdout).strip())
            return 1
        new_main = git(root, "rev-parse", "--verify", "refs/heads/main").stdout.strip()
        if new_main != candidate:
            print("ERROR: local main verification failed after fast-forward; no tag created/pushed.")
            return 1
        print(f"Local main fast-forwarded: {current_main} -> {new_main}")

    # 3. Create annotated version tag at the exact candidate commit.
    tag_proc = git(root, "tag", "-a", version_tag, "-m", f"FORTHBrain {version_tag}", candidate)
    if tag_proc.returncode != 0:
        print("ERROR: failed to create annotated tag; nothing was pushed.")
        print((tag_proc.stderr or tag_proc.stdout).strip())
        print(f"Local main remains at {candidate}; local tag {version_tag} was not created.")
        return 1

    # 4. Verify main and peeled tag resolve to the intended candidate.
    main_after = git(root, "rev-parse", "--verify", "refs/heads/main").stdout.strip()
    tag_type = git(root, "cat-file", "-t", f"refs/tags/{version_tag}").stdout.strip()
    tag_peeled = git(root, "rev-parse", "--verify", f"refs/tags/{version_tag}^{{commit}}").stdout.strip()
    if main_after != candidate or tag_type != "tag" or tag_peeled != candidate:
        print("ERROR: post-tag verification failed (main/tag/annotated object mismatch); nothing was pushed.")
        print(f"main={main_after} tag_type={tag_type} tag_peeled={tag_peeled} candidate={candidate}")
        print(f"The local tag {version_tag} was left in place; inspect before any manual action.")
        return 1
    print(f"Annotated tag created: {version_tag} -> {candidate} (tag object "
          f"{git_out(root, 'rev-parse', 'refs/tags/' + version_tag)})")

    # 5. Atomically push main and the new version tag to the verified remote.
    push_proc = git(
        root, "push", "--atomic", remote,
        "refs/heads/main:refs/heads/main",
        f"refs/tags/{version_tag}:refs/tags/{version_tag}", timeout=120,
    )
    if push_proc.returncode != 0:
        detail = (push_proc.stderr or push_proc.stdout or "").strip()
        print(_recovery_text(root, remote, version_tag, candidate, detail))
        return 1

    # Post-push remote verification.
    ls = git(root, "ls-remote", remote, "refs/heads/main", f"refs/tags/{version_tag}",
             f"refs/tags/{version_tag}^{{}}", timeout=120)
    refs = parse_remote_refs(ls.stdout) if ls.returncode == 0 else {}
    local_tag_obj = git(root, "rev-parse", f"refs/tags/{version_tag}").stdout.strip()
    remote_main = refs.get("refs/heads/main")
    remote_tag_obj = refs.get(f"refs/tags/{version_tag}")
    remote_tag_peeled = refs.get(f"refs/tags/{version_tag}^{{}}")
    if remote_main != candidate or remote_tag_obj != local_tag_obj or remote_tag_peeled != candidate:
        print("WARNING: push command returned success but post-push remote verification did not match.")
        print(f"  remote main={remote_main} remote tag={remote_tag_obj} peeled={remote_tag_peeled}")
        print(f"  expected main/peeled={candidate}, local tag object={local_tag_obj}")
        print("  Do NOT claim deployment succeeded; inspect remote refs and Actions runs.")
        return 1

    github_url = policy.get("github_url", f"https://github.com/{policy.get('repository')}")
    site_url = policy.get("site_url", "https://forthbrain.org/")
    print("FORTHBrain publication succeeded (references pushed atomically).")
    print(f"  Published tag: {version_tag} -> {candidate}")
    print(f"  Published main: {candidate}")
    print(f"  GitHub Actions: {github_url}/actions")
    print(f"  GitHub Releases: {github_url}/releases/tag/{version_tag}")
    print(f"  Public website: {site_url}")
    print("  Hosted deployment (GitHub Pages) and GitHub Release creation run asynchronously;")
    print("  they are NOT yet confirmed. Check the workflow runs and website; both must subsequently succeed.")
    print(f"  Read-only status check: make release-status VERSION={version_tag}")
    return 0


def _run_gh_json(gh: str, args: list[str]) -> tuple[dict | list | None, str]:
    try:
        proc = subprocess.run([gh, *args], capture_output=True, text=True, timeout=60)
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)
    if proc.returncode != 0:
        return None, (proc.stderr or proc.stdout).strip()[:500]
    try:
        return json.loads(proc.stdout), ""
    except Exception as exc:  # noqa: BLE001
        return None, f"invalid JSON: {exc}"


def cmd_status(root: Path, version: str, offline: bool = False) -> int:
    try:
        parse_tag(version)
    except InvalidVersion as exc:
        print(f"invalid version: {exc}", file=sys.stderr)
        return 2
    try:
        policy = load_policy(root)
    except Exception as exc:  # noqa: BLE001
        print(f"cannot load release policy: {exc}", file=sys.stderr)
        return 2
    remote = policy.get("remote", "origin")
    local_tag = git(root, "rev-parse", "-q", "--verify", f"refs/tags/{version}").stdout.strip()
    local_peeled = git(root, "rev-parse", "-q", "--verify", f"refs/tags/{version}^{{commit}}").stdout.strip()
    ls = git(root, "ls-remote", remote, f"refs/tags/{version}", f"refs/tags/{version}^{{}}", timeout=120)
    refs = parse_remote_refs(ls.stdout) if ls.returncode == 0 else {}
    remote_tag = refs.get(f"refs/tags/{version}")
    remote_peeled = refs.get(f"refs/tags/{version}^{{}}") or remote_tag
    report: dict[str, Any] = {
        "version": version,
        "local": {"tag_object": local_tag or None, "commit": local_peeled or None},
        "remote": {"tag_object": remote_tag or None, "commit": remote_peeled or None},
        "tag_identity_matches": bool(local_peeled and remote_peeled
                                    and local_peeled == remote_peeled
                                    and (not local_tag or not remote_tag or local_tag == remote_tag)),
    }
    problems = []
    if not local_peeled or not remote_peeled:
        problems.append("local and/or remote tag is not present")
    elif not report["tag_identity_matches"]:
        problems.append("local and remote tag identity does not match")

    if offline:
        report["github"] = {"skipped": "offline"}
        report["website"] = {"skipped": "offline"}
    else:
        gh = resolve_gh()
        repo = policy.get("repository")
        rel_data, rel_err = _run_gh_json(
            gh, ["release", "view", version, "--repo", repo,
                 "--json", "tagName,isPrerelease,isDraft,url"]
        )
        report["github_release"] = rel_data if rel_data is not None else {"error": rel_err}
        if not isinstance(rel_data, dict):
            problems.append("GitHub Release not confirmed")
        commit = remote_peeled
        pages_runs, pages_err = _run_gh_json(
            gh, ["run", "list", "--repo", repo, "--workflow", "deploy-pages.yml",
                 "--commit", commit, "--limit", "5", "--json",
                 "headSha,status,conclusion,url,event,createdAt"]
        ) if commit else (None, "missing commit")
        report["pages_workflow"] = pages_runs if pages_runs is not None else {"error": pages_err}
        if not isinstance(pages_runs, list) or not pages_runs:
            problems.append("Pages deployment run not found for tagged commit")
        elif pages_runs[0].get("conclusion") != "success":
            problems.append(f"latest Pages run conclusion={pages_runs[0].get('conclusion')}")
        release_runs, release_err = _run_gh_json(
            gh, ["run", "list", "--repo", repo, "--workflow", "create-github-release.yml",
                 "--commit", commit, "--limit", "5", "--json",
                 "headSha,status,conclusion,url,event,createdAt"]
        ) if commit else (None, "missing commit")
        report["release_workflow"] = release_runs if release_runs is not None else {"error": release_err}
        if not isinstance(release_runs, list) or not release_runs:
            problems.append("GitHub Release workflow run not found for tagged commit")
        elif release_runs[0].get("conclusion") != "success":
            problems.append(f"latest release workflow conclusion={release_runs[0].get('conclusion')}")

        site_url = policy.get("site_url", "https://forthbrain.org/")
        try:
            req = urllib.request.Request(site_url, headers={"User-Agent": "FORTHBrain-release-status"})
            with urllib.request.urlopen(req, timeout=15) as resp:  # noqa: S310 - fixed https URL from policy
                html = resp.read(2_000_000).decode("utf-8", "replace")
            matches = version in html
            report["website"] = {"url": site_url, "visible_version_present": matches}
            if not matches:
                problems.append(f"public website at {site_url} does not visibly mention {version}")
        except Exception as exc:  # noqa: BLE001
            report["website"] = {"url": site_url, "error": str(exc)}
            problems.append("public website could not be checked")

    report["problems"] = problems
    report["all_confirmed"] = not problems
    print(json.dumps(report, indent=2))
    return 0 if not problems else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "release", "status"))
    parser.add_argument("--version", default="")
    parser.add_argument("--repo", default=os.getcwd())
    parser.add_argument("--offline", action="store_true",
                        help="status only: skip GitHub/website network checks")
    args = parser.parse_args(argv)
    root = Path(args.repo).resolve()
    top = git(root, "rev-parse", "--show-toplevel")
    if top.returncode != 0:
        print(f"not inside a Git work tree: {root}", file=sys.stderr)
        return 2
    root = Path(top.stdout.strip())
    if args.command == "check":
        return cmd_check(root, args.version)
    if args.command == "release":
        return cmd_release(root, args.version)
    return cmd_status(root, args.version, offline=args.offline)


if __name__ == "__main__":
    sys.exit(main())
