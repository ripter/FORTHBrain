#!/usr/bin/env python3
"""Validate FORTHBrain release workflow configuration (stdlib only).

The preflight checks verify that both release workflows trigger only on tag
pushes matching ``v*`` and that the existing pinned actions, least-privilege
permissions, exact-commit checkout, site-only artifact upload, and semantic
tag/latest-release guards remain in place.  Optional YAML syntax validation
uses Ruby's standard YAML parser when available (no extra dependency is
installed).
"""
from __future__ import annotations

import fnmatch
import re
import shutil
import subprocess
from pathlib import Path


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def parse_on_block(text: str) -> dict:
    """Parse the top-level ``on:`` trigger block used by FORTHBrain workflows."""
    lines = text.splitlines()
    result = {"events": [], "push_tags": [], "push_branches": False, "push_other_filters": []}
    in_on = False
    on_lines = []
    for raw in lines:
        stripped = raw.strip()
        if not in_on:
            if re.match(r"^on:\s*(?:#.*)?$", raw):
                in_on = True
            elif re.match(r"^on:\s*\S+", raw):
                # Simple scalar/flow trigger; not used by release workflows.
                result["events"].append(raw.split(":", 1)[1].strip())
                in_on = True
                break
            continue
        if stripped and not raw.startswith(" "):
            break
        on_lines.append(raw)

    # Event keys are the indentation-2 keys directly below on:.
    push_lines = None
    for i, raw in enumerate(on_lines):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if _indent(raw) == 2:
            m = re.match(r"^  ([A-Za-z_]+):\s*(?:#.*)?$", raw)
            if m:
                event = m.group(1)
                result["events"].append(event)
                if event == "push":
                    block = []
                    for nxt in on_lines[i + 1:]:
                        if nxt.strip() and _indent(nxt) <= 2:
                            break
                        block.append(nxt)
                    push_lines = block
    if push_lines is not None:
        current = None
        for raw in push_lines:
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            ind = _indent(raw)
            if ind == 4:
                m = re.match(r"^    ([A-Za-z_-]+):\s*(.*)$", raw)
                if m:
                    current = m.group(1)
                    if current in ("branches", "branches-ignore"):
                        result["push_branches"] = True
                    elif current in ("paths", "paths-ignore", "tags-ignore"):
                        result["push_other_filters"].append(current)
                    elif current == "tags":
                        inline = m.group(2).strip()
                        if inline.startswith("[") and inline.endswith("]"):
                            for item in inline[1:-1].split(","):
                                item = _strip_quotes(item.strip())
                                if item:
                                    result["push_tags"].append(item)
            elif ind >= 6 and current in ("tags", "branches", "branches-ignore",
                                          "paths", "paths-ignore", "tags-ignore"):
                m = re.match(r"^\s*-\s*(.+?)\s*(?:#.*)?$", raw)
                if m:
                    item = _strip_quotes(m.group(1).strip())
                    if current == "tags":
                        result["push_tags"].append(item)
                    elif current in ("branches", "branches-ignore"):
                        result["push_branches"] = True
    return result


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def validate_yaml_syntax(path: Path) -> str | None:
    """Return an error string if YAML parsing fails; skip when Ruby is absent."""
    ruby = shutil.which("ruby")
    if not ruby:
        return None
    proc = subprocess.run(
        [ruby, "-ryaml", "-e", "YAML.load_file(ARGV[0])", str(path)],
        capture_output=True, text=True, timeout=30,
    )
    if proc.returncode != 0:
        return f"YAML syntax error in {path}: {(proc.stderr or proc.stdout).strip()[:400]}"
    return None


def _check_trigger(path: Path, text: str, version: str) -> list[str]:
    errors = []
    parsed = parse_on_block(text)
    if "push" not in parsed["events"]:
        errors.append(f"{path}: missing push trigger")
    if not parsed["push_tags"]:
        errors.append(f"{path}: push trigger has no tags filter")
    if parsed["push_branches"]:
        errors.append(f"{path}: push trigger must not include branch filters")
    if parsed["push_other_filters"]:
        errors.append(f"{path}: push trigger has unexpected filters {parsed['push_other_filters']}")
    if "pull_request" in parsed["events"] or "pull_request_target" in parsed["events"]:
        errors.append(f"{path}: pull_request trigger is not permitted for release publication")
    if "v*" not in parsed["push_tags"]:
        errors.append(f"{path}: push tags must include 'v*' (got {parsed['push_tags']})")
    if not any(fnmatch.fnmatchcase(version, pattern) for pattern in parsed["push_tags"]):
        errors.append(f"{path}: push tag patterns {parsed['push_tags']} do not match {version}")
    if re.search(r"release/v\d", text):
        errors.append(f"{path}: contains hardcoded version-specific release branch reference")
    return errors


def check_workflow_configuration(root: Path, version: str, policy: dict) -> list[str]:
    """Return a list of configuration errors for the release workflows."""
    errors = []
    wf_policy = policy.get("workflows", {})
    pages_rel = wf_policy.get("pages", ".github/workflows/deploy-pages.yml")
    release_rel = wf_policy.get("release", ".github/workflows/create-github-release.yml")
    pages_path = root / pages_rel
    release_path = root / release_rel
    if not pages_path.is_file():
        return [f"missing Pages workflow: {pages_rel}"]
    if not release_path.is_file():
        return [f"missing GitHub Release workflow: {release_rel}"]
    pages = pages_path.read_text(encoding="utf-8")
    release = release_path.read_text(encoding="utf-8")

    errors += _check_trigger(pages_path, pages, version)
    errors += _check_trigger(release_path, release, version)

    pins = policy.get("pinned_actions", {})
    pin_labels = {
        "checkout": "actions/checkout",
        "configure_pages": "actions/configure-pages",
        "upload_pages_artifact": "actions/upload-pages-artifact",
        "deploy_pages": "actions/deploy-pages",
    }
    for key, action in pin_labels.items():
        sha = pins.get(key)
        if not sha:
            errors.append(f"policy missing pinned action {key}")
            continue
        expected = f"{action}@{sha}"
        if expected not in pages:
            errors.append(f"{pages_rel}: missing pinned action {expected}")
        if key == "checkout" and expected not in release:
            errors.append(f"{release_rel}: missing pinned action {expected}")

    # Pages workflow requirements.
    for needle, label in (
        ("pages: write", "pages: write permission"),
        ("id-token: write", "id-token: write permission"),
        ("contents: read", "contents: read permission"),
        ("group:", "concurrency group"),
        ("cancel-in-progress: false", "non-cancelling concurrency"),
        ("path: site", "site-only Pages artifact upload"),
        ("ref: ${{ github.sha }}", "checkout of exact triggering commit"),
        ("tools/release/workflow_validate.py", "tag/commit validation step"),
        ("--mode pages", "Pages validation mode"),
        ("tools/release/validate_site.py", "shared static-site validator"),
        ("needs:", "deploy job dependency on validated artifact"),
        ("name: github-pages", "github-pages deployment environment"),
    ):
        if needle not in pages:
            errors.append(f"{pages_rel}: missing {label} ({needle!r})")
    if len(re.findall(r"uses:\s*actions/upload-pages-artifact@", pages)) != 1:
        errors.append(f"{pages_rel}: expected exactly one Pages artifact upload step")
    if re.search(r"^\s*pull_request", pages, re.M):
        errors.append(f"{pages_rel}: unexpected pull_request trigger")
    if "--require-latest" not in pages:
        errors.append(f"{pages_rel}: missing latest-release deployment guard (--require-latest)")

    # Release workflow requirements.
    for needle, label in (
        ("contents: write", "contents: write permission"),
        ("group:", "concurrency group"),
        ("cancel-in-progress: false", "non-cancelling concurrency"),
        ("ref: ${{ github.sha }}", "checkout of exact triggering commit"),
        ("tools/release/workflow_validate.py", "tag/commit validation step"),
        ("--mode release", "GitHub Release validation mode"),
        ("tools/release/github_release.py", "idempotent GitHub Release creator"),
        ("docs/releases/github-release-", "matching release-notes document reference"),
        ("GH_TOKEN: ${{ github.token }}", "GitHub API token for release creation"),
    ):
        if needle not in release:
            errors.append(f"{release_rel}: missing {label} ({needle!r})")
    if "--clobber" in release or "release edit" in release or "release delete" in release:
        errors.append(f"{release_rel}: must not overwrite or delete existing releases")

    for path in (pages_path, release_path):
        syntax_err = validate_yaml_syntax(path)
        if syntax_err:
            errors.append(syntax_err)
    return errors


def workflow_detail(root: Path, policy: dict) -> dict:
    wf_policy = policy.get("workflows", {})
    detail = {}
    for key in ("pages", "release"):
        rel = wf_policy.get(key)
        if not rel:
            continue
        p = root / rel
        if p.is_file():
            parsed = parse_on_block(p.read_text(encoding="utf-8"))
            detail[key] = {"path": rel, **parsed}
    return detail
