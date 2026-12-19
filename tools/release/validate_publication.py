#!/usr/bin/env python3
"""Publication-readiness validator for a FORTHBrain release candidate.

Reuses repository publication checks rather than duplicating ad-hoc rules:
  * active release materials/version references and matching release notes;
  * per-release evidence manifest, evidence field checks, and proof that no
    validated production path changed after the recorded validation commit;
  * historical archive integrity against recorded milestone trees (same
    byte/mode criterion as the 012E archive probe), original adversarial-review
    manifest digests, the protected untracked staging directory, and immutable
    published references;
  * the established full-history privacy-audit script plus a focused scan of
    files changed since the publication baseline;
  * tag-only release workflow configuration (shared with ``release.py``).

Read-only with respect to Git refs; prints a JSON result and exits nonzero on
any failure.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from release_common import (  # noqa: E402
    ROOT as DEFAULT_ROOT,
    git,
    git_out,
    load_policy,
    protected_untracked_detail,
    sha256_file,
)
from semver import InvalidVersion, parse_tag  # noqa: E402
from workflow_config import check_workflow_configuration  # noqa: E402

FULL_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SECRET_RE = re.compile(
    r"(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
    r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY|AIza[0-9A-Za-z_-]{35}|AKIA[0-9A-Z]{16})"
)
EMAIL_RE = re.compile(r"@(?:gmail\.com|proton\.me)", re.I)
HOME_PATH_RE = re.compile(r"/Users/[A-Za-z0-9._-]+")


def _is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    return git(root, "merge-base", "--is-ancestor", ancestor, descendant).returncode == 0


def _tree_snapshot(root: Path, ref: str, path_prefix: str) -> dict[str, tuple[str, str, str]]:
    out = git(root, "ls-tree", "-rz", ref, "--", path_prefix)
    if out.returncode != 0:
        return {}
    result = {}
    for row in out.stdout.split("\0"):
        if not row:
            continue
        meta, name = row.split("\t", 1)
        mode, kind, oid = meta.split()
        result[name] = (mode, kind, oid)
    return result


def check_release_materials(root: Path, policy: dict, version: str, sv) -> tuple[list[str], dict]:
    errors: list[str] = []
    notes = policy["release_notes"]
    full_rel = notes["full"].format(version=version)
    github_rel = notes["github"].format(version=version)
    evidence_rel = notes["evidence"].format(version=version)
    detail: dict[str, Any] = {"full_notes": full_rel, "github_notes": github_rel,
                              "evidence_manifest": evidence_rel}
    for kind, rel in (("full", full_rel), ("github", github_rel)):
        p = root / rel
        if not p.is_file():
            errors.append(f"missing {kind} release notes: {rel}")
            continue
        text = p.read_text(encoding="utf-8")
        if not text.strip():
            errors.append(f"empty {kind} release notes: {rel}")
        elif version not in text:
            errors.append(f"{kind} release notes do not mention {version}: {rel}")
        for historical in re.findall(
            r"v\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?", text
        ):
            if historical != version:
                # Historical releases may be referenced in prose, but release
                # notes for this version must clearly identify themselves.
                pass
    ev_path = root / evidence_rel
    if not ev_path.is_file():
        errors.append(f"missing release evidence manifest: {evidence_rel}")
    else:
        try:
            manifest = json.loads(ev_path.read_text(encoding="utf-8"))
            if manifest.get("version") != version:
                errors.append(
                    f"evidence manifest version {manifest.get('version')!r} != {version!r}"
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"invalid evidence manifest JSON: {exc}")

    # Known FORTHBrain release versions (release-notes files and local tags),
    # so third-party version strings such as a SillyTavern compatibility version
    # are not mistaken for stale project release references.
    known_versions = set()
    rel_dir = root / "docs/releases"
    if rel_dir.is_dir():
        for pth in rel_dir.glob("*.md"):
            stem = pth.name[:-3]
            if stem.startswith("github-release-"):
                stem = stem[len("github-release-"):]
            if stem.startswith("v"):
                try:
                    parse_tag(stem)
                    known_versions.add(stem)
                except InvalidVersion:
                    pass
    for line in git(root, "tag", "-l").stdout.splitlines():
        name = line.strip()
        if name.startswith("v"):
            try:
                parse_tag(name)
                known_versions.add(name)
            except InvalidVersion:
                pass
    versions = []
    for rel in policy.get("version_surfaces", []):
        p = root / rel
        if not p.is_file():
            errors.append(f"missing active version surface: {rel}")
            continue
        text = p.read_text(encoding="utf-8")
        if version not in text:
            errors.append(f"active version surface {rel} does not mention {version}")
        # Match standalone version tokens, not version-looking path components
        # such as docs/releases/v0.1.0-alpha.2.md (preceded by '/').
        tags = set(re.findall(
            r"(?<![0-9A-Za-z./])v\d+\.\d+\.\d+"
            r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
            r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?", text
        ))
        unexpected = sorted(t for t in tags if t != version and t in known_versions)
        if unexpected:
            errors.append(f"active version surface {rel} references other release versions: {unexpected}")
        versions.append({"path": rel, "tags": sorted(tags)})
    readme = root / "README.md"
    if readme.is_file() and f"]({full_rel})" not in readme.read_text(encoding="utf-8"):
        errors.append(f"README.md does not link release notes {full_rel}")
    detail["version_surfaces"] = versions
    detail["is_prerelease"] = sv.is_prerelease
    return errors, detail


def check_evidence(root: Path, policy: dict, version: str, candidate: str) -> tuple[list[str], dict]:
    errors: list[str] = []
    manifest_rel = policy["release_notes"]["evidence"].format(version=version)
    manifest_path = root / manifest_rel
    detail: dict[str, Any] = {"manifest": manifest_rel}
    if not manifest_path.is_file():
        return [f"missing release evidence manifest: {manifest_rel}"], detail
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"invalid release evidence manifest JSON: {exc}"], detail
    if manifest.get("version") != version:
        errors.append(f"evidence manifest version {manifest.get('version')!r} != {version!r}")
    validated = manifest.get("validated_content_commit")
    recorded = manifest.get("recorded_validation_commit")
    detail["validated_content_commit"] = validated
    detail["recorded_validation_commit"] = recorded
    for label, value in (("validated_content_commit", validated),
                         ("recorded_validation_commit", recorded)):
        if not isinstance(value, str) or not FULL_COMMIT_RE.fullmatch(value):
            errors.append(f"evidence manifest {label} is not a full commit SHA: {value!r}")
        elif git(root, "cat-file", "-e", f"{value}^{{commit}}").returncode != 0:
            errors.append(f"evidence manifest {label} commit not present: {value}")
        elif not _is_ancestor(root, value, candidate):
            errors.append(f"evidence manifest {label} {value} is not an ancestor of candidate {candidate}")
    if (isinstance(validated, str) and isinstance(recorded, str)
            and FULL_COMMIT_RE.fullmatch(validated) and FULL_COMMIT_RE.fullmatch(recorded)
            and not _is_ancestor(root, validated, recorded)):
        errors.append("validated_content_commit is not an ancestor of recorded_validation_commit")

    expected_scope = list(policy.get("production_paths", []))
    scope = manifest.get("production_scope")
    if not isinstance(scope, list) or scope != expected_scope:
        errors.append(
            "evidence production_scope does not exactly match release-policy production_paths"
        )
    detail["production_scope"] = scope

    if isinstance(validated, str) and FULL_COMMIT_RE.fullmatch(validated):
        diff = git(root, "diff", "--name-only", validated, candidate, "--", *expected_scope)
        if diff.returncode != 0:
            errors.append(f"git diff production scope failed: {diff.stderr.strip()[:300]}")
        else:
            changed = [p for p in diff.stdout.splitlines() if p.strip()]
            detail["production_changes_after_validation"] = changed
            if changed:
                errors.append(
                    "unreviewed production-code changes after recorded validation commit: "
                    f"{', '.join(changed[:8])}" + (" ..." if len(changed) > 8 else "")
                )

    entries = manifest.get("evidence")
    if not isinstance(entries, list) or not entries:
        errors.append("evidence manifest has no evidence entries")
        entries = []
    verified_kinds: list[str] = []
    verified_files: list[dict] = []
    for entry in entries:
        if not isinstance(entry, dict) or "kind" not in entry or "path" not in entry:
            errors.append(f"malformed evidence entry: {entry!r}")
            continue
        kind, rel = entry["kind"], entry["path"]
        p = root / rel
        if git(root, "cat-file", "-e", f"{candidate}:{rel}").returncode != 0:
            errors.append(f"evidence file is not committed at candidate: {rel}")
            continue
        if not p.is_file():
            errors.append(f"evidence file missing from working tree: {rel}")
            continue
        if kind == "raw_log":
            verified_kinds.append(kind)
            verified_files.append({"kind": kind, "path": rel, "bytes": p.stat().st_size})
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"evidence JSON parse failed for {rel}: {exc}")
            continue
        before = len(errors)
        if kind == "unittest_results":
            for key, expected in (
                ("discovered", None), ("passed", None), ("failed", 0), ("errors", 0),
                ("skipped_total", 0), ("exit_status", 0),
            ):
                val = data.get(key)
                if val is None or (expected is not None and val != expected):
                    errors.append(f"{rel}: invalid {key}={val!r}")
            if isinstance(data.get("discovered"), int) and data["discovered"] <= 0:
                errors.append(f"{rel}: discovered count must be positive")
            if data.get("passed") != data.get("discovered"):
                errors.append(f"{rel}: passed != discovered")
            if data.get("all_discovered_passed_no_skips") is not True:
                errors.append(f"{rel}: all_discovered_passed_no_skips is not true")
        elif kind == "numerical_equivalence":
            if data.get("all_verified") is not True:
                errors.append(f"{rel}: all_verified is not true")
            if "small_models" not in data or "qwen27b" not in data:
                errors.append(f"{rel}: missing small_models/qwen27b scope blocks")
        elif kind == "qwen27b_parity":
            if data.get("model_identity", {}).get("identity_verified") is not True:
                errors.append(f"{rel}: model identity not verified")
            if data.get("all_phases_baseline_equal_head") is not True:
                errors.append(f"{rel}: baseline-vs-head parity not all equal")
            if data.get("all_phases_fresh_equal_head") is not True:
                errors.append(f"{rel}: fresh-replay parity not all equal")
            if data.get("decode_commit_evidence", {}).get("committed_decode_forwards") != 1:
                errors.append(f"{rel}: committed decode evidence missing/mismatched")
        elif kind == "qwen27b_server":
            for key in ("ordinary_load", "nonstream_generation", "streaming_parity",
                        "incremental_continuation", "edited_history_replay",
                        "request_local_seed", "rejected_request_recovery", "clean_shutdown"):
                if key not in data:
                    errors.append(f"{rel}: missing server validation block {key}")
            if data.get("streaming_parity", {}).get("text_exact_match") is not True:
                errors.append(f"{rel}: streaming parity not exact")
            if data.get("clean_shutdown", {}).get("shutdown_banner_present") is not True:
                errors.append(f"{rel}: clean shutdown not confirmed")
        elif kind == "final_validation":
            if data.get("all_passed") is not True or data.get("failures") not in ([], None):
                errors.append(f"{rel}: recorded final validation did not pass")
            if data.get("failures") not in ([], None):
                errors.append(f"{rel}: recorded final validation has failures")
            if data.get("head") != validated:
                errors.append(f"{rel}: final-validation head {data.get('head')!r} != validated_content_commit")
        elif kind == "archive_integrity":
            if data.get("review_documents", {}).get("all_match") is not True:
                errors.append(f"{rel}: review document digests not all matching")
            pub = data.get("published_refs", {})
            if not isinstance(pub, dict) or pub.get("tag_object_matches_012c") is not True \
                    or pub.get("release_branch_is_published") is not True \
                    or pub.get("peeled_tag_is_published") is not True:
                errors.append(f"{rel}: recorded published-ref verification failed")
            protected_rec = data.get("protected_untracked", {})
            if isinstance(protected_rec, dict) and protected_rec.get("fingerprint_sha256"):
                expected_protected = policy.get("protected_untracked", [])
                if expected_protected and protected_rec["fingerprint_sha256"] != \
                        expected_protected[0].get("sha256_fingerprint"):
                    errors.append(f"{rel}: recorded protected fingerprint mismatch")
            if not isinstance(data.get("trees"), dict) or not data["trees"]:
                errors.append(f"{rel}: missing historical tree checks record")
        else:
            errors.append(f"{rel}: unknown evidence kind {kind!r}")
        if len(errors) == before:
            verified_kinds.append(kind)
        verified_files.append({"kind": kind, "path": rel})
    detail["verified_files"] = verified_files
    missing_kinds = [k for k in policy.get("required_evidence_kinds", [])
                     if k not in verified_kinds]
    if missing_kinds:
        errors.append(f"missing required evidence kinds: {missing_kinds}")
    detail["verified_kinds"] = sorted(set(verified_kinds))
    return errors, detail


def check_archives(root: Path, policy: dict, candidate: str) -> tuple[list[str], dict]:
    errors: list[str] = []
    detail: dict[str, Any] = {"milestones": {}, "protected_untracked": {}, "immutable_refs": {}}
    candidate_tree = _tree_snapshot(root, candidate, "experiments")
    if not candidate_tree:
        errors.append(f"cannot read candidate experiment tree at {candidate}")
    for label, commit in (policy.get("archive_milestones") or {}).items():
        if git(root, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
            errors.append(f"archive milestone {label} commit missing: {commit}")
            continue
        if not _is_ancestor(root, commit, candidate):
            errors.append(f"archive milestone {label} commit {commit} is not an ancestor of candidate")
            continue
        base_tree = _tree_snapshot(root, commit, "experiments")
        mismatches = []
        for path, entry in base_tree.items():
            if candidate_tree.get(path) != entry:
                mismatches.append(path)
        detail["milestones"][label] = {
            "commit": commit,
            "paths_checked": len(base_tree),
            "mismatches": mismatches[:20],
            "mismatch_count": len(mismatches),
        }
        if mismatches:
            errors.append(
                f"historical archive {label} ({commit}) changed at {len(mismatches)} path(s); "
                f"first: {mismatches[:3]}"
            )

    manifest_rel = policy.get("original_review_manifest")
    if manifest_rel:
        mp = root / manifest_rel
        if not mp.is_file():
            errors.append(f"missing original review evidence manifest: {manifest_rel}")
        else:
            manifest = json.loads(mp.read_text(encoding="utf-8"))
            docs = manifest.get("documents", [])
            bad = []
            for doc in docs:
                p = root / doc["archive_path"]
                if not p.is_file() or sha256_file(p) != doc["sha256"]:
                    bad.append(doc["archive_path"])
            detail["review_documents"] = {"count": len(docs), "mismatches": bad}
            if not docs or bad:
                errors.append(f"original adversarial review digests failed: {bad[:3]}")
            else:
                # The manifest itself must also be committed at the candidate.
                if git(root, "cat-file", "-e", f"{candidate}:{manifest_rel}").returncode != 0:
                    errors.append(f"original review manifest not committed at candidate: {manifest_rel}")

    protected = protected_untracked_detail(root, policy)
    detail["protected_untracked"] = {
        k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in protected.items()
    }
    for rel, entry in protected.items():
        if entry["tracked_paths"]:
            errors.append(f"protected untracked material has tracked paths: {rel}")
        if entry["expected_fingerprint_sha256"]:
            if not entry["exists"]:
                errors.append(f"protected untracked material missing: {rel}")
            elif not entry["fingerprint_matches"]:
                errors.append(
                    f"protected untracked material fingerprint changed for {rel}: "
                    f"{entry['fingerprint_sha256']} != {entry['expected_fingerprint_sha256']}"
                )
            if entry["expected_files"] is not None and not entry["file_count_matches"]:
                errors.append(
                    f"protected untracked file count changed for {rel}: "
                    f"{entry['files']} != {entry['expected_files']}"
                )

    for ref, expected in (policy.get("immutable_refs") or {}).items():
        proc = git(root, "rev-parse", "--verify", ref)
        actual = proc.stdout.strip() if proc.returncode == 0 else None
        detail["immutable_refs"][ref] = {"expected": expected, "actual": actual}
        if actual != expected:
            errors.append(f"immutable published ref changed: {ref} actual={actual} expected={expected}")
    return errors, detail


def check_privacy(root: Path, policy: dict, candidate: str) -> tuple[list[str], dict]:
    errors: list[str] = []
    detail: dict[str, Any] = {}
    script_rel = policy.get("privacy_audit_script")
    if not script_rel:
        errors.append("release policy missing privacy_audit_script")
    else:
        script = root / script_rel
        if not script.is_file():
            errors.append(f"privacy audit script missing: {script_rel}")
        else:
            proc = subprocess.run(
                [sys.executable, str(script), "--ref", candidate],
                cwd=root, capture_output=True, text=True, timeout=300,
            )
            if proc.returncode != 0:
                errors.append(
                    f"privacy audit script failed: {(proc.stderr or proc.stdout).strip()[:400]}"
                )
            else:
                try:
                    audit = json.loads(proc.stdout)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"privacy audit output not valid JSON: {exc}")
                    audit = {}
                blob = audit.get("blob_findings", {})
                # Accurate developer-path check (the historical script's
                # "outside_experiments" counter also counts the allowed
                # anonymized /Users/<user> placeholder).
                grep_dev = git(root, "grep", "-l", "-E", r"/Users/[A-Za-z0-9._-]+",
                               candidate, "--", ":!experiments/")
                dev_path_files = [l for l in grep_dev.stdout.splitlines() if l.strip()] \
                    if grep_dev.returncode in (0, 1) else []
                detail["full_history_privacy"] = {
                    "privacy_status": audit.get("privacy_status"),
                    "secrets_count": blob.get("secrets_count"),
                    "developer_path_files_outside_experiments": dev_path_files,
                    "blocker_summary": audit.get("blocker_summary"),
                    "author_metadata": audit.get("authors_masked"),
                    "committer_metadata": audit.get("committers_masked"),
                }
                if audit.get("privacy_status") != "A":
                    errors.append(
                        f"full-history privacy audit is not status A: {audit.get('privacy_status')}"
                    )
                if blob.get("secrets_count", 1) != 0:
                    errors.append(f"full-history privacy audit found secrets: {blob.get('secrets_count')}")
                if dev_path_files:
                    errors.append(
                        f"developer home path found in tracked files outside experiments/: "
                        f"{dev_path_files[:5]}"
                    )
                for who in ("author_metadata", "committer_metadata"):
                    for ident in (audit.get(who) or {}):
                        if EMAIL_RE.search(ident):
                            errors.append(f"unapproved personal email in {who}: {ident}")

    baseline = policy.get("privacy_scan_baseline")
    if baseline:
        if git(root, "cat-file", "-e", f"{baseline}^{{commit}}").returncode != 0:
            errors.append(f"privacy scan baseline commit missing: {baseline}")
        else:
            diff = git(root, "diff", "--name-only", baseline, candidate)
            if diff.returncode != 0:
                errors.append(f"privacy changed-file diff failed: {diff.stderr.strip()[:300]}")
            paths = [p for p in diff.stdout.splitlines() if p.strip()]
            home_name = Path.home().name
            host_name = socket.gethostname().split(".")[0]
            patterns = [
                ("personal email", EMAIL_RE),
                ("developer home path", HOME_PATH_RE),
                ("secret pattern", SECRET_RE),
            ]
            if home_name:
                patterns.append(("local username", re.compile(re.escape(home_name), re.I)))
            if host_name and len(host_name) > 3:
                patterns.append(("local hostname", re.compile(re.escape(host_name), re.I)))
            hits = []
            scanned = 0
            for rel in paths:
                show = git(root, "show", f"{candidate}:{rel}")
                if show.returncode != 0:
                    continue  # deleted file
                data = show.stdout.encode("utf-8", "replace")
                if b"\x00" in data[:1024]:
                    continue
                scanned += 1
                text = show.stdout
                for label, pat in patterns:
                    if pat.search(text):
                        hits.append({"path": rel, "finding": label})
                        break
            detail["changed_file_privacy_scan"] = {
                "baseline": baseline, "files_scanned": scanned, "findings": hits[:20],
            }
            if hits:
                errors.append(f"privacy findings in changed files since {baseline}: {hits[:5]}")
    return errors, detail


def validate_publication(root: Path, version: str, candidate: str) -> tuple[list[str], dict]:
    errors: list[str] = []
    checks: dict[str, Any] = {}
    try:
        sv = parse_tag(version)
    except InvalidVersion as exc:
        return [f"invalid version: {exc}"], {"version": version}
    try:
        policy = load_policy(root)
    except Exception as exc:  # noqa: BLE001
        return [f"cannot load release policy: {exc}"], {}
    if git(root, "cat-file", "-e", f"{candidate}^{{commit}}").returncode != 0:
        return [f"candidate commit not present: {candidate}"], {}

    for name, fn in (
        ("release_materials", lambda: check_release_materials(root, policy, version, sv)),
        ("evidence", lambda: check_evidence(root, policy, version, candidate)),
        ("archives", lambda: check_archives(root, policy, candidate)),
        ("privacy", lambda: check_privacy(root, policy, candidate)),
        ("workflow_configuration",
         lambda: (check_workflow_configuration(root, version, policy), {})),
    ):
        try:
            errs, details = fn()
        except Exception as exc:  # noqa: BLE001
            errs, details = [f"validator exception: {exc}"], {}
        checks[name] = {"status": "pass" if not errs else "fail",
                        "errors": errs, "detail": details}
        errors.extend(f"{name}: {e}" for e in errs)
    return errors, checks


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--repo", default=str(DEFAULT_ROOT))
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    root = Path(args.repo).resolve()
    candidate = git_out(root, "rev-parse", "--verify", f"{args.candidate}^{{commit}}")
    errors, checks = validate_publication(root, args.version, candidate)
    out = {
        "validator": "publication",
        "version": args.version,
        "candidate": candidate,
        "all_passed": not errors,
        "errors": errors,
        "checks": checks,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
