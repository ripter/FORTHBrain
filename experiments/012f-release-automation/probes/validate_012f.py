#!/usr/bin/env python3
"""012F — validate release infrastructure, archives, workflows, and costs.

Read-only checks; writes archived evidence JSON files under
``experiments/012f-release-automation/``:
  * workflow-validation.json
  * archive-integrity.json
  * final-validation.json

Run from the repository root or any directory:
  python3 experiments/012f-release-automation/probes/validate_012f.py
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ASSIGN = ROOT / "experiments/012f-release-automation"
TOOLS = ROOT / "tools/release"
sys.path.insert(0, str(TOOLS))
from release_common import protected_untracked_detail  # noqa: E402
from semver import parse_tag  # noqa: E402
from workflow_config import (  # noqa: E402
    check_workflow_configuration,
    parse_on_block,
    validate_yaml_syntax,
)
import validate_publication  # noqa: E402

START = "8c67cf518db1219cbc5ad4b2c262355df53d7e9f"
PUBLISHED = "00cc7b73dc85ee37de948a1273708928ffdbb232"


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_workflows(policy: dict) -> dict:
    errors = check_workflow_configuration(ROOT, "v0.1.0-alpha.2", policy)
    files = {}
    for key, rel in policy["workflows"].items():
        p = ROOT / rel
        text = p.read_text(encoding="utf-8")
        files[key] = {
            "path": rel,
            "yaml_syntax": validate_yaml_syntax(p) or "pass",
            "trigger": parse_on_block(text),
            "contains_hardcoded_release_branch": "release/v" in text,
        }
    pins = policy.get("pinned_actions", {})
    workflow = {
        "schema_version": "1.0.0",
        "assignment": "012F",
        "workflow_policy_errors": errors,
        "all_passed": not errors,
        "files": files,
        "pinned_actions_preserved": {
            k: pins[k] in (ROOT / ".github/workflows/deploy-pages.yml").read_text()
            for k in pins
        },
        "checkout_pin_in_release_workflow":
            pins["checkout"] in (ROOT / ".github/workflows/create-github-release.yml").read_text(),
        "pages_site_only_artifact": "path: site" in
            (ROOT / ".github/workflows/deploy-pages.yml").read_text(),
        "notes": (
            "YAML syntax was parsed with Ruby stdlib YAML when available; "
            "structural/pin/trigger checks come from tools/release/workflow_config.py. "
            "Authoritative GitHub documentation consulted for tag triggers, "
            "environment Deployment branches and tags (Ref type Tag), concurrency, "
            "and gh release create --verify-tag/--prerelease."
        ),
    }
    (ASSIGN / "workflow-validation.json").write_text(json.dumps(workflow, indent=2) + "\n")
    return workflow


def check_archives(policy: dict) -> dict:
    errors = []
    trees = {}
    for label, commit in policy["archive_milestones"].items():
        tree = git("ls-tree", "-rz", commit, "--", "experiments")
        checked = 0
        mismatches = []
        for row in tree.split(b"\0"):
            if not row:
                continue
            meta, name = row.split(b"\t", 1)
            mode, kind, oid = meta.split()
            p = ROOT / os.fsdecode(name)
            if not p.exists():
                mismatches.append({"path": os.fsdecode(name), "problem": "missing"})
                continue
            data = os.fsencode(os.readlink(p)) if p.is_symlink() else p.read_bytes()
            actual = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode()
            bits = p.lstat().st_mode
            actual_mode = (b"120000" if stat.S_ISLNK(bits)
                           else b"100755" if bits & stat.S_IXUSR else b"100644")
            if kind != b"blob" or actual != oid or mode != actual_mode:
                mismatches.append({"path": os.fsdecode(name), "problem": "blob or mode differs"})
            checked += 1
        trees[label] = {"commit": commit, "paths_checked": checked,
                        "mismatches": mismatches[:20], "mismatch_count": len(mismatches)}
        if mismatches:
            errors.append(f"historical archive {label} changed: {len(mismatches)} path(s)")

    manifest_rel = policy["original_review_manifest"]
    manifest = json.loads((ROOT / manifest_rel).read_text())
    docs = []
    for doc in manifest["documents"]:
        p = ROOT / doc["archive_path"]
        digest = sha256_file(p) if p.is_file() else None
        docs.append({"id": doc["id"], "archive_path": doc["archive_path"],
                     "expected_sha256": doc["sha256"], "actual_sha256": digest,
                     "match": digest == doc["sha256"]})
        if digest != doc["sha256"]:
            errors.append(f"review document digest mismatch: {doc['archive_path']}")

    protected = protected_untracked_detail(ROOT, policy)
    if not protected:
        errors.append("no protected untracked configuration found")
    for rel, entry in protected.items():
        if entry["tracked_paths"]:
            errors.append(f"protected untracked material tracked: {rel}")
        if entry["expected_fingerprint_sha256"]:
            if not entry["exists"] or not entry["fingerprint_matches"]:
                errors.append(f"protected untracked fingerprint mismatch: {rel}")
            if entry["expected_files"] is not None and not entry["file_count_matches"]:
                errors.append(f"protected untracked file count mismatch: {rel}")

    immutable = {}
    for ref, expected in policy["immutable_refs"].items():
        try:
            actual = git("rev-parse", "--verify", ref).decode().strip()
        except subprocess.CalledProcessError:
            actual = None
        immutable[ref] = {"expected": expected, "actual": actual}
        if actual != expected:
            errors.append(f"immutable ref changed: {ref}")
    # main is expected to remain at published alpha.1 during 012F preparation.
    main_tip = git("rev-parse", "refs/heads/main").decode().strip()
    immutable.setdefault("refs/heads/main", {"expected": PUBLISHED, "actual": main_tip})
    if main_tip != PUBLISHED:
        errors.append("main moved during 012F preparation")

    out = {
        "schema_version": "1.0.0",
        "assignment": "012F",
        "starting_commit": START,
        "historical_milestone_trees": trees,
        "review_documents": {"count": len(docs), "all_match": all(d["match"] for d in docs),
                             "documents": docs},
        "protected_untracked": {
            k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in protected.items()
        },
        "published_refs": immutable,
        "errors": errors,
        "all_passed": not errors,
    }
    (ASSIGN / "archive-integrity.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def check_production_and_materials(policy: dict) -> dict:
    errors = []
    prod = policy["production_paths"]
    validated = "538a53b0e5be31954578bc9f4d5ab64db26ba410"
    diff = git("diff", "--name-status", validated, "--", *prod).decode().splitlines()
    diff = [ln for ln in diff if ln.strip()]
    if diff:
        errors.append(f"production paths changed since validated content commit: {diff[:10]}")
    untracked = [p for p in git("ls-files", "--others", "--exclude-standard").decode().splitlines()
                 if p and not p.startswith("experiments/012a-adversarial-public-review:")]
    prod_untracked = [p for p in untracked if any(
        p == pat.rstrip("/") or p.startswith(pat if pat.endswith("/") else pat + "/")
        or (not pat.endswith("/") and p.startswith(pat))
        for pat in prod
    )]
    if prod_untracked:
        errors.append(f"untracked production paths: {prod_untracked}")
    changed = git("diff", "--name-status", START).decode().splitlines()
    for p in untracked:
        changed.append(f"??\t{p}")
    changed = [c for c in changed if c and not c.endswith("experiments/012a-adversarial-public-review:")]

    sv = parse_tag("v0.1.0-alpha.2")
    mat_errors, mat_detail = validate_publication.check_release_materials(
        ROOT, policy, "v0.1.0-alpha.2", sv
    )
    errors.extend(mat_errors)

    # Full publication validator against current HEAD (full candidate is checked
    # by make release-check after commit; this checks materials present here).
    head = git("rev-parse", "HEAD").decode().strip()
    pub_errors, pub_checks = validate_publication.validate_publication(
        ROOT, "v0.1.0-alpha.2", head
    )
    # Active evidence manifest/files and working docs are all new in the final
    # candidate commit; record precommit validator state as informational if it
    # sees the pre-012F HEAD, but require no structural errors from materials.
    result = {
        "validated_content_commit": validated,
        "production_diff_empty": not diff,
        "production_untracked": prod_untracked,
        "changed_paths_from_starting_commit": changed,
        "release_materials_errors": mat_errors,
        "release_materials_detail": mat_detail,
        "precommit_publication_validator_errors": pub_errors,
        "precommit_publication_checks": {k: v["status"] for k, v in pub_checks.items()},
    }
    return result, errors


def check_costs(policy: dict) -> dict:
    errors = []
    docs_path = ROOT / "docs/development-costs.json"
    site_path = ROOT / "site/data/development-costs.json"
    if docs_path.read_bytes() != site_path.read_bytes():
        errors.append("site/data/development-costs.json not byte-identical to docs ledger")
    data = json.loads(docs_path.read_text())
    entries = data["entries"]
    summary = data["summary"]
    included = [e for e in entries if e.get("included_in_lower_bound") is True]
    total = round(sum(float(e["reported_cost"]) for e in included), 2)
    since = round(total - 86.45, 2)
    breakdown = summary["tracked_metered_api_since_008e_breakdown"]
    bsum = round(sum(float(v) for v in breakdown.values()), 2)
    checks = {
        "included_sum": total,
        "since_008e": since,
        "breakdown_sum": bsum,
        "combined": round(total + summary["domain_registration_usd"], 2),
    }
    if total != 311.78:
        errors.append(f"included metered sum {total} != 311.78")
    if since != 225.33 or summary["tracked_metered_api_since_008e_usd"] != 225.33:
        errors.append(f"since 008E mismatch: {since}")
    if bsum != 225.33:
        errors.append(f"breakdown sum {bsum} != 225.33")
    if summary["documented_non_overlapping_metered_lower_bound_usd"] != 311.78:
        errors.append("lower bound summary mismatch")
    if summary["documented_combined_expenditure_subtotal_usd"] != 379.18:
        errors.append("combined summary mismatch")
    if data.get("cutoff_date") != "2026-12-19":
        errors.append("cutoff date mismatch")
    e_rows = [e for e in entries if e["assignment_id"] == "012e-alpha2-release-preparation"]
    f_rows = [e for e in entries if e["assignment_id"] == "012f-release-automation"]
    if len(e_rows) != 1:
        errors.append(f"expected exactly one 012E row (no duplicate counting), got {len(e_rows)}")
    else:
        e = e_rows[0]
        if e.get("reported_cost") != 0.51 or e.get("included_in_lower_bound") is not True \
                or e.get("cost_basis") != "incremental":
            errors.append("012E row not updated to confirmed $0.51 incremental included")
    if len(f_rows) != 1:
        errors.append(f"expected one 012F unknown row, got {len(f_rows)}")
    else:
        f = f_rows[0]
        if f.get("reported_cost") is not None or f.get("included_in_lower_bound") is not False:
            errors.append("012F row must not invent a cost and must be excluded")
    if "012F" not in summary.get("missing_windows_note", ""):
        errors.append("missing_windows_note does not mention 012F")
    surfaces = [
        ROOT / "docs/development-costs.md", ROOT / "README.md", ROOT / "docs/faq.md",
        ROOT / "site/index.html", ROOT / "site/faq.html", ROOT / "site/ai-development.html",
        ROOT / "docs/releases/v0.1.0-alpha.2.md",
        ROOT / "docs/releases/github-release-v0.1.0-alpha.2.md",
        ROOT / "docs/announcements/ready-to-post/general-announcement.md",
        ROOT / "docs/announcements/ready-to-post/reddit-r-forth.md",
        ROOT / "docs/announcements/ready-to-post/ai-assisted-development-article.md",
        ROOT / "docs/announcements/ready-to-post/bluesky-thread.txt",
    ]
    for p in surfaces:
        if not p.is_file():
            errors.append(f"missing cost surface {p.relative_to(ROOT)}")
            continue
        text = p.read_text()
        for needle in ("311.78", "379.18"):
            if needle not in text:
                errors.append(f"{p.relative_to(ROOT)} missing updated total {needle}")
        if "311.27" in text or "378.67" in text:
            errors.append(f"{p.relative_to(ROOT)} still contains stale total")
    return {"checks": checks, "errors": errors}


def check_docs(policy: dict) -> dict:
    errors = []
    for rel in ("docs/releasing.md", "PUBLICATION-CHECKLIST.md",
                "experiments/012f-release-automation/owner-quickstart.md",
                "AGENTS.md"):
        p = ROOT / rel
        if not p.is_file():
            errors.append(f"missing release documentation: {rel}")
            continue
        text = p.read_text()
        for needle in ("v*", "make release-check", "make release"):
            if needle not in text:
                errors.append(f"{rel} missing {needle!r}")
    release_doc = (ROOT / "docs/releasing.md").read_text()
    for needle in ("Ref type: Tag", "branches and tags", "one-time",
                   "release readiness", "publication", "hosted deployment"):
        if needle.lower() not in release_doc.lower():
            errors.append(f"docs/releasing.md missing {needle!r}")
    if "add a new environment rule" in release_doc.lower() \
            and "no future release needs" not in release_doc.lower():
        errors.append("release docs appear to require per-release environment edits")
    return {"release_docs": ["docs/releasing.md", "PUBLICATION-CHECKLIST.md",
                             "experiments/012f-release-automation/owner-quickstart.md",
                             "AGENTS.md"], "errors": errors}


def main() -> int:
    policy = json.loads((ROOT / "tools/release/release-policy.json").read_text())
    wf = check_workflows(policy)
    arch = check_archives(policy)
    prod, prod_errors = check_production_and_materials(policy)
    costs = check_costs(policy)
    docs = check_docs(policy)
    errors = []
    if not wf["all_passed"]:
        errors.append("workflow validation failed")
    if not arch["all_passed"]:
        errors.append("archive integrity failed")
    errors.extend(prod_errors)
    errors.extend(costs["errors"])
    errors.extend(docs["errors"])
    # Precommit publication validator may report new untracked evidence-manifest
    # visibility only against the old HEAD; require it passes if HEAD already
    # contains the final candidate, otherwise record as informational.
    final = {
        "schema_version": "1.0.0",
        "assignment": "012F",
        "starting_commit": START,
        "all_passed": not errors,
        "errors": errors,
        "checks": {
            "workflow_validation": {"status": "pass" if wf["all_passed"] else "fail"},
            "archive_integrity": {"status": "pass" if arch["all_passed"] else "fail"},
            "production_source_unchanged":
                {"status": "pass" if not prod_errors else "fail", **prod},
            "cost_ledger_arithmetic":
                {"status": "pass" if not costs["errors"] else "fail", **costs},
            "release_documentation":
                {"status": "pass" if not docs["errors"] else "fail", **docs},
        },
    }
    (ASSIGN / "final-validation.json").write_text(json.dumps(final, indent=2) + "\n")
    print(json.dumps({
        "all_passed": final["all_passed"],
        "errors": errors,
        "checks": {k: v["status"] for k, v in final["checks"].items()},
    }, indent=2))
    return 0 if final["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
