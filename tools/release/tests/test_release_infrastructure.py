#!/usr/bin/env python3
"""Focused regression tests for FORTHBrain 012F release infrastructure.

All Git behavior tests use disposable local repositories, a disposable local
bare remote, and the real release tooling/Makefile. No production remote is
contacted or modified.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TOOLS_DIR = ROOT / "tools/release"
POLICY_PATH = TOOLS_DIR / "release-policy.json"
sys.path.insert(0, str(TOOLS_DIR))
from semver import InvalidVersion, compare, parse_tag, sort_tags  # noqa: E402
from workflow_config import check_workflow_configuration, parse_on_block  # noqa: E402
import workflow_validate  # noqa: E402

TEMP_BASE = ROOT / "build/tmp/012f/tests"
TEMP_BASE.mkdir(parents=True, exist_ok=True)


def run(cmd, cwd, env=None, check=True):
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=120)
    if check and proc.returncode != 0:
        raise AssertionError(f"command failed: {cmd}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
    return proc


def git(repo, *args, check=True):
    return run(["git", *args], cwd=repo, check=check)


def git_out(repo, *args):
    return git(repo, *args).stdout.strip()


def fingerprint_bytes(files: dict[str, bytes]) -> tuple[int, str]:
    rows = sorted(
        f"{hashlib.sha256(data).hexdigest()}  {rel}" for rel, data in files.items()
    )
    return len(files), hashlib.sha256("\n".join(rows).encode()).hexdigest()


class ReleaseFixture:
    """Disposable repo + local bare remote with committed candidate materials."""

    def __init__(self, version="v0.1.0-alpha.2", candidate_branch="release/v0.1.0-alpha.2",
                 existing_tag="v0.1.0-alpha.1", use_real_validator=False,
                 protected_files: dict[str, dict[str, bytes]] | None = None):
        self.version = version
        self.candidate_branch = candidate_branch
        self.existing_tag = existing_tag
        self.use_real_validator = use_real_validator
        self.protected_files = protected_files or {}
        self._tmp = tempfile.TemporaryDirectory(prefix="release-fixture-", dir=TEMP_BASE)
        base = Path(self._tmp.name)
        self.repo = base / "repo"
        self.remote = base / "remote.git"
        self.repo.mkdir()
        self.remote.mkdir()

        git(base, "init", "--bare", "--initial-branch=main", str(self.remote))
        git(self.repo, "init", "-b", "main")
        git(self.repo, "config", "user.name", "Fixture Owner")
        git(self.repo, "config", "user.email", "121869+fixture@users.noreply.github.com")
        git(self.repo, "config", "commit.gpgsign", "false")
        git(self.repo, "config", "tag.gpgsign", "false")

        self._write_tooling()
        (self.repo / "src").mkdir(parents=True, exist_ok=True)
        (self.repo / "src/engine.fs").write_text(": fixture-engine ;\n", encoding="utf-8")

        protected_spec = []
        for rel, files in self.protected_files.items():
            target = self.repo / rel
            for sub, data in files.items():
                p = target / sub
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(data)
            count, fp = fingerprint_bytes(
                {f"{rel}/{sub}": data for sub, data in files.items()}
            )
            protected_spec.append({
                "path": rel,
                "expected_files": count,
                "sha256_fingerprint": fp,
                "note": "fixture protected untracked material",
            })

        self._write_policy(protected_spec)
        git(self.repo, "add", ".gitignore", "Makefile", "tools/release", "src", ".github/workflows")
        git(self.repo, "commit", "-m", "fixture base commit")
        self.base_commit = git_out(self.repo, "rev-parse", "HEAD")

        git(self.repo, "remote", "add", "origin", "../remote.git")
        git(self.repo, "push", "origin", "refs/heads/main:refs/heads/main")
        if existing_tag:
            self.create_tag(existing_tag, self.base_commit, push=True, local=True)

        if candidate_branch == "main":
            pass
        else:
            git(self.repo, "switch", "-c", candidate_branch)
        self._write_candidate_materials()
        git(self.repo, "add", "README.md", "site", "docs/releases", "experiments/fixture")
        git(self.repo, "commit", "-m", f"fixture candidate for {version}")
        self.candidate = git_out(self.repo, "rev-parse", "HEAD")

    def _write_tooling(self):
        target = self.repo / "tools/release"
        target.mkdir(parents=True, exist_ok=True)
        for src in sorted(TOOLS_DIR.glob("*.py")):
            shutil.copy2(src, target / src.name)
        shutil.copy2(ROOT / "Makefile", self.repo / "Makefile")
        shutil.copy2(ROOT / ".gitignore", self.repo / ".gitignore")
        wf_dir = self.repo / ".github/workflows"
        wf_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted((ROOT / ".github/workflows").glob("*.yml")):
            shutil.copy2(src, wf_dir / src.name)
        (target / "fixture_validator.py").write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "if os.environ.get('FIXTURE_VALIDATOR_FAIL') == '1':\n"
            "    print('fixture validator forced failure', file=sys.stderr)\n"
            "    sys.exit(1)\n"
            "print('fixture validator pass')\n",
            encoding="utf-8",
        )
        (target / "fixture_privacy_audit.py").write_text(
            "#!/usr/bin/env python3\n"
            "import json\n"
            "print(json.dumps({\n"
            "  'ref': 'candidate', 'privacy_status': 'A',\n"
            "  'blocker_summary': 'No unapproved personal email in commit metadata.',\n"
            "  'authors_masked': {}, 'committers_masked': {},\n"
            "  'blob_findings': {'secrets_count': 0,\n"
            "                    'users_files_at_ref_outside_experiments': 0,\n"
            "                    'legacy_handle_files_at_ref': []},\n"
            "}))\n",
            encoding="utf-8",
        )

    def _write_policy(self, protected_spec):
        actual_policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        if self.use_real_validator:
            validators = [{
                "name": "publication",
                "command": ["python3", "tools/release/validate_publication.py",
                            "--version", "{version}", "--candidate", "{candidate}"],
            }]
            required_kinds = ["unittest_results", "final_validation"]
        else:
            validators = [{"name": "fixture",
                           "command": ["python3", "tools/release/fixture_validator.py"]}]
            required_kinds = ["unittest_results", "final_validation"]
        policy = {
            "schema_version": "1.0.0",
            "repository": "fixture/FORTHBrain",
            "remote": "origin",
            "expected_remote_urls": ["../remote.git"],
            "candidate_branch_patterns": ["main", "development/*", "release/*"],
            "protected_untracked": protected_spec,
            "author": {"name": "Fixture Owner",
                       "email": "121869+fixture@users.noreply.github.com"},
            "release_notes": {
                "full": "docs/releases/{version}.md",
                "github": "docs/releases/github-release-{version}.md",
                "evidence": "docs/releases/{version}.evidence.json",
            },
            "version_surfaces": ["README.md", "site/index.html", "site/README.md"],
            "workflows": {
                "pages": ".github/workflows/deploy-pages.yml",
                "release": ".github/workflows/create-github-release.yml",
            },
            "pinned_actions": actual_policy["pinned_actions"],
            "validators": validators,
            "production_paths": ["src/"],
            "archive_milestones": {},
            "original_review_manifest": None,
            "immutable_refs": {},
            "privacy_audit_script": "tools/release/fixture_privacy_audit.py",
            "privacy_scan_baseline": None,
            "required_evidence_kinds": required_kinds,
            "site_url": "https://example.invalid/fixture/",
            "github_url": "https://example.invalid/fixture-repo",
        }
        (self.repo / "tools/release/release-policy.json").write_text(
            json.dumps(policy, indent=2) + "\n", encoding="utf-8"
        )

    def _write_candidate_materials(self):
        v = self.version
        (self.repo / "README.md").write_text(
            f"# Fixture FORTHBrain {v}\n\n[Release Notes](docs/releases/{v}.md)\n",
            encoding="utf-8",
        )
        (self.repo / "site").mkdir(exist_ok=True)
        (self.repo / "site/index.html").write_text(
            f"<!doctype html><html><body>Developer Preview {v}</body></html>\n",
            encoding="utf-8",
        )
        (self.repo / "site/README.md").write_text(f"Fixture website {v}\n", encoding="utf-8")
        rel = self.repo / "docs/releases"
        rel.mkdir(parents=True, exist_ok=True)
        (rel / f"{v}.md").write_text(f"# FORTHBrain {v} Release Notes\n\nFixture notes.\n",
                                     encoding="utf-8")
        (rel / f"github-release-{v}.md").write_text(f"# FORTHBrain {v}\n\nFixture release body.\n",
                                                     encoding="utf-8")
        evidence = self.repo / "experiments/fixture"
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "regression-results.json").write_text(json.dumps({
            "schema_version": "1.0.0",
            "discovered": 10, "passed": 10, "failed": 0, "errors": 0,
            "skipped_total": 0, "exit_status": 0,
            "all_discovered_passed_no_skips": True,
        }, indent=2) + "\n", encoding="utf-8")
        (evidence / "final-validation.json").write_text(json.dumps({
            "schema_version": "1.0.0",
            "all_passed": True, "failures": [], "head": self.base_commit,
        }, indent=2) + "\n", encoding="utf-8")
        manifest = {
            "schema_version": "1.0.0",
            "version": v,
            "validated_content_commit": self.base_commit,
            "recorded_validation_commit": self.base_commit,
            "production_scope": ["src/"],
            "evidence": [
                {"kind": "unittest_results", "path": "experiments/fixture/regression-results.json"},
                {"kind": "final_validation", "path": "experiments/fixture/final-validation.json"},
            ],
        }
        (rel / f"{v}.evidence.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                                encoding="utf-8")

    def create_tag(self, tag, commit, push=False, local=True):
        if local:
            git(self.repo, "tag", "-a", tag, "-m", f"Fixture {tag}", commit)
        else:
            # Create an annotated tag object directly in the bare remote.
            env = dict(os.environ)
            env["GIT_AUTHOR_NAME"] = "Fixture Owner"
            env["GIT_AUTHOR_EMAIL"] = "121869+fixture@users.noreply.github.com"
            env["GIT_COMMITTER_NAME"] = "Fixture Owner"
            env["GIT_COMMITTER_EMAIL"] = "121869+fixture@users.noreply.github.com"
            subprocess.run(["git", "--git-dir", str(self.remote), "tag", "-a", tag,
                            "-m", f"Fixture {tag}", commit], env=env, check=True)
        if push:
            git(self.repo, "push", "origin", f"refs/tags/{tag}:refs/tags/{tag}")

    def release_cmd(self, target, version=None, env=None):
        cmd = ["make", "-s", "-C", str(self.repo), target]
        if version is not None:
            cmd.append(f"VERSION={version}")
        return run(cmd, cwd=self.repo, env=env, check=False)

    def snapshot_refs(self):
        local = self.repo
        remote = self.remote
        return {
            "local_main": git_out(local, "rev-parse", "refs/heads/main"),
            "local_branch": git_out(local, "rev-parse", "--abbrev-ref", "HEAD"),
            "local_tags": sorted(
                t for t in git_out(local, "tag", "-l").splitlines() if t.strip()
            ),
            "remote_refs": git_out(remote, "show-ref").splitlines(),
            "protected": sorted(
                str(p.relative_to(self.repo)) for p in self.repo.rglob("*")
                if p.is_file() and any(
                    str(p.relative_to(self.repo)).startswith(rel + "/")
                    for rel in self.protected_files
                )
            ),
        }

    def assert_no_publication(self, before, version=None):
        after = self.snapshot_refs()
        if before != after:
            raise AssertionError(
                "failed preflight changed local or remote refs:\n"
                f"before={before}\nafter={after}"
            )

    def cleanup(self):
        self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.cleanup()


class TestSemVer(unittest.TestCase):
    def test_01_valid_semver_tags_and_precedence(self):
        chain = [
            "v0.1.0-alpha.2", "v0.1.0-alpha.10", "v0.1.0-beta.1", "v0.1.0-rc.1",
            "v0.1.0", "v0.1.1", "v1.0.0-alpha.1", "v1.0.0-alpha.beta",
            "v1.0.0-beta", "v1.0.0-beta.2", "v1.0.0-beta.11", "v1.0.0-rc.1",
            "v1.0.0",
        ]
        for a, b in zip(chain, chain[1:]):
            self.assertEqual(compare(parse_tag(a), parse_tag(b)), -1, f"{a} < {b} expected")
        self.assertEqual(compare(parse_tag("v0.1.0-alpha.2"), parse_tag("v0.1.0-alpha.2")), 0)
        # Build metadata is valid but ignored for precedence.
        self.assertEqual(parse_tag("v1.0.0+build.7").is_prerelease, False)
        self.assertEqual(compare(parse_tag("v1.0.0+build.7"), parse_tag("v1.0.0")), 0)
        self.assertEqual(parse_tag("v0.1.0-alpha.2+sha.abc").is_prerelease, True)
        self.assertEqual(sort_tags(list(reversed(chain))), chain)

    def test_02_invalid_semver_tags_rejected(self):
        invalid = [
            "", "0.1.0", "v0.1", "v0.1.0.1", "v01.0.0", "v0.01.0", "v0.1.00",
            "v0.1.0-", "v0.1.0-alpha..1", "v0.1.0-alpha.01", "v0.1.0+",
            "v0.1.0+bad..meta", "v0.1.0 alpha", "vv1.0.0", "v-1.0.0",
        ]
        for tag in invalid:
            with self.subTest(tag=tag):
                with self.assertRaises(InvalidVersion):
                    parse_tag(tag)


class TestWorkflowConfiguration(unittest.TestCase):
    def test_03_actual_workflows_tag_only_and_configured(self):
        policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        for version in ("v0.1.0-alpha.2", "v0.1.0-beta.1", "v0.1.0-rc.1",
                        "v0.1.0", "v1.0.0"):
            self.assertEqual(check_workflow_configuration(ROOT, version, policy), [])
        for rel in (".github/workflows/deploy-pages.yml",
                    ".github/workflows/create-github-release.yml"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            parsed = parse_on_block(text)
            self.assertIn("push", parsed["events"])
            self.assertEqual(parsed["push_tags"], ["v*"])
            self.assertFalse(parsed["push_branches"])
            self.assertNotIn("release/v0", text)

    def test_04_branch_trigger_and_unpinned_action_are_rejected(self):
        policy = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory(prefix="wf-", dir=TEMP_BASE) as td:
            root = Path(td)
            wf = root / ".github/workflows"
            wf.mkdir(parents=True)
            for name in ("deploy-pages.yml", "create-github-release.yml"):
                shutil.copy2(ROOT / ".github/workflows" / name, wf / name)
            self.assertEqual(check_workflow_configuration(root, "v0.1.0-alpha.2", policy), [])
            text = (wf / "deploy-pages.yml").read_text(encoding="utf-8")
            text = text.replace(
                "  push:\n    tags:\n      - 'v*'",
                "  push:\n    branches:\n      - main\n    tags:\n      - 'v*'",
            )
            (wf / "deploy-pages.yml").write_text(text, encoding="utf-8")
            errors = check_workflow_configuration(root, "v0.1.0-alpha.2", policy)
            self.assertTrue(any("branch filters" in e for e in errors), errors)
            # Restore, then alter a pinned checkout SHA.
            shutil.copy2(ROOT / ".github/workflows/deploy-pages.yml", wf / "deploy-pages.yml")
            text = (wf / "deploy-pages.yml").read_text(encoding="utf-8").replace(
                policy["pinned_actions"]["checkout"], "0" * 40
            )
            (wf / "deploy-pages.yml").write_text(text, encoding="utf-8")
            errors = check_workflow_configuration(root, "v0.1.0-alpha.2", policy)
            self.assertTrue(any("missing pinned action" in e for e in errors), errors)


class TestReleasePreflightAndPublish(unittest.TestCase):
    def test_05_missing_version_via_make(self):
        with ReleaseFixture() as fx:
            before = fx.snapshot_refs()
            for target in ("release-check", "release"):
                proc = fx.release_cmd(target, version=None)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("VERSION is required", proc.stdout + proc.stderr)
                fx.assert_no_publication(before)
            proc = fx.release_cmd("release-check", version="")
            self.assertNotEqual(proc.returncode, 0)
            fx.assert_no_publication(before)

    def test_06_invalid_version(self):
        with ReleaseFixture() as fx:
            before = fx.snapshot_refs()
            for bad in ("0.1.0", "v0.1", "v0.1.0-alpha.01", "v0.1.0-", "v0.1.0+"):
                proc = fx.release_cmd("release-check", version=bad)
                self.assertNotEqual(proc.returncode, 0, bad)
                self.assertIn("FAIL", proc.stdout)
                fx.assert_no_publication(before)

    def test_07_existing_local_tag(self):
        with ReleaseFixture() as fx:
            fx.create_tag(fx.version, fx.base_commit, push=False, local=True)
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("already exists locally", proc.stdout)
            fx.assert_no_publication(before)

    def test_08_existing_remote_tag(self):
        with ReleaseFixture() as fx:
            fx.create_tag(fx.version, fx.base_commit, push=False, local=False)
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("already exists on remote", proc.stdout)
            fx.assert_no_publication(before)

    def test_09_version_precedence_and_appropriate_order(self):
        with ReleaseFixture(version="v0.1.0-alpha.2", existing_tag="v0.1.0-beta.1") as fx:
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("higher SemVer precedence", proc.stdout)
            fx.assert_no_publication(before)
        # alpha, beta, rc, stable are all accepted above an earlier alpha tag.
        for version in ("v0.1.0-alpha.2", "v0.1.0-beta.1", "v0.1.0-rc.1", "v0.1.0"):
            with self.subTest(version=version):
                with ReleaseFixture(version=version) as fx:
                    proc = fx.release_cmd("release-check", version)
                    self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_10_dirty_tracked_and_staged_files_block(self):
        with ReleaseFixture() as fx:
            (fx.repo / "src/engine.fs").write_text(": modified ;\n", encoding="utf-8")
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("tracked/staged", proc.stdout)
            fx.assert_no_publication(before)
        with ReleaseFixture() as fx:
            (fx.repo / "src/engine.fs").write_text(": staged ;\n", encoding="utf-8")
            git(fx.repo, "add", "src/engine.fs")
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("tracked/staged", proc.stdout)
            fx.assert_no_publication(before)

    def test_11_unexpected_untracked_blocks_and_protected_untracked_is_preserved(self):
        with ReleaseFixture() as fx:
            (fx.repo / "scratch.txt").write_text("unexpected\n", encoding="utf-8")
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("unexpected untracked", proc.stdout)
            fx.assert_no_publication(before)

        protected = {"experiments/protected:": {
            "note.md": b"protected data\n", "nested/inner.txt": b"nested\n",
        }}
        with ReleaseFixture(protected_files=protected) as fx:
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("Protected untracked material", proc.stdout)
            fx.assert_no_publication(before)
            # Protected material stays untracked and is never included in the release push.
            proc = fx.release_cmd("release", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertTrue((fx.repo / "experiments/protected:/note.md").is_file())
            tracked = git_out(fx.remote, "ls-tree", "-r", "--name-only", "refs/heads/main")
            self.assertNotIn("experiments/protected:", tracked)
            status = git_out(fx.repo, "status", "--porcelain", "--untracked-files=all")
            self.assertIn("?? experiments/protected:", status)

    def test_12_incorrect_remote_blocks(self):
        with ReleaseFixture() as fx:
            other = Path(fx._tmp.name) / "other.git"
            git(Path(fx._tmp.name), "init", "--bare", str(other))
            git(fx.repo, "remote", "set-url", "origin", "../other.git")
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("unexpected", proc.stdout.lower())
            self.assertIn("origin", proc.stdout)
            # No remote changes to the original fixture remote.
            self.assertEqual(before, fx.snapshot_refs())

    def test_13_divergent_main_blocks(self):
        with ReleaseFixture() as fx:
            git(fx.repo, "switch", "main")
            (fx.repo / "main-only.txt").write_text("remote-only commit\n", encoding="utf-8")
            git(fx.repo, "add", "main-only.txt")
            git(fx.repo, "commit", "-m", "divergent main")
            git(fx.repo, "push", "origin", "main:main")
            git(fx.repo, "switch", fx.candidate_branch)
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("divergent", proc.stdout.lower())
            fx.assert_no_publication(before)

    def test_14_missing_release_notes_blocks(self):
        with ReleaseFixture() as fx:
            rel = f"docs/releases/github-release-{fx.version}.md"
            (fx.repo / rel).unlink()
            git(fx.repo, "add", "-u", rel)
            git(fx.repo, "commit", "-m", "remove github release notes")
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("missing committed release material", proc.stdout)
            fx.assert_no_publication(before)

    def test_15_failed_publication_validator_blocks(self):
        with ReleaseFixture() as fx:
            env = dict(os.environ)
            env["FIXTURE_VALIDATOR_FAIL"] = "1"
            before = fx.snapshot_refs()
            for target in ("release-check", "release"):
                proc = fx.release_cmd(target, fx.version, env=env)
                self.assertNotEqual(proc.returncode, 0)
                out = proc.stdout + proc.stderr
                self.assertIn("validator fixture failed", out)
                fx.assert_no_publication(before)

    def test_16_stale_or_inapplicable_validation_evidence_blocks(self):
        with ReleaseFixture(use_real_validator=True) as fx:
            # Baseline passes with the real publication validator.
            proc = fx.release_cmd("release-check", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            # Production change after the recorded validated commit is stale.
            (fx.repo / "src/engine.fs").write_text(": unreviewed change ;\n", encoding="utf-8")
            git(fx.repo, "add", "src/engine.fs")
            git(fx.repo, "commit", "-m", "unreviewed production change")
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("unreviewed production-code changes", proc.stdout + proc.stderr)
            fx.assert_no_publication(before)
        with ReleaseFixture(use_real_validator=True) as fx:
            manifest_rel = f"docs/releases/{fx.version}.evidence.json"
            manifest = json.loads((fx.repo / manifest_rel).read_text(encoding="utf-8"))
            manifest["version"] = "v9.9.9"
            (fx.repo / manifest_rel).write_text(json.dumps(manifest, indent=2) + "\n",
                                                 encoding="utf-8")
            git(fx.repo, "add", manifest_rel)
            git(fx.repo, "commit", "-m", "inapplicable evidence manifest")
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("evidence manifest version", proc.stdout)
            fx.assert_no_publication(before)

    def test_17_successful_preflight_without_publication(self):
        with ReleaseFixture() as fx:
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn(f"Candidate commit: {fx.candidate}", proc.stdout)
            self.assertIn(f"Current local main: {fx.base_commit}", proc.stdout)
            self.assertIn(f"Proposed version: {fx.version}", proc.stdout)
            self.assertIn("non-publishing", proc.stdout)
            self.assertIn("No tags, merges, pushes, publications, or deployments were performed",
                          proc.stdout)
            fx.assert_no_publication(before)
            # Local tag absent; main unchanged; remote tag absent.
            self.assertEqual(git(fx.repo, "tag", "-l", fx.version, check=False).stdout.strip(), "")
            self.assertEqual(git_out(fx.repo, "rev-parse", "main"), fx.base_commit)
            self.assertEqual(git_out(fx.remote, "rev-parse", "refs/heads/main"), fx.base_commit)

    def test_18_successful_annotated_tag_and_atomic_push(self):
        with ReleaseFixture() as fx:
            proc = fx.release_cmd("release", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("publication succeeded", proc.stdout)
            self.assertIn("asynchronously", proc.stdout)
            self.assertIn("NOT yet confirmed", proc.stdout)
            # Local annotated tag and fast-forwarded main.
            self.assertEqual(git_out(fx.repo, "rev-parse", "main"), fx.candidate)
            self.assertEqual(git_out(fx.repo, "rev-parse", "--abbrev-ref", "HEAD"),
                             fx.candidate_branch)
            self.assertEqual(git_out(fx.repo, "cat-file", "-t", f"refs/tags/{fx.version}"), "tag")
            tag_obj = git_out(fx.repo, "rev-parse", f"refs/tags/{fx.version}")
            self.assertNotEqual(tag_obj, fx.candidate)
            self.assertEqual(
                git_out(fx.repo, "rev-parse", f"refs/tags/{fx.version}^{{commit}}"),
                fx.candidate,
            )
            # Remote has main + tag only (no release branch pushed).
            self.assertEqual(git_out(fx.remote, "rev-parse", "refs/heads/main"), fx.candidate)
            self.assertEqual(git_out(fx.remote, "rev-parse", f"refs/tags/{fx.version}"), tag_obj)
            self.assertEqual(
                git_out(fx.remote, "rev-parse", f"refs/tags/{fx.version}^{{commit}}"),
                fx.candidate,
            )
            remote_heads = git_out(fx.remote, "for-each-ref", "--format=%(refname)",
                                   "refs/heads").splitlines()
            self.assertEqual(remote_heads, ["refs/heads/main"])
            self.assertIn("/actions", proc.stdout)
            self.assertIn(f"/releases/tag/{fx.version}", proc.stdout)

    def test_19_failed_push_keeps_local_tag_and_gives_recovery(self):
        with ReleaseFixture() as fx:
            hook = fx.remote / "hooks/pre-receive"
            hook.write_text("#!/bin/sh\necho simulated-push-rejection >&2\nexit 1\n",
                            encoding="utf-8")
            hook.chmod(hook.stat().st_mode | stat.S_IXUSR)
            remote_before = git_out(fx.remote, "show-ref").splitlines()
            proc = fx.release_cmd("release", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("publication did NOT succeed", proc.stdout)
            self.assertIn("retained", proc.stdout)
            self.assertIn("git push --atomic", proc.stdout)
            self.assertIn("Do NOT force-push", proc.stdout)
            # Local main advanced and local annotated tag was NOT silently deleted/replaced.
            self.assertEqual(git_out(fx.repo, "rev-parse", "main"), fx.candidate)
            self.assertEqual(git_out(fx.repo, "cat-file", "-t", f"refs/tags/{fx.version}"), "tag")
            self.assertEqual(
                git_out(fx.repo, "rev-parse", f"refs/tags/{fx.version}^{{commit}}"),
                fx.candidate,
            )
            # Atomic push left remote exactly unchanged.
            self.assertEqual(git_out(fx.remote, "show-ref").splitlines(), remote_before)
            self.assertEqual(
                git(fx.remote, "rev-parse", "-q", "--verify", f"refs/tags/{fx.version}",
                    check=False).returncode,
                1,
            )

    def test_20_repeat_invocation_after_existing_release(self):
        with ReleaseFixture() as fx:
            proc = fx.release_cmd("release", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            after_release = fx.snapshot_refs()
            for target in ("release-check", "release"):
                again = fx.release_cmd(target, fx.version)
                self.assertNotEqual(again.returncode, 0)
                self.assertIn("already exists", again.stdout)
                fx.assert_no_publication(after_release)

    def test_21_checked_out_main_candidate_works(self):
        with ReleaseFixture(candidate_branch="main") as fx:
            before = fx.snapshot_refs()
            self.assertEqual(before["local_main"], fx.candidate)
            proc = fx.release_cmd("release-check", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            fx.assert_no_publication(before)
            proc = fx.release_cmd("release", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertEqual(git_out(fx.repo, "rev-parse", "main"), fx.candidate)
            self.assertEqual(git_out(fx.remote, "rev-parse", "refs/heads/main"), fx.candidate)

    def test_22_ineligible_branch_and_identity_remote_checks(self):
        with ReleaseFixture(candidate_branch="research/not-releasable") as fx:
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("not an eligible release candidate branch", proc.stdout)
            fx.assert_no_publication(before)
        with ReleaseFixture() as fx:
            git(fx.repo, "config", "user.email", "personal@example.invalid")
            before = fx.snapshot_refs()
            proc = fx.release_cmd("release-check", fx.version)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("git_author_identity", proc.stdout)
            fx.assert_no_publication(before)


class TestWorkflowValidateAndGitHubRelease(unittest.TestCase):
    def test_23_workflow_validate_tag_commit_and_latest_guard(self):
        with ReleaseFixture() as fx:
            proc = fx.release_cmd("release", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            ok = run(
                [sys.executable, str(fx.repo / "tools/release/workflow_validate.py"),
                 "--mode", "pages", "--tag", fx.version,
                 "--ref", f"refs/tags/{fx.version}", "--ref-type", "tag",
                 "--repo", str(fx.repo), "--expected-sha", fx.candidate,
                 "--require-latest"],
                cwd=fx.repo, check=False,
            )
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
            # A newer semantic tag on the remote blocks deploying the older tag.
            git(fx.repo, "tag", "-a", "v0.1.0-alpha.3", "-m", "newer", fx.candidate)
            git(fx.repo, "push", "origin", "refs/tags/v0.1.0-alpha.3")
            blocked = run(
                [sys.executable, str(fx.repo / "tools/release/workflow_validate.py"),
                 "--mode", "pages", "--tag", fx.version,
                 "--ref", f"refs/tags/{fx.version}", "--ref-type", "tag",
                 "--repo", str(fx.repo), "--expected-sha", fx.candidate,
                 "--require-latest"],
                cwd=fx.repo, check=False,
            )
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("refusing to deploy", blocked.stdout)
            # Non-tag refs, invalid tags, and exact-commit mismatches fail validation.
            for tag, ref, sha, needle in (
                (fx.version, "refs/heads/main", fx.candidate, "tag ref"),
                ("bad-tag", "refs/tags/bad-tag", fx.candidate, "invalid release tag"),
                (fx.version, f"refs/tags/{fx.version}", "1" * 40, "does not match triggering commit"),
            ):
                res = run(
                    [sys.executable, str(fx.repo / "tools/release/workflow_validate.py"),
                     "--mode", "release", "--tag", tag, "--ref", ref,
                     "--ref-type", "tag" if ref.startswith("refs/tags/") else "branch",
                     "--repo", str(fx.repo), "--expected-sha", sha],
                    cwd=fx.repo, check=False,
                )
                self.assertNotEqual(res.returncode, 0, needle)
                self.assertIn(needle, res.stdout + res.stderr)

    def _write_gh_stub(self, bindir: Path, behavior: dict):
        log = bindir / "gh-calls.jsonl"
        state = bindir / "gh-state.json"
        state.write_text(json.dumps(behavior), encoding="utf-8")
        gh = bindir / "gh"
        gh.write_text(
            "#!/usr/bin/env python3\n"
            "import json, os, sys\n"
            "log = os.path.join(os.path.dirname(__file__), 'gh-calls.jsonl')\n"
            "statep = os.path.join(os.path.dirname(__file__), 'gh-state.json')\n"
            "with open(log, 'a') as f: f.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "state = json.load(open(statep))\n"
            "args = sys.argv[1:]\n"
            "if args[:2] == ['release', 'view']:\n"
            "    if state.get('existing'):\n"
            "        print(json.dumps({'tagName': args[2], 'isPrerelease': state.get('prerelease', False),\n"
            "                          'isDraft': False, 'url': 'https://example.invalid/release'}))\n"
            "        sys.exit(0)\n"
            "    print('release not found', file=sys.stderr); sys.exit(1)\n"
            "if args[:2] == ['release', 'create']:\n"
            "    if state.get('create_fail'):\n"
            "        print('creation failed', file=sys.stderr); sys.exit(1)\n"
            "    state['existing'] = True; json.dump(state, open(statep, 'w'))\n"
            "    print('https://example.invalid/release/created'); sys.exit(0)\n"
            "print('unexpected gh call', file=sys.stderr); sys.exit(2)\n",
            encoding="utf-8",
        )
        gh.chmod(gh.stat().st_mode | stat.S_IXUSR)
        return gh, log, state

    def test_24_github_release_idempotent_and_prerelease_flags(self):
        with tempfile.TemporaryDirectory(prefix="gh-", dir=TEMP_BASE) as td:
            bindir = Path(td)
            notes = bindir / "notes.md"
            notes.write_text("# FORTHBrain v0.1.0\n", encoding="utf-8")
            for version, expected_pre in (
                ("v0.1.0-alpha.2", True), ("v0.1.0-beta.1", True),
                ("v0.1.0-rc.1", True), ("v0.1.0", False), ("v1.0.0", False),
            ):
                sub = bindir / version
                sub.mkdir()
                gh, log, state = self._write_gh_stub(sub, {"existing": False})
                notes.write_text(f"# FORTHBrain {version}\n", encoding="utf-8")
                res = run(
                    [sys.executable, str(TOOLS_DIR / "github_release.py"),
                     "--tag", version, "--notes-file", str(notes),
                     "--repo", "ripter/FORTHBrain", "--gh", str(gh)],
                    cwd=ROOT, check=False,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                calls = [json.loads(x) for x in log.read_text().splitlines()]
                creates = [c for c in calls if c[:2] == ["release", "create"]]
                self.assertEqual(len(creates), 1)
                create = creates[0]
                self.assertIn("--verify-tag", create)
                self.assertIn("--notes-file", create)
                self.assertNotIn("--clobber", create)
                self.assertEqual("--prerelease" in create, expected_pre, version)
                # Repeat invocation against the now-existing release is a no-op success.
                before = log.read_text()
                res2 = run(
                    [sys.executable, str(TOOLS_DIR / "github_release.py"),
                     "--tag", version, "--notes-file", str(notes),
                     "--repo", "ripter/FORTHBrain", "--gh", str(gh)],
                    cwd=ROOT, check=False,
                )
                self.assertEqual(res2.returncode, 0, res2.stdout + res2.stderr)
                new_calls = [json.loads(x) for x in log.read_text()[len(before):].splitlines() if x.strip()]
                self.assertTrue(new_calls and new_calls[-1][:2] == ["release", "view"])
                self.assertFalse(any(c[:2] == ["release", "create"] for c in new_calls))

    def test_25_github_release_creation_failure_reports_nonzero(self):
        with tempfile.TemporaryDirectory(prefix="ghfail-", dir=TEMP_BASE) as td:
            bindir = Path(td)
            notes = bindir / "notes.md"
            notes.write_text("# FORTHBrain v0.1.0-rc.1\n", encoding="utf-8")
            gh, _, _ = self._write_gh_stub(bindir, {"existing": False, "create_fail": True})
            res = run(
                [sys.executable, str(TOOLS_DIR / "github_release.py"),
                 "--tag", "v0.1.0-rc.1", "--notes-file", str(notes),
                 "--repo", "ripter/FORTHBrain", "--gh", str(gh)],
                cwd=ROOT, check=False,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("creation failed", res.stdout + res.stderr)

    def test_26_optional_status_is_read_only_and_checks_tag_identity(self):
        with ReleaseFixture() as fx:
            before = fx.snapshot_refs()
            res = run(["make", "-s", "-C", str(fx.repo), "release-status",
                       f"VERSION={fx.version}", "RELEASE_STATUS_ARGS=--offline"],
                      cwd=fx.repo, check=False)
            self.assertNotEqual(res.returncode, 0)
            fx.assert_no_publication(before)
            proc = fx.release_cmd("release", fx.version)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            after_release = fx.snapshot_refs()
            res = run(["make", "-s", "-C", str(fx.repo), "release-status",
                       f"VERSION={fx.version}", "RELEASE_STATUS_ARGS=--offline"],
                      cwd=fx.repo, check=False)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            data = json.loads(res.stdout)
            self.assertTrue(data["tag_identity_matches"])
            self.assertEqual(data["problems"], [])
            fx.assert_no_publication(after_release)


if __name__ == "__main__":
    unittest.main()
