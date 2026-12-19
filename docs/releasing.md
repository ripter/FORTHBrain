# FORTHBrain Release Policy & Tag-Based Release Process

This document defines the permanent release conventions and the owner-facing
release commands established by assignment `012F`. No per-version modification of
GitHub Actions workflows or GitHub deployment environment rules is required
after the one-time configuration below.

## 1. Permanent branch, tag, and version policy

| Ref / pattern | Purpose |
|---|---|
| `main` | Latest integrated development; fast-forwarded to each validated release candidate during publication. |
| `development/*` | Feature development branches (eligible release candidates when checked out). |
| `research/*` | Experimental research branches (never release candidates). |
| `release/*` | Optional release preparation or maintenance branches (not required for deployment). |
| `v*` tags | Official immutable releases. Published tags are never moved, deleted, or reused by release automation. |

Supported release tags are `v` followed by a SemVer 2.0.0 version:

```text
vMAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]
```

Examples: `v0.1.0-alpha.2`, `v0.1.0-beta.1`, `v0.1.0-rc.1`, `v0.1.0`, `v1.0.0`.
Numeric prerelease identifiers compare numerically (`alpha.2 < alpha.10`);
numeric identifiers sort below alphanumeric identifiers; a stable release sorts
above all prereleases of the same core version; build metadata is validated but
ignored for precedence. Preflight requires the requested version to have strictly
higher SemVer precedence than every existing local/remote version tag and to
descend from the latest published remote semantic tag. Lexicographic sorting is
never used.

`release/*` branches are optional. Website deployment is triggered only by
official `v*` version tags.

## 2. Per-release materials

A release candidate must contain committed, consistent materials for the exact
requested version:

- `docs/releases/<VERSION>.md` — full release notes.
- `docs/releases/github-release-<VERSION>.md` — GitHub Release body created by
  the tag-triggered release workflow.
- `docs/releases/<VERSION>.evidence.json` — machine-readable evidence manifest
  naming the validated content commit, recorded validation commit, production
  scope (must match release-policy `production_paths`), and evidence files/kinds
  (`unittest_results`, `raw_log`, `numerical_equivalence`, `qwen27b_parity`,
  `qwen27b_server`, `final_validation`, `archive_integrity`).
- Active version surfaces (`README.md`, `site/index.html`, `site/README.md`)
  must reference only the requested version and `README.md` must link
  `docs/releases/<VERSION>.md`.

Historical release notes and experiment archives are never rewritten.

## 3. Release readiness, publication, and hosted deployment

These are distinct states:

1. **Release readiness** — `make release-check VERSION=...` passes against the
   checked-out committed candidate. No tags, merges, pushes, publications, or
   deployments occur.
2. **Publication** — `make release VERSION=...` passes all checks, creates the
   annotated tag, fast-forwards local `main`, and atomically pushes `main` plus
   the new tag to the verified public remote. Publication does not yet prove the
   website or GitHub Release are live.
3. **Hosted deployment** — the tag-triggered GitHub Actions runs complete
   successfully and the public website visibly shows the version / the GitHub
   Release exists. These run asynchronously after publication and must
   subsequently succeed; `make release-status` checks them read-only.

## 4. Candidate selection and owner commands

The selected candidate is always the **exact current `HEAD` commit** of the
checked-out branch. The branch must be `main`, `development/*`, or `release/*`
(`research/*` and detached HEAD are rejected). The tooling never silently
selects another commit or requires a version-specific release branch.

```bash
# Read-only, non-publishing preflight
make release-check VERSION=v0.1.0-alpha.2

# Publish the exact validated candidate (owner execution is authorization;
# no interactive prompt)
make release VERSION=v0.1.0-alpha.2

# Optional read-only status: local/remote tag identity, GitHub Release,
# Pages/release workflow runs, and visible website version
make release-status VERSION=v0.1.0-alpha.2
```

`make release-check` and `make release` require `VERSION` explicitly and print a
summary with the candidate commit, local/remote `main`, proposed version,
validation results, and intended operations. Preflight performs (and `release`
repeats immediately before publishing):

- semantic-version validation/absence as a local or remote tag and appropriate
  precedence relative to existing tags;
- eligible branch and unambiguous committed candidate; clean tracked/staged
  working tree; unexpected untracked files block publication, while the
  explicitly documented protected untracked directory
  (`experiments/012a-adversarial-public-review:/`) is fingerprint-verified,
  preserved, and never staged/pushed;
- verified remote URL is the intended public `ripter/FORTHBrain` repository;
  refreshed remote references; both local and remote `main` can fast-forward to
  the candidate; published/immutable references intact; latest published tag is
  an ancestor;
- privacy-compliant Git author identity (`Chris Richards` /
  `121869+ripter@users.noreply.github.com`) and no personal email domain in the
  candidate commit metadata;
- matching release notes, evidence manifest, active version consistency,
  required publication validators (`validate_publication.py` and
  `validate_site.py`), correctly scoped evidence and proof that no production
  path in the manifest scope changed after the recorded validation commit;
- historical archive integrity, original adversarial-review manifest digests,
  protected untracked fingerprint, publication privacy checks, and tag-only
  workflow configuration for the requested tag.

`make release` then:

1. captures the exact validated candidate commit;
2. fast-forwards local `main` to that candidate with a compare-and-swap update
   (never force; the checked-out branch is not switched);
3. creates the annotated tag `VERSION` at that exact commit;
4. verifies local `main` and the peeled tag resolve to the candidate;
5. atomically pushes **only** `refs/heads/main` and `refs/tags/<VERSION>` with
   `git push --atomic` (no force, rebase, history rewrite, blanket staging, tag
   replacement, or deletion of branches/tags).

On success it prints the GitHub Actions, GitHub Release, and public website
URLs and notes that hosted deployment and GitHub Release creation are
asynchronous and must subsequently succeed.

**Failed push recovery:** if the atomic push fails, the command aborts nonzero
and reports that publication did **not** succeed. The local annotated tag and
local `main` are retained (never silently deleted/replaced). Inspect remote
refs with `git ls-remote`; do not force-push or delete/recreate the tag. If
remote `main` is still an ancestor of the candidate and the remote tag does not
exist, repeat only the atomic push command printed by the tool; otherwise stop
and reconcile manually. Repeating `make release` for an already-published tag
fails preflight (existing local/remote tag) without modifying anything.

## 5. GitHub Actions workflows

- `.github/workflows/deploy-pages.yml` triggers on `push.tags: ['v*']` (and
  guarded `workflow_dispatch`, which rejects non-tag refs/branches). It checks
  out the exact triggering commit, validates the semantic-version tag, exact
  tag/commit identity, matching release notes, and that the tag is the highest
  semantic version published on the remote; it then runs the shared
  `tools/release/validate_site.py`, uploads only `site/`, and deploys to the
  `github-pages` environment. Existing immutable action pins and permissions
  (`contents: read`, `pages: write`, `id-token: write`) are preserved, and
  concurrency (`group: pages`, `cancel-in-progress: false`) plus the
  highest-tag guard prevents an older release from accidentally overwriting a
  newer public release. Ordinary pushes to `main`, `development/*`, `research/*`,
  or `release/*` never deploy.
- `.github/workflows/create-github-release.yml` also triggers only on
  `push.tags: ['v*']` (plus guarded tag-only dispatch), validates the tag,
  exact commit, and matching `docs/releases/github-release-<VERSION>.md`, and
  calls `tools/release/github_release.py` with job-scoped `contents: write` and
  the built-in `GITHUB_TOKEN` (no extra secret). It creates a release from the
  matching notes file with `--verify-tag`; prerelease versions are marked
  `--prerelease`, stable versions are not. If a release for the tag already
  exists it is left completely untouched, so repeated runs cannot duplicate
  releases or overwrite unrelated historical releases.

## 6. One-time GitHub repository configuration (owner)

These settings are configured **once**; no future release needs new rules or
workflow edits:

1. **GitHub Pages source:** Repository **Settings -> Pages -> Build and
   deployment -> Source** = **GitHub Actions** (already required for alpha.1;
   custom domain `forthbrain.org` and DNS remain unchanged).
2. **Deployment environment tag rule:** Repository **Settings -> Environments ->
   `github-pages` -> Deployment branches and tags**:
   - Add a deployment rule with **Ref type: Tag** (not Branch) and **name
     pattern `v*`**; click **Add rule** and save.
   - Remove old per-release branch rules (such as `release/v0.1.0-alpha.1` or
     `release/v0.1.0-alpha.2`); they are no longer needed and must not be
     extended for each future release.
3. **Recommended immutable-tag protection:** create a repository tag ruleset
   (or legacy tag protection rule) targeting `v*` that restricts tag updates
   and deletions, and consider GitHub's Release immutability setting. This
   enforces the "published tags are never moved/deleted/reused" policy in
   addition to the automation checks.
4. **GitHub Actions:** Actions are already enabled for alpha.1. No new secrets
   or paid dependencies are needed. The release workflow declares job-level
   `contents: write` using the built-in `GITHUB_TOKEN`; repository settings may
   keep the default read-only workflow permission because workflow/job
   permission declarations grant the required write scope. If an organization
   or repository policy blocks write permissions, allow repository workflows to
   request `contents: write`. The release workflow is available for manual
   tag-only re-runs once its file is on `main` (the atomic release push updates
   `main` and the tag together); existing tag-triggered runs can also be
   re-run from **Actions**.

The exact alpha.2 owner publication commands are in
[`PUBLICATION-CHECKLIST.md`](../PUBLICATION-CHECKLIST.md) and
`experiments/012f-release-automation/owner-quickstart.md`.

## 7. Implementation and focused tests

Release tooling lives under `tools/release/` with repository policy
`tools/release/release-policy.json` and root `Makefile` targets. Focused
regression tests use disposable local repositories and a disposable local bare
remote (never the production remote):

```bash
python3 -m unittest discover -s tools/release/tests -p 'test_*.py' -v
```
