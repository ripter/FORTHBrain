# 012F — Automated Tag-Based Release Infrastructure

**Verdict: complete — reusable tag-based release infrastructure committed; `v0.1.0-alpha.2` ready for owner publication.**

| | |
|---|---|
| Repository | `~/dev/FORTHBrain-public` |
| Working branch | `development/012-adversarial-review-remediation` |
| Starting commit | `8c67cf518db1219cbc5ad4b2c262355df53d7e9f` (`012E` final validation/archive record) |
| Final candidate commit | The commit containing this finalized `REPORT.md`; local `release/v0.1.0-alpha.2` was fast-forwarded to it (exact hash reported in the assignment completion message). |
| Published refs preserved | `main`, `release/v0.1.0-alpha.1`, annotated `v0.1.0-alpha.1` tag object and peeled commit all unchanged at `00cc7b73dc85ee37de948a1273708928ffdbb232` / `24609968c5a12da944995e32b018a2608746b084`. |
| Alpha.2 state | No `v0.1.0-alpha.2` tag created; nothing pushed, merged into `main`, published, deployed, or announced. |
| Model identity | DeepSeek Flash Latest (`~deepseek/deepseek-flash-latest`) via OpenRouter/OpenCode; no Claude/Anthropic models, subagents, or local advisors. |
| Costs | Owner-confirmed `012E` charge `$0.51` recorded by updating the existing `012E` ledger row (no duplicate): tracked since `008E` **`$225.33`**, metered lower bound **`$311.78`**, domain `$67.40`, combined **`$379.18`**. No cost invented for `012F` (recorded unknown/null, excluded). |
| Live deployment | **Not claimed.** The production website/remote deployment was untouched; no live GitHub Pages deployment or release workflow run was triggered. |

## 1. Objective and result

Replaced version-specific release deployment references with a permanent,
reusable semantic-version tag release process:

```sh
make release-check VERSION=v0.1.0-alpha.2   # read-only preflight
make release       VERSION=v0.1.0-alpha.2   # owner-authorized publication
make release-status VERSION=v0.1.0-alpha.2  # optional read-only status
```

The owner needs one command (`make release VERSION=...`) to validate the exact
checked-out candidate, create the annotated version tag, publish the
appropriate refs atomically, initiate website deployment, and create the
corresponding GitHub Release. No per-version modification of GitHub Actions or
deployment environment rules is required after initial configuration.

## 2. Permanent release policy and artifacts

- **Policy documentation:** [`docs/releasing.md`](../../docs/releasing.md),
  updated [`AGENTS.md`](../../AGENTS.md) and
  [`PUBLICATION-CHECKLIST.md`](../../PUBLICATION-CHECKLIST.md).
  Conventions: `main` = integrated development; `development/*` = feature work;
  `research/*` = experimental research; `release/*` = optional preparation/
  maintenance; `v*` tags = official immutable releases. Release branches are
  no longer required for website deployment. Supported tags are SemVer 2.0
  `vMAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]` with proper precedence
  (`alpha < beta < rc < stable`, numeric identifiers compared numerically, build
  metadata ignored for precedence, never lexicographic sorting).
- **Release interface:** root [`Makefile`](../../Makefile) +
  [`tools/release/`](../../tools/release/):
  - `semver.py` — SemVer 2.0 validation/precedence.
  - `release_common.py` — shared policy, Git, fingerprint helpers.
  - `workflow_config.py` — tag-only workflow/pin/permission/concurrency checks
    (optional Ruby stdlib YAML syntax parse).
  - `validate_site.py` — shared static-site publication validator (reuses the
    prior inline Pages workflow rules plus active Markdown link checks; used by
    both the workflow and preflight).
  - `validate_publication.py` — release materials/version consistency, evidence
    manifest and production-scope freshness, historical archive integrity,
    original-review digests, protected untracked fingerprint, immutable refs,
    full-history privacy audit + changed-file privacy scan, workflow config.
  - `workflow_validate.py` — tag/ref/SemVer, exact remote tag-to-commit,
    matching release notes, and Pages highest-published-tag guard.
  - `github_release.py` — idempotent `gh release create --verify-tag` from
    matching notes; `--prerelease` for prerelease versions; no overwrite/delete.
  - `release.py` — `check` / `release` / optional `status`; atomic push of only
    `refs/heads/main` + `refs/tags/<VERSION>`; failed-push recovery text retains
    local tag; never force/rebase/rewrite/blanket-stage/replace/delete.
  - `release-policy.json` — repository/remote URL allowlist, candidate branch
    patterns, protected untracked path/fingerprint, author identity, release
    materials/evidence kinds, production paths, archive milestones, immutable
    refs, validator commands.
- **GitHub Actions:** modified
  [`.github/workflows/deploy-pages.yml`](../../.github/workflows/deploy-pages.yml)
  to `on.push.tags: ['v*']` with guarded tag-only `workflow_dispatch`; added
  [`.github/workflows/create-github-release.yml`](../../.github/workflows/create-github-release.yml).
  Validation runs before any publication step; Pages checks out `github.sha`,
  checks tag SemVer/exact commit/highest remote SemVer (older tags cannot
  overwrite newer releases), preserves existing pinned actions and permissions,
  uploads only `site/`, uses non-cancelling concurrency; release workflow uses
  job-scoped `contents: write`/built-in token, creates prereleases correctly,
  and leaves existing releases untouched. No new secrets/external dependencies.
- **Per-release alpha.2 materials:** added
  [`docs/releases/v0.1.0-alpha.2.evidence.json`](../../docs/releases/v0.1.0-alpha.2.evidence.json)
  naming validated content commit `538a53b0e5be31954578bc9f4d5ab64db26ba410`,
  recorded validation commit `8c67cf5…`, production scope, and 012E regression/
  27B evidence; updated active release notes, GitHub release body, README,
  site pages, announcements, history/AI-development/FAQ/costs, and
  `site/README.md`/`CONTRIBUTING.md` to document the tag-based process and new
  cost totals. Branding and substantive release claims preserved.
- **One-time GitHub setup:** `github-pages` environment deployment rule **Ref
  type: Tag**, pattern **`v*`** (not a branch rule; remove old per-release branch
  rules); Pages Source `GitHub Actions`; recommended `v*` tag ruleset
  restricting updates/deletions and Release immutability; no new secrets.
  Exact steps in [`docs/releasing.md`](../../docs/releasing.md),
  [`PUBLICATION-CHECKLIST.md`](../../PUBLICATION-CHECKLIST.md), and
  [`owner-quickstart.md`](owner-quickstart.md).

## 3. Validation evidence

- **Focused regression tests:** `26` tests passed (`OK`, exit status 0,
  `24.344 s`), using disposable local Git repositories and a local bare remote
  with real `make`/release tooling and a stubbed `gh` CLI only for GitHub
  Release idempotency. Raw log:
  [`raw/focused-test-output.log`](raw/focused-test-output.log); structured
  results: [`focused-test-results.json`](focused-test-results.json).
  Covered: missing/invalid versions; existing local/remote tags; SemVer
  precedence and alpha/beta/rc/stable handling; dirty tracked/staged files;
  unexpected untracked blocking; approved protected untracked preservation and
  exclusion from remote tree; incorrect remote; divergent main; missing release
  notes; failed validator; stale/inapplicable production evidence; successful
  non-publishing preflight; annotated tag + atomic push to disposable remote
  (`main`+tag only); failed-push recovery retaining local tag with remote
  unchanged; repeat invocation after existing release; eligible main candidate
  and ineligible research branch; author identity; workflow tag-only config,
  exact-commit and latest-tag guards; GitHub Release prerelease flags and
  idempotency; optional read-only status.
- **Workflow validation:** [`workflow-validation.json`](workflow-validation.json)
  — both workflow files parse as valid YAML (Ruby stdlib), trigger only `push.tags: ['v*']`
  (plus guarded tag-only dispatch; no branch filters/hardcoded release branch),
  all four existing action pins preserved in Pages workflow (checkout pin also
  in release workflow), Pages permissions preserved, `path: site` only,
  policy configuration errors: none.
- **Archive integrity:** [`archive-integrity.json`](archive-integrity.json) —
  historical milestone trees checked `2,662` (alpha.1), `2,677` (012A),
  `2,685` (012B), `2,772` (012C completion), `2,825` (012D), `2,879` (012E)
  paths with zero blob/mode mismatches; all 10 original adversarial-review
  document digests match the 012A manifest; protected untracked colon directory
  fingerprint `e9405ad1…24128` unchanged (12 files, 0 tracked); immutable
  published alpha.1 branch/tag and `main` unchanged at `00cc7b7…`.
- **Production source proof:** production scope (`src/`, `architectures/`,
  `backends/`, `chat/`, `forthbrain.fs`, `cli.fs`, `server.fs`, `tools/cli/`,
  `tools/server/`, `tools/bench-pids.py`, `bench/`, `assets/`, `tests/`,
  `LICENSE`, `THIRD_PARTY_NOTICES.md`) had zero changes from validated content
  commit `538a53b…` and no existing test file changed. `012E` 380/380 regression
  and bounded 27B numerical/server evidence remain applicable (see
  [`../012e-alpha2-release-preparation/REPORT.md`](../012e-alpha2-release-preparation/REPORT.md)
  and evidence manifest). Release infrastructure tests live under
  `tools/release/tests/`, not the engine suite.
- **Final validation:** [`final-validation.json`](final-validation.json) —
  all checks pass (workflow validation, archive integrity, production source
  unchanged, cost ledger arithmetic/surface synchronization, release
  documentation). Cost ledger `docs/development-costs.json` byte-identical to
  `site/data/development-costs.json`; 012E updated `$0.51` without duplicate
  row; 012F unknown/null excluded.
- **Design/safety decisions:** [`release-design-and-safety.md`](release-design-and-safety.md).
- **Pre-publication installer/preflight verification:** `make release-check
  VERSION=v0.1.0-alpha.2` was run on the clean final candidate after commit
  (local/remote read-only preflight; no tag/main update/push/deploy) and passed;
  exact preflight output is reported in the assignment completion message.
  Nothing was published.

## 4. Alpha.2 candidate state and owner publication

Local `release/v0.1.0-alpha.2` was advanced by ordinary fast-forward to the
final `012F` commit on `development/012-adversarial-review-remediation`.
`main` remains at `00cc7b7…` (fast-forwardable to the candidate); alpha.1 tag
and branch remain untouched; no alpha.2 tag exists.

Owner publishes with:

```sh
cd ~/dev/FORTHBrain-public
git switch release/v0.1.0-alpha.2
make release-check VERSION=v0.1.0-alpha.2   # read-only readiness
make release VERSION=v0.1.0-alpha.2         # publication (owner-authorized)
make release-status VERSION=v0.1.0-alpha.2  # after async hosted workflows
```

Release readiness (preflight pass), publication (atomic push success), and
hosted deployment (asynchronous Pages/Release workflow success and visibly
updated website) are distinct; hosted success must be verified after publishing.

## 5. Deliverables in this archive

`REPORT.md` · `release-design-and-safety.md` · `owner-quickstart.md` ·
`focused-test-results.json` · `workflow-validation.json` ·
`archive-integrity.json` · `final-validation.json` · `raw/focused-test-output.log` ·
`probes/validate_012f.py`.

## 6. Completion checks

- Explicit-path staging only; protected untracked directory never staged.
- No force-push, rebase, history rewrite, blanket staging, tag replacement, or
  automatic branch/tag deletion performed.
- No production publication, tag creation, push, merge into `main`, deployment,
  or announcement performed.
- Temporary test directories under `build/tmp/012f/tests/` were disposable and
  removed; `build/tmp/012f/` remains gitignored scratch only.
- No assignment-owned background processes were started.
