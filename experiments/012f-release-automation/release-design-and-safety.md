# 012F — Release Design and Safety Decisions

## 1. Permanent release model

- `main` = latest integrated development; `development/*` = feature work;
  `research/*` = experimental research; `release/*` = optional preparation or
  maintenance branches; `v*` semantic-version tags = official immutable releases.
- Release branches are optional and are **not** pushed or required by the release
  automation. Branch pushes never trigger website deployment.
- Tag format is full SemVer 2.0.0 after `v`:
  `vMAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`. Prerelease identifiers follow
  SemVer validation/precedence (numeric identifiers compare numerically, numeric
  sort below alphanumeric, stable sorts above prerelease, build metadata ignored
  for precedence). Build metadata is accepted and validated; a second tag with
  equal precedence is rejected by the strictly-greater preflight rule.
- No version-specific workflow triggers, job guards, or environment rules are
  required after initial setup.

## 2. Candidate and publication semantics

- The release candidate is always the exact `HEAD` of the checked-out branch;
  the branch must match `main`, `development/*`, or `release/*`. Detached HEAD
  and `research/*` are rejected. The tooling never auto-selects another commit.
- `make release-check VERSION=...` is strictly non-publishing: it may fetch
  remote branch refs (`--no-tags`, never creating local tags) but performs no
  tag creation, merge, main update, push, publication, or deployment.
- `make release VERSION=...` repeats all checks immediately before publishing,
  captures the validated candidate SHA, fast-forwards local `main` via a
  compare-and-swap `git update-ref` (no checkout switch, no force), creates an
  annotated tag at that exact SHA, verifies `main` and the peeled tag match the
  candidate, and atomically pushes only `refs/heads/main` and
  `refs/tags/<VERSION>`. It never uses force, rebase, history rewrite, blanket
  staging, tag replacement, or branch/tag deletion.
- If the atomic push fails, publication is reported as **not succeeded**. The
  local annotated tag and `main` are retained (never silently deleted or
  replaced) and recovery instructions tell the owner to inspect remote refs and,
  only if remote `main` is still an ancestor and the remote tag does not exist,
  repeat the same atomic push. `--atomic` leaves remote refs unchanged on
  rejection.
- Repeated invocation for an existing local/remote tag fails preflight without
  changes.

## 3. Preflight checks and safety rationale

| Area | Decision / check |
|---|---|
| Version | Explicit `VERSION`; SemVer 2.0 validation; absent locally and remotely; strictly greater precedence than all existing local/remote tag versions; descends from latest remote published semantic tag; default branch tag consistency (local/remote tag identity equal). |
| Candidate | Full committed SHA resolved from `HEAD`; eligible branch; branch tip equals candidate; no tracked or staged modifications. |
| Untracked | Unexpected untracked material (non-ignored) blocks publication. The pre-existing colon directory `experiments/012a-adversarial-public-review:/` is explicitly configured with expected file count and SHA-256 fingerprint; if present/matching it is reported, preserved, never staged, and verified absent from remote trees after tests. Changed or tracked protected material blocks. |
| Remote | `origin` fetch/push URLs must equal the configured intended public `ripter/FORTHBrain` repository (accepting canonical SSH/HTTPS forms); branch refs refreshed with `--prune --no-tags`; `ls-remote` gives authoritative tags; immutable alpha.1 branch/tag object and peeled tag verified locally and remotely. |
| Fast-forward | Candidate must descend from both local `main` and fetched remote `main`; remote-tracking `origin/main` must match `ls-remote`; divergent main blocks (never force/rebase). |
| Identity | Repo-local `user.name`/`user.email` must be `Chris Richards <121869+ripter@users.noreply.github.com>`; candidate author/committer metadata must not use personal email domains. |
| Materials | Matching `docs/releases/<VERSION>.md`, `docs/releases/github-release-<VERSION>.md`, and `docs/releases/<VERSION>.evidence.json` committed at the candidate; notes mention version; active version surfaces consistent (only the requested version token); README links the release notes. |
| Evidence | Manifest identifies `validated_content_commit` and `recorded_validation_commit` (both ancestors of candidate; validated ancestor of recorded); `production_scope` exactly matches policy engine/runtime/test paths; `git diff` over production paths from validated content commit to candidate must be empty; required evidence kinds (`unittest_results`, `raw_log`, `numerical_equivalence`, `qwen27b_parity`, `qwen27b_server`, `final_validation`, `archive_integrity`) must exist committed and pass field-level checks. |
| Publication validators | Policy-configured `tools/release/validate_publication.py` (materials/evidence/archives/privacy/workflow configuration) and shared `tools/release/validate_site.py` (site artifact rules reused from the Pages workflow plus active Markdown links). |
| Archives | Historical milestone commits under `experiments/` compared path-by-path/mode/blob against the candidate tree (no rewrites); original adversarial-review manifest digests; protected fingerprint; immutable published refs. |
| Privacy | Existing `experiments/011b-public-presentation/scripts/privacy-audit.py` full-history audit must return status A, zero secrets, zero developer home paths outside `experiments/`, no legacy handle; plus focused scan of all tracked files changed since published alpha.1 baseline for personal emails, developer paths, secrets, local username/hostname. |
| Workflows | Both workflows tag-only (`on.push.tags: ['v*']`, no branch filter/pull_request); pinned checkout/configure/upload/deploy actions preserved (checkout pin shared by release workflow); Pages permissions and concurrency preserved; exact-commit checkout; site-only artifact; tag validation/latest-tag guard; idempotent release creation without overwrite/delete; YAML syntax parsed with Ruby when available. |

## 4. GitHub Actions design

- **Pages workflow** (`deploy-pages.yml`): trigger `push.tags: ['v*']` plus
  `workflow_dispatch` that fails validation for any non-tag ref. `validate_and_stage`
  checks out `github.sha`, runs `workflow_validate.py --mode pages --require-latest`
  (tag SemVer, exact remote tag/commit, matching notes, highest remote semantic tag
  guard), runs shared `validate_site.py`, configures Pages, uploads strictly
  `site/`. `deploy` job (needs validate) deploys the artifact to `github-pages`.
  Existing action pins and permissions (`contents: read`, `pages: write`,
  `id-token: write`) are unchanged. Concurrency group `pages`,
  `cancel-in-progress: false`. Older-tag re-run after a newer tag is published
  fails validation and cannot overwrite the newer website; workflow concurrency
  serializes runs and a pending run in a concurrency group is replaced by the
  latest queued run, while the highest-tag guard provides version ordering
  independent of queue order.
- **Release workflow** (`create-github-release.yml`): same tag-only triggers and
  validation (`--mode release`), job-scoped `contents: write` using built-in
  `GITHUB_TOKEN` passed as `GH_TOKEN` (no new secret), concurrency group
  `github-releases` cancel false. `github_release.py` uses preinstalled `gh` CLI:
  - if `gh release view <tag>` succeeds, exits 0 without modifying anything;
  - otherwise calls `gh release create <tag> --verify-tag --title FORTHBrain <tag>
    --notes-file docs/releases/github-release-<tag>.md [--prerelease]`;
  - `--prerelease` is added iff the SemVer tag has a prerelease component;
  - `--verify-tag` prevents creating a missing tag; never uses `--clobber` or
    edit/delete; concurrent create race is re-checked idempotently.
- Both workflows are recoverable/repeatable via GitHub re-run or guarded tag-only
  manual dispatch; invalid tags or branch refs fail before publication steps.

## 5. Evidence reuse and scope

- `012E` full regression (`380/380`, zero fails/errors/skips) and bounded 27B
  complete-logit/server validation remain applicable because policy production
  paths (engine runtime, existing tests, tools/cli/server, bench, assets,
  license/notices) are unchanged from validated content commit
  `538a53b0e5be31954578bc9f4d5ab64db26ba410`.
- `012F` changes are release infrastructure, docs, site, workflows, cost data,
  release materials, and the new archive; no existing engine/test file changed
  and no engine regression was required.
- `experiments/012e-alpha2-release-preparation/` and all earlier archives are
  byte/mode unchanged; original adversarial-review digests and protected colon
  directory fingerprint remain unchanged.
- `012E` confirmed cost `$0.51` was recorded by updating the existing `012E`
  ledger row (no second row, no double counting): tracked since `008E` `$225.33`,
  metered lower bound `$311.78`, domain `$67.40`, combined subtotal `$379.18`.
  No cost was invented for `012F` (recorded as unknown/null, excluded).
