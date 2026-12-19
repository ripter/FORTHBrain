# 012E — Publication preflight for `v0.1.0-alpha.2`

> **Status: not executed against any remote.** Nothing was pushed, tagged,
> published, deployed, or announced by the preparation agent.

## 1. Candidate and topology

- Starting commit: `777688f64e6f66cbf54cd1753ab4fe618c598848` (`012D`).
- Release candidate: tip of local branch `release/v0.1.0-alpha.2` (the commit
  containing `REPORT.md`); exact SHA is also resolved by
  `git rev-parse release/v0.1.0-alpha.2`.
- Historical references verified unchanged: `main` and
  `release/v0.1.0-alpha.1` and annotated tag `v0.1.0-alpha.1^{}` all resolve to
  `00cc7b73dc85ee37de948a1273708928ffdbb232`; tag object unchanged.
- Topology is fast-forward only: alpha.1 → 012A → 012B → 012C → 012D → 012E.
  No alpha.2 tag exists; no force push is needed.

## 2. Validation performed

Run from the repository root with the documented ARM64 Gforth 1.0.2 environment:

```sh
python3 experiments/012e-alpha2-release-preparation/probes/validate_012e_release.py
python3 experiments/012e-alpha2-release-preparation/probes/archive_integrity.py
```

Machine-readable results:

- [`final-validation.json`](final-validation.json) — all checks pass:
  archive integrity, production-source non-change, relative links/assets,
  README/site consistency, benchmark arithmetic/wording, cost ledger arithmetic,
  release-note/announcement accuracy and Bluesky character limits, Pages workflow
  configuration, new-material privacy scan, and validation evidence presence.
- [`archive-integrity.json`](archive-integrity.json) — historical milestone trees
  under `experiments/` byte/mode-identical; ten original adversarial review
  documents match manifest digests; protected colon staging directory unchanged;
  published alpha.1 refs/tag unchanged.
- [`regression-results.json`](regression-results.json) — full discovered regression
  suite with all three supported models configured; no unmet prerequisites.
- [`27b-validation-results.json`](27b-validation-results.json) and
  [`27b-server-validation.json`](27b-server-validation.json) — bounded 27B
  complete-logit and production-server validation.
- [`numerical-equivalence-results.json`](numerical-equivalence-results.json) —
  combined small-model and 27B numerical preservation results.
- [`final-claims-validation.md`](final-claims-validation.md) — claim-family
  verification summary.
- [`expenditure-reconciliation.md`](expenditure-reconciliation.md) — cost ledger
  arithmetic and exclusions (`$311.27` metered AI lower bound + `$67.40` domain =
  `$378.67` combined subtotal, cutoff `2026-12-19`).

## 3. GitHub Pages deployment assessment

`.github/workflows/deploy-pages.yml` will deploy from the intended pushed branch:

- `on.push.branches` contains `release/v0.1.0-alpha.2`.
- The `validate_and_stage` job guard explicitly accepts
  `refs/heads/release/v0.1.0-alpha.2` (as well as release branches generally).
- The validation step still checks required pages, exact docs/site cost-ledger
  parity, SVG XML parsing, allowed artifact extensions, privacy patterns, and
  local asset/route resolution; the artifact upload remains strictly `path: site`.
- All four actions remain pinned to the verified Node 24 commit SHAs; least-privilege
  permissions are unchanged.

**Remaining manual GitHub action:** update **Settings → Environments →
`github-pages` → Deployment branches and tags** to add/allow
`release/v0.1.0-alpha.2`. If the environment still permits only alpha.1, the
deployment job will be blocked. Confirm **Settings → Pages → Build and deployment →
Source = GitHub Actions** (already configured for alpha.1). No new DNS records are
needed if the `forthbrain.org` custom domain/HTTPS setup was completed for alpha.1.

After a successful deployment: create the GitHub Release from tag
`v0.1.0-alpha.2` using `docs/releases/github-release-v0.1.0-alpha.2.md`, then post
the ready-to-post announcements manually.

## 4. Guarded owner commands

The exact guarded commands to finalize `main` (fast-forward only), create the
annotated `v0.1.0-alpha.2` tag, and atomically push the three intended references
are in [`owner-release-instructions.md`](owner-release-instructions.md) and
`PUBLICATION-CHECKLIST.md`. They use `git push --atomic` with only `main`,
`release/v0.1.0-alpha.2`, and the new tag; no force push, no `--all`/`--mirror`,
and no changes to the alpha.1 remote branch/tag.
