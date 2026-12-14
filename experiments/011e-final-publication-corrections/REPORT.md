# FORTHBrain — 011E: Final Publication Corrections

**Working model:** DeepSeek V4 Flash Latest (OpenRouter), per the runtime model catalog at execution
time. No Claude or Anthropic model or subagent was used. **Scope:** correction-only resolution of the
bounded findings from the completed 011D independent publication review, and finalization of the
initial public release candidate. No research, optimization, benchmark, or privacy-audit campaign was
conducted; the 27B model was never loaded; no remote workflow, push, tag, DNS, or publication action
was executed.

---

## 1. Repository State at Start

| Reference | Expected | Observed | Result |
|---|---|---|---|
| `main` (`~/dev/FORTHBrain-public`) | `b1125bee8b68767a780e06926e232ba93b22080f` | identical | PASS |
| `release/v0.1.0-alpha.1` | `b4ee36a023e139e64485275475eefe4046613b4e` | identical | PASS |
| Private `~/dev/FORTHBrain` | untouched | unchanged (read-only throughout) | PASS |
| R002 worktree | untouched | unchanged (read-only throughout) | PASS |

All work was performed on `release/v0.1.0-alpha.1` in `~/dev/FORTHBrain-public`.

---

## 2. Finding Resolution Summary

| Finding | Severity | Resolution |
|---|---|---|
| **C-1** | Material, bounded | Unsupported 0.8B figures (`155.3` / `45.3` / `68.5 tok/s`, `009I.6.R` attribution) removed from every active publication surface; replaced with the archived historical `009I.4D` `W3` pair (`626.84` vs `182.75 tok/s`, ≈`3.4×`, explicitly historical, not re-measured) plus the qualitative small-model limitation. Erratum recorded. |
| **C-2** | Ledger completeness | `011D` entry appended to `docs/development-costs.json` (MiniMax-M4, OpenRouter, USD 1.55, outcome B); summary totals updated to `$219.54` / `$305.99` / `$373.39`; ledger + website copies reconciled; narrative surfaces updated. |
| **D-1** | Bounded | All four GitHub Pages actions pinned to current stable Node 24 releases by immutable commit SHA with readable version comments (`checkout@v5.1.0`, `configure-pages@v6.0.0`, `upload-pages-artifact@v5.0.0`, `deploy-pages@v5.0.1`). Verified manifests and composite dependencies. |
| **D-2** | Bounded | Corrected sequencing: custom domain is assigned on the repository **before** Namecheap site DNS records are added; account-level TXT verification stays pre-push. Owner checklist and preflight updated. |
| **D-3** | Sequencing | Documented that GitHub Pages must be enabled (Source = GitHub Actions) before the workflow can deploy; the first push alone does not make the website live. |
| **H-1** | Documentation accuracy | Explicit erratum added; verified independent counts (`3,139` paths, `2,424` byte-identical, `715` sanitized) confirmed; historical 011C archives preserved unchanged; no active documentation relied on the incorrect figures. |
| **P-1** | Advisory | Independent 011D binary-blob coverage (all `141` non-text blobs) documented as closing the 011C gap; residual limitations recorded. |
| **P-2** | Advisory | Placeholder-only path assertions replaced with real-path regexes in the portability test and the Pages workflow validation. |

---

## 3. Deliverables

- [`finding-resolution-matrix.md`](finding-resolution-matrix.md) — per-finding correction and evidence.
- [`benchmark-claims-erratum.md`](benchmark-claims-erratum.md) — explicit erratum for the 0.8B figures
  and the 011C tip-file counts.
- [`deployment-workflow-validation.md`](deployment-workflow-validation.md) — action version research,
  pin verification, and local workflow/artifact validation.
- [`final-publication-preflight.md`](final-publication-preflight.md) — exact owner-facing preflight,
  tag, and atomic publication commands against the finalized commit.

---

## 4. Bounded Verification Performed

- `tests.test_config_portability_011a` — PASS (3/3), including the P-2 regex hardening.
- `validate-release-011c.py --repo .` — PASS (cost assertions updated to the 011D-inclusive totals;
  workflow pin assertions updated to the Node 24 SHAs).
- `python3 -m unittest tests.test_activation_demo_011a tests.test_portable_startup_011a` — PASS
  (unchanged code paths; production source untouched).
- Static site validation (workflow-identical inline checks) — PASS: required pages present, `site/`
  ↔ `docs/` cost-JSON parity, all `site/**/*.svg` parse, allowed extensions only, no
  `gmail.com`/real `/Users/<name>`/analytics/CDN/fonts, all referenced local assets exist.
- Bluesky post lengths ≤ 300 chars — PASS (9 posts).
- Deployment workflow YAML parsed and structure verified locally; no remote workflow was triggered.
- Final privacy scan of newly introduced content and intended publication references — PASS
  (no private email, developer path, hostname, legacy handle, or credential introduced).

---

## 5. Finalized Branch State

All corrections are committed on `release/v0.1.0-alpha.1`. `main` is fast-forwarded to the finalized
release commit (valid fast-forward; `main` was an ancestor). The dedicated release branch is retained.

- Finalized release commit: the tip of `release/v0.1.0-alpha.1` (exact SHA recorded in the 011E
  completion report delivered to the owner).
- `release/v0.1.0-alpha.1` == `main` at assignment completion.

The owner must attach the tag `v0.1.0-alpha.1` to the finalized release commit (the tip of
`release/v0.1.0-alpha.1`). Tag creation was intentionally left to the owner; verify with
`git rev-parse release/v0.1.0-alpha.1` before tagging.

---

## 6. Overall Verdict

**A — Ready for owner publication after documented account-level prerequisites.**

All material 011D findings are resolved with explicit evidence; public claims are supported;
deployment instructions are correctly ordered; the workflow references supported actions; the
website and documentation costs agree; approved branding is unchanged; existing production inference
code is unchanged.
