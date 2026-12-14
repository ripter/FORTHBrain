# 011E — Finding Resolution Matrix

Per-finding corrections applied on `release/v0.1.0-alpha.1` and the validation evidence for each.
See [`REPORT.md`](REPORT.md) for the summary and [`benchmark-claims-erratum.md`](benchmark-claims-erratum.md)
for the benchmark-specific erratum.

---

## C-1 — Unsupported 0.8B benchmark figures (material, bounded)

**Finding (011D):** the published `155.3` vs `45.3 tok/s` (and FORTHBrain decode `68.5 tok/s`)
`Qwen3.5-0.8B` CARD-prefill comparison is not traceable to any archived measurement. The cited
`009I.6.R` file records FORTHBrain 0.8B CARD prefill of `176.51–276.76 tok/s` (not `45.3`) and
contains **no** `llama.cpp` 0.8B measurement at all. The ≈`3.4×` ratio matches only the superseded,
explicitly `HISTORICAL` `009I.4D` pair (`626.84` vs `182.75 tok/s`, `W3` `55`-token, `nw=8`, `B=8`).

**Correction applied:**

1. **README.md** — removed `155.3` / `45.3` / `68.5`; replaced with the qualitative small-model
   limitation plus the archived historical `009I.4D` pair, explicitly marked historical and not
   re-measured; retained "FORTHBrain does not claim general superiority."
2. **docs/benchmarks.md** — item rewritten to the same corrected statement, with the archived
   `009I.6.R` FORTHBrain-only CARD range (`176.51–276.76 tok/s`, `--gemm r002 --elem native`
   `275.89 tok/s`, decode `71.56–82.82 tok/s`) and an explicit pointer to this erratum.
3. **docs/faq.md** — bullet corrected to the qualitative + historical statement.
4. **docs/releases/v0.1.0-alpha.1.md** and **docs/releases/github-release-v0.1.0-alpha.1.md** —
   counter-example bullets corrected.
5. **docs/announcements/** (`general-announcement.md`, `reddit-r-forth.md`, and their
   `ready-to-post/` copies; `bluesky-thread.md` and `ready-to-post/bluesky-thread.txt`) — corrected.
6. **site/** (`benchmarks.html` figcaption + bullet, `faq.html`, `index.html` link text,
   `site/assets/benchmark-27b-memory-and-08b-contrast.svg` right panel) — corrected; the SVG now
   plots the archived historical `009I.4D` values (`626.84` / `182.75`) at a `700 tok/s` scale with
   explicit "HISTORICAL (009I.4D)" labels and corrected source notes.
7. **assets/charts/benchmark-27b-memory-and-08b-contrast.svg** — synchronized byte-identical with
   the `site/assets` copy.

**Validation:**

- `grep` across all active publication surfaces (`README.md`, `docs/**/*.{md,txt}`,
  `site/**/*.{html,svg}`, `assets/charts/*.svg`) for `155.3|45.3 tok|68.5 tok` returns **only**
  historical experiment archives (011A/011B/011C/011D), which are intentionally preserved, plus the
  erratum's own correction record. No active surface still publishes the unsupported figures.
- The retained ≈`3.4×` is traceable to `experiments/009i4d-batched-prefill/complete-model-benchmarks.json`
  (`qwen35_0_8b_w3_55.b8.prefill_tok_per_s = 182.75`; `pinned_llama_cpp_comparison...W3_batch_prefill.prefill_tok_per_s = 626.84`)
  and is explicitly identified as the historical `009I.4D` comparison.
- The 27B headline claims (011A, verified in 011D) were **not** modified.

---

## C-2 — Ledger completeness (011D entry missing)

**Correction applied:**

- `docs/development-costs.json`: appended
  `011d-independent-publication-review` (MiniMax-M4, OpenRouter, purpose "Independent final
  publication verification", duration "27 minutes, 2 seconds", `reported_cost: 1.55`,
  `cost_basis: incremental`, `included_in_lower_bound: true`, `verification_status: owner_reported`,
  outcome `B`). Summary updated: `tracked_metered_api_since_008e_usd: 219.54`,
  `documented_non_overlapping_metered_lower_bound_usd: 305.99`,
  `documented_combined_expenditure_subtotal_usd: 373.39`.
- `docs/development-costs.md`: summary, category A, ledger table (new `011D` row; subtotal rows),
  and accounting rules updated to `$219.54` / `$305.99` / `$373.39`.
- `site/data/development-costs.json`: synced byte-identical to `docs/development-costs.json`.
- `site/ai-development.html`, `site/index.html`, `site/faq.html`, `README.md`, `docs/faq.md`,
  both release notes, all announcements (draft + ready-to-post), and `PUBLICATION-CHECKLIST.md`
  updated to the new totals.
- `experiments/011c-final-publication-preparation/scripts/validate-release-011c.py`: cost assertions
  updated to the 011D-inclusive totals so the harness stays authoritative.

**Validation:** arithmetic recomputed (`215.43 + 2.56 + 1.55 = 219.54`;
`86.45 + 219.54 = 305.99`; `305.99 + 67.40 = 373.39`); `cmp` confirms `docs/development-costs.json`
== `site/data/development-costs.json`; `validate-release-011c.py` PASS. The `011E` session cost is
**not** recorded or estimated (owner will supply it separately). Existing exclusions and
unknown-cost qualifications (`008`–`008D`, `009I.6.R`, subscriptions, local compute, hardware,
electricity, human time; `is_complete_project_cost: false`) are preserved.

---

## D-1 — GitHub Actions Node 20 runtime (bounded)

**Finding:** all four pinned actions resolved to `node20`, which GitHub removed from runners on
2026-09-23; such actions are force-run on Node 24 with deprecation warnings.

**Correction applied** (`.github/workflows/deploy-pages.yml`), verified against the official
releases and action manifests (including composite-action dependencies):

| Action | Old pin (runtime) | New pin (immutable SHA) | Runtime |
|---|---|---|---|
| `actions/checkout` | `@v4` (`node20`) | `@fbc6f3992d24b796d5a048ff273f7fcc4a7b6c09` (`v5.1.0`) | `node24` |
| `actions/configure-pages` | `@v5` (`node20`) | `@45bfe0192ca1faeb007ade9deae92b16b8254a0d` (`v6.0.0`) | `node24` |
| `actions/upload-pages-artifact` | `@v3` (composite → `upload-artifact@v4`, `node20`) | `@fc324d3547104276b827a68afc52ff2a11cc49c9` (`v5.0.0`, composite → `upload-artifact@v7.0.0`, `node24`) | `node24` |
| `actions/deploy-pages` | `@v4` (`node20`) | `@368f82528645a54fb793d4d04e342629a3f51346` (`v5.0.1`) | `node24` |

**Validation:**

- GitHub Releases API confirmed the tags and dates: `checkout v5.1.0/v6.1.0/v7.0.1`,
  `configure-pages v6.0.0`, `upload-pages-artifact v5.0.0`, `deploy-pages v5.0.1`, all stable.
- `action.yml` for each pinned tag inspected: `runs.using = node24` for `checkout`, `configure-pages`,
  and `deploy-pages`; `upload-pages-artifact@v5.0.0` is a composite action whose
  `actions/upload-artifact@bbbca2ddaa5d8feaa63e36b76fdaad77386f024f # v7.0.0` step runs `node24`.
- `git ls-remote` confirmed each pinned SHA is the tag commit (immutable).
- Least-privilege permissions (`contents: read`, `pages: write`, `id-token: write`), deployment of
  `site/` only, static-site validation, branch guard, concurrency, and the absence of secrets and
  third-party setup scripts are all retained unchanged.
- See [`deployment-workflow-validation.md`](deployment-workflow-validation.md) for details.

---

## D-2 / D-3 — Deployment sequencing (bounded)

**Findings:** (D-2) prepared DNS instructions configured Namecheap site records before the custom
domain was added to the repository — GitHub's guidance is the reverse (add the custom domain to the
site first, then point DNS). (D-3) GitHub Pages must be enabled (Source = GitHub Actions) before the
workflow can deploy; the first push alone does not make the website live.

**Correction applied:**

- `PUBLICATION-CHECKLIST.md` restructured into three phases — **Before the push** (review, GitHub
  identity privacy, empty repository creation, account-level domain verification with the actual
  GitHub-generated `_github-pages-challenge-ripter` TXT record), **Push** (preflight, annotated tag,
  atomic push of `main`, `release/v0.1.0-alpha.1`, and the tag), **After the push** (Pages Source =
  GitHub Actions; `github-pages` environment restriction; initial deployment or rerun; **custom
  domain assignment before** Namecheap DNS; Namecheap `A`/`AAAA`/`CNAME`; HTTPS provisioning and
  Enforce HTTPS; final verification) — plus a Finish phase (GitHub Release, announcements).
- `final-publication-preflight.md` (this archive) encodes the same corrected order, explicitly
  noting that Pages must be enabled and the workflow run or rerun confirmed before the custom domain
  is set, and that DNS records are added only after the custom domain is saved on the repository.
- Future release deployments are automatic once account-level verification and repository Pages
  configuration are complete (push the next `release/v*` branch; bump `on.push.branches` and the
  environment rule for that branch).

**Validation:** compared against the current official GitHub Pages documentation
(`Managing a custom domain for your GitHub Pages site` — "add your custom domain to your GitHub
Pages site before configuring your custom domain with your DNS provider"; `Configuring a publishing
source` — Source = GitHub Actions; Enforce HTTPS availability up to 24 h). No remote settings were
configured; no workflow was triggered.

---

## H-1 — Historical sanitization counts (documentation accuracy)

**Finding:** 011C prose (`experiments/011c-final-publication-preparation/REPORT.md`,
`git-metadata-remediation.md`) states `2,431/3,139` byte-identical and `708` sanitized; the
machine-readable `history-equivalence-validation.json` and the independent 011D recount give
`2,424 / 715`.

**Correction applied:**

- Explicit erratum added in [`benchmark-claims-erratum.md`](benchmark-claims-erratum.md) (§2).
- The 011C historical archives are **preserved unchanged** (per assignment: preserve historical
  experiment archives). No active documentation (`README.md`, `docs/`, `site/`) relied on the
  incorrect figures — verified by `grep`.
- Independent verified findings retained and restated: `220/220` mapped commits, zero unauthorized
  historical changes, all `5,272` changed lines accounted for, all `9,590` replacement spans
  accounted for, all `141` non-text artifacts structurally inspected.

**Validation:** `history-equivalence-review.json` (`tip_comparison.paths: 3139`,
`byte_identical_files: 2424`, `sanitized_files: 715`) and the 011C machine-readable
`history-equivalence-validation.json` (`tree_blobs_byte_identical: 2424`,
`tree_blobs_sanitized: 715`) agree. The audited historical snapshot
(`b1125bee…`, tip comparison `3,139` paths) is distinguished from the final publication commit,
which adds the 011D/011E release-verification records.

---

## P-1 — Binary-artifact coverage gap (advisory, closed by 011D)

**Finding:** the 011C audit disclosed that "96 large binary or compressed blobs" were excluded from
text regex scanning; 011D established the true scope was **141** non-text blobs and structurally
inspected all of them.

**Resolution:** documented in [`benchmark-claims-erratum.md`](benchmark-claims-erratum.md) §3 and in
`REPORT.md` §4. The independent 011D audit coverage now includes all `141` blobs (85 gzip, 23 PNG,
18 raw `.bin`, 13 mixed `.out`, 2 ICO) with zero metadata/personal content, and the residual
limitation (opaque numeric payloads cannot be proven free of every conceivable personal encoding) is
recorded. No new sanitization process was repeated; no Git history was rewritten.

---

## P-2 — Placeholder-dependent path assertions (advisory, corrected)

**Finding:** `tests/test_config_portability_011a.py` and the Pages workflow asserted only the absence
of the anonymized placeholder string `/Users/<user>`, so a newly introduced real developer path
would not be detected.

**Correction applied:**

- `tests/test_config_portability_011a.py::test_01_no_developer_paths_outside_experiments` now runs
  `git grep -l -E "/Users/[A-Za-z0-9]" -- ':!experiments/'`, which detects real developer home paths
  while still allowing the placeholder form and documentation ellipses.
- `.github/workflows/deploy-pages.yml` inline HTML validation now asserts
  `not re.search(r"/users/[a-z0-9]", low)` for each `site/*.html` (placeholder form still allowed).

**Validation:** `python3 -m unittest tests.test_config_portability_011a` → PASS (3/3). The workflow
inline validation is executed locally against `site/*.html` and passes.
