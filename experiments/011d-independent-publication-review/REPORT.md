# FORTHBrain — 011D: Independent Final Publication Verification

**Reviewer model:** MiniMax-M4 (`openrouter/minimax/minimax-m4`), verified from the runtime model
catalog at review time. No Claude or Anthropic model or subagent was used; no subagents were spawned.
**Scope:** Independent verification of the sanitized public release candidate before owner-authorized
publication. No development, optimization, publication, DNS, or announcement activity was performed.

---

## 1. Repository State Verified at Review Start

| Repository | Expected | Observed | Result |
|---|---|---|---|
| Private archival `~/dev/FORTHBrain` (`main`, `release/v0.1.0-alpha.1`) | `2e8ec092ec0724f5172a999e333e0efbc2513c88` | identical | PASS |
| Public candidate `~/dev/FORTHBrain-public` (`main`, `release/v0.1.0-alpha.1`) | `b1125bee8b68767a780e06926e232ba93b22080f` | identical | PASS |
| R002 worktree `~/dev/.worktrees/FORTHBrain/r002` | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | identical | PASS |
| Archival bundle SHA-256 | `d18939348bc8dea479a5356cf4ac7965cab06f007a6ccc8ba484a1ec218ad323` | identical | PASS |
| Bundle heads | `main`, `release/v0.1.0-alpha.1`, `r001`, `r002`, `origin/main`, `HEAD`, r002 worktree `HEAD` | identical | PASS |

The private repository and the R002 worktree were read only; both are unchanged at review end
(same HEAD, same untracked recovery drafts, same byte-identical SHA-256 digests).

---

## 2. Separate Assessments

### 2.1 Historical and scientific integrity — **A**

Independently recomputed against both repositories (not taken from the 011C reports):

- **220/220** mapped pre-finalization commits exist in both repositories; **0** topology, author/
  committer timestamp, commit-message, path-set, or file-mode discrepancies.
- **221** reachable public commits (220 mapped + 1 synchronized finalization commit).
- Author/committer identity: **218** owner commits remapped to the authorized public identity;
  **2** independent-reviewer commits preserved verbatim. All 221 commits are unsigned.
- Tree comparison across **all 220** commit pairs: **263,900** identical blob instances and
  **71,396** changed blob instances; **852** distinct changed blob versions in history.
- Tip (`C_EXPORT` → `P_EXPORT`): **3,139** paths, **2,424** byte-identical, **715** sanitized.
- **Deterministic transformation replay:** every one of the **5,272** changed lines
  (**9,590** replacement spans) is explained by an enumerated authorized replacement rule;
  **0** unauthorized spans. All replacements fall into owner-authorized categories
  (OS account name 9,284; unrelated local model filenames 193; unrelated desktop process/app
  entries 65; legacy handle identifiers 22; local MCP helper 14; local hostname 8; local
  Downloads directory 5; masked personal email 3; unrelated local config filename 2; shell
  snapshot filename 1).
- **Zero binary blobs were modified**; all 141 binary/compressed blobs are byte-identical to the
  private originals.
- At the release tip, only **3** non-archive files differ from the original, all benign
  (`.github/workflows/deploy-pages.yml`, `bench/run-gguf-bench.py` docstring,
  `tests/test_config_portability_011a.py` needle). **No production Forth/ARM64/C source file at
  the tip differs from the original.**
- Scientific content preserved: benchmark values, model identities and SHA-256 digests (SmolLM2
  digest recomputed and matched), hardware/OS fields, test outcomes, failed experiments, errata,
  and independent reviews are unchanged. All changed files re-validated (JSON, Python AST, SVG XML,
  CSV, `bash -n`) with **0** failures.
- **Finding H-1 (documentation accuracy, bounded):** the 011C `REPORT.md` and
  `git-metadata-remediation.md` state `2,431/3,139` byte-identical and `708` sanitized files. The
  machine-readable `history-equivalence-validation.json` and this independent recount both give
  **2,424 / 715**. The mapping itself is correct; only the two prose figures are wrong.
- **Finding H-2 (minor):** the synchronized finalization commit's author/committer timestamps
  differ by 34 seconds between the two repositories (it was created separately in each). Its
  message, parent mapping, and tree are otherwise equivalent.

### 2.2 Publication privacy — **A** (within documented coverage; see §2.6 for residual uncertainty)

Independent full-history scan of **all** reachable objects — 221 commits, 1,197 trees, 3,736 blobs —
including commit headers, commit messages, tree entry names, text blobs, and every binary blob both
raw and (for gzip) decompressed:

- **0** occurrences of the private email address, the masked private email form, the OS account
  name, the legacy Codeberg handle, or the private machine hostname — anywhere, including inside
  compressed and binary content.
- **0** secrets/credentials of any recognized pattern; **0** private prompts or conversation
  transcripts (all prompt-like markers are the project's own chat-feature strings).
- **8** distinct email addresses remain, all public/benign (authorized public Git identity,
  reviewer noreply identity, `git@github.com`, `security@forthbrain.org`, documentation examples).
- **0** non-anonymized `/Users/<name>` paths (the only matches are literal `/Users/...`
  documentation ellipses); **0** non-anonymized `.local` hostnames; **0** non-loopback IP addresses.
- **0** PNG metadata chunks across all 23 PNGs repository-wide; no JPEG, ZIP, PDF, Office, ELF,
  Mach-O, or PE content exists.
- Repository hygiene: refs limited to `main` and `release/v0.1.0-alpha.1`; **0** tags; **0**
  stash/replace/original refs; **0** unreachable objects (`git fsck` clean); no alternates; no
  hooks; reflog contains only the public identity; remote is exactly
  `git@github.com:ripter/FORTHBrain.git`.
- No deleted historical file paths exist (the history is append-only apart from one `R100` rename).

### 2.3 Technical reproducibility — **A**

Bounded verification performed in an **isolated clean clone** (`git clone --no-hardlinks`, 0
prebuilt `.dylib`, no `build/`, no local config, no alternates) of the exact candidate commit
`b1125be`, using SmolLM2 only (the 27B model was never loaded):

| Step | Result |
|---|---|
| Gforth 1.0.2 runtime | PASS |
| Portable CLI startup + inference (no native libs) | PASS (`backend: PORTABLE / CPU`) |
| Portable standalone server `/health` | PASS (`"execution":"portable"`, `ready:true`) |
| Native engine-only build (`sh bench/build-engine.sh`) | PASS (`16` dylibs) |
| Native CLI inference | PASS (`backend: NATIVE / NEON`) |
| Native server SSE streaming | PASS |
| Native server exact-prefix state reuse | PASS (`reused_tokens=38`, `replayed=false`) |
| Repaired activation demonstration | PASS (`ACT_DEMO_PASS`, `restored_bytes_differ=0`) |
| `tests.test_config_portability_011a` | PASS (3/3) |
| `tests.test_portable_startup_011a` | PASS (6/6) |
| `tests.test_activation_demo_011a` | PASS (2/2, portable + native) |
| `validate-release-011c.py` (docs/presentation) | PASS (272 links, 41 SVGs, 9 posts, 7 pages) |

### 2.4 Public claims and development transparency — **B**

- **27B headline claims verified against raw evidence.** Every published figure matches
  `experiments/011a-public-release-engineering/cpu-thread-sweep-results.json`: best-measured
  prefill `20.43`/`19.25` (`12`t) vs `10.82`/`11.58` (`16`t) = `1.66–1.89×` (`+66.2%`/`+88.8%`);
  decode `committed_fwd` `4.044`/`4.004` (`10`t) vs `2.734`/`2.733` (`12`t) = `1.47–1.48×`
  (`+46.5%`/`+47.9%`); matched 10-thread peak RSS `27.72 GiB` vs `52.47 GiB` (`24.75 GiB` less,
  `47.2%` lower, `0.53×`); thread set `{8,10,12,16}`; pinned `llama.cpp` `fe14cad5`; CPU-only;
  model identity and digest confirmed.
- **Prohibited claims:** none found. Every mention of Metal, Qwen4, MoE, Brainware, continual
  learning, vectorized SiLU/sigmoid, or 32K inference is explicitly framed as not implemented,
  future research, or allocation-only.
- **Finding C-1 (material, bounded):** the published **0.8B counter-example figures
  (`llama.cpp 155.3` vs FORTHBrain `45.3 tok/s` prefill, `68.5 tok/s` decode, ~3.4×)** are **not
  traceable to any archived measurement in either repository**. The cited evidence file
  (`experiments/009i6r-cpu-optimization-closure/independent-performance-results.json`) records
  FORTHBrain 0.8B CARD (185-token, `B=8`) prefill of **176.51–276.76 tok/s** and contains **no
  `llama.cpp` 0.8B measurement at all**. The ~3.4× ratio is consistent with the superseded
  `009I.4D` pair (`626.84` vs `182.75 tok/s`), which the project itself labels historical and not
  re-measured. The qualitative disclosure (llama.cpp faster on small-model prefill) is true and
  supported; the two absolute values and their cited source are not.
- **Development transparency:** human direction, extensive AI assistance, independent review,
  reproducible testing, failed approaches, and unrecorded model identities are all accurately and
  explicitly disclosed; no unverified contributor is invented.
- **Expenditure arithmetic independently verified:** `215.43 + 2.56 = 217.99`;
  `86.45 + 217.99 = 304.44`; `66.40 + 1.00 + 0.00 = 67.40`; `304.44 + 67.40 = 371.84`.
  `is_complete_project_cost: false`; subscriptions, local compute, hardware, electricity, human
  time, and unrecorded windows remain excluded. `site/data/development-costs.json` is
  byte-identical to `docs/development-costs.json`.
- **Finding C-2 (ledger completeness):** the ledger cutoff is `2026-12-14` and does not yet contain
  an `011D` entry for this review.

### 2.5 Website deployment readiness — **B**

- Workflow deploys **only `site/`**, with least-privilege permissions (`contents: read`,
  `pages: write`, `id-token: write`), no secrets, single-flight concurrency, and a job-level guard
  that prevents manual dispatch from any branch other than `release/v*`.
- Static site verified locally: **33/33** files served `200`, **0** broken local references
  (including anchors), relative asset paths only, **0** trackers/CDNs/external fonts, external
  links limited to `forthbrain.org` and `github.com/ripter/FORTHBrain`.
- **Finding D-1 (bounded):** all four pinned actions resolve to the **Node 20** runtime
  (`checkout@v4`, `configure-pages@v5`, `deploy-pages@v4`, and `upload-pages-artifact@v3` →
  `upload-artifact@v4`), which GitHub removed from runners on 2026-09-23; such actions are force-run
  on Node 24 with deprecation warnings. Current majors (`checkout@v5+`, `configure-pages@v6`,
  `upload-pages-artifact@v5`, `deploy-pages@v5`) use Node 24.
- **Finding D-2 (bounded):** the prepared DNS instructions configure Namecheap records **before**
  the custom domain is added to the repository. GitHub's current guidance is the reverse: add the
  custom domain to the site first, then point DNS.
- **Finding D-3 (sequencing):** GitHub Pages must be enabled (Source = **GitHub Actions**) before
  the workflow can deploy. **The first push alone will not make the website live.**

### 2.6 Residual uncertainty

- Automated pattern matching and structural inspection cannot prove the absence of every possible
  encoding of personal information. What is established: no known private literal, credential,
  personal document, private conversation, or metadata leak was found in any reachable object,
  including decompressed and binary content.
- The 011C audit's external denylist file is not preserved, so its "0 extra denylist hits" result
  is not independently reproducible; this review substituted an explicit denylist derived from the
  private archive and verified **0** hits.

---

## 3. Overall Verdict — **B**

**B — Specific bounded corrections or unresolved owner decisions remain.**

No privacy leak, historical-integrity defect, or reproducibility failure was found. The remaining
items are bounded and owner-decidable:

1. **C-1** — correct or re-measure the 0.8B counter-example figures and their cited evidence.
2. **D-1** — bump the four GitHub Actions pins to Node 24 majors, or accept deprecation warnings.
3. **H-1** — correct `2,431/708` to `2,424/715` in the two 011C prose documents.
4. **D-2/D-3** — follow the corrected domain/Pages sequence in
   [`deployment-readiness-review.md`](deployment-readiness-review.md).
5. **C-2** — append an `011D` entry to the expenditure ledger.
6. **P-1/P-2 (advisory)** — the 011C audit script's Downloads detector and binary-blob coverage gap,
   and the now-placeholder-based developer-path assertions in the portability test and workflow.

Publication is **not** blocked by any of these; items 1–4 should be resolved (or explicitly
accepted) before the release tag is created.

---

## 4. Deliverables

- [`history-equivalence-review.json`](history-equivalence-review.json) — independent history/equivalence results
- [`privacy-audit-independent-results.json`](privacy-audit-independent-results.json) — independent full-history privacy results
- [`binary-artifact-coverage.md`](binary-artifact-coverage.md) — the 011C binary-artifact gap, closed
- [`publication-reference-verification.md`](publication-reference-verification.md) — reference isolation and mapping safety
- [`claims-and-cost-review.md`](claims-and-cost-review.md) — public claims and expenditure verification
- [`clean-checkout-validation.md`](clean-checkout-validation.md) — bounded reproducibility verification
- [`deployment-readiness-review.md`](deployment-readiness-review.md) — workflow, website, domain, and sequencing
- [`final-publication-preflight.md`](final-publication-preflight.md) — exact preflight and publication commands
- [`owner-launch-checklist.md`](owner-launch-checklist.md) — short actionable owner sequence

Sensitive comparison evidence (raw rule sets, private-side identifiers, per-blob diffs) was kept
outside the tracked repository under `build/tmp/011d/` and is not part of this commit.
