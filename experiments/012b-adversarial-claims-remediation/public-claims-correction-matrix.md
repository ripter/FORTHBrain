# 012B — Public Claims Correction Matrix

**Assignment:** 012B · **Branch:** `development/012-adversarial-review-remediation` · **Recorded:** 2026-12-15
**Governing register:** [`experiments/012a-adversarial-public-review/finding-disposition.md`](../012a-adversarial-public-review/finding-disposition.md) and [`findings.json`](../012a-adversarial-public-review/findings.json) (R01–R78, N01–N06, 20 failed attacks).
**Independent recalculation:** [`benchmark-recalculation.json`](benchmark-recalculation.json), computed directly from the archived raw stage logs (SHA-256 recorded in that file); the derived `cpu-thread-sweep-results.json` was used only for row reconciliation.

## 0. Governing rules applied

- **Later evidence governs.** Where the review conflicts with archived or recalculated raw data, the recalculated figure is published and the conflict is recorded in §5.
- **Additive only.** No archived experiment document is rewritten. The stale `155.3` vs `45.3` pair inside `experiments/011a-public-release-engineering/public-benchmark-results.md` Section D remains byte-for-byte; the [011E erratum](../011e-final-publication-corrections/benchmark-claims-erratum.md) and this matrix govern over it (flagged additively in `docs/benchmarks.md` and here, §6).
- **Not every review conclusion is accepted.** Failed attacks remain rejected with their attached limitations (register §4); one reviewer pooled-ratio figure was not reproducible and was replaced (§5).
- **012B changes no production source.** Runtime defects are handed off (`runtime-remediation-handoff.md`); research items are queued (`research-backlog.md`).
- **No invented cost.** The 012A review ran on a subscription; no dollar figure is recorded or estimated anywhere.

## 1. Active surfaces corrected

| Surface | Corrections applied (finding IDs) |
|---|---|
| `site/index.html` | Meta/OG scope callouts ×3 (R11); quick-start checkout context (R12); Portable Forth / Native Acceleration card (R19); "Documented AI Model Contributors" (R08); Demo A illustrative caption (R12); model table Tested-vs-Stretch rows (R06); At-a-Glance RSS rewrite, single-config totals, `$307.04`/`$374.44`, subscription-review note (R01, R28, R72); footer "No third-party analytics or tracking scripts are loaded" (N06). |
| `site/benchmarks.html` | `expf` → scalar binary64 system `exp` (R14/R42); ID-agreement wording (R14/R36); warm internal timing labels (R26); phase-winner headings (R13); worst-case pooling bounds (R29, see §5); single-config totals table (R28); RSS section rewritten per `memory-attribution-erratum.md` (R01/R30); R15 chart caption; `009I.4A`/`009I.4D` distinction + erratum links (R04/R39); token-0 definition (R14); "No Metal or quantized-KV comparison here" (R14); unmeasured-alternatives + equivalence-boundary bullets (R10/R34/R36); raw-log footer links (R71). |
| `site/programmable.html` | Tracked-invalidation wording (R16/R47); dynamic≠unconstrained (R47); chat-resume factual wording (R16); Demo C byte-count/restore-scope/scientific-honesty rewrites (R18/N03/N04); Demo B typeset-excerpt caption (R17). |
| `site/architecture.html`, `site/assets/architecture.svg` | Portable Forth / Native Acceleration terminology (R19); IMPLEMENTED tag label; reviewer-vs-supported-model distinction preserved (R19/R67). |
| `site/ai-development.html` | `375/375` mixed-suite label + no-external-replication (R20/R70); policy note with 012A review subscription status and review-vs-replication distinction (R67/R72); cost paragraph `$307.04`/`$374.44` (R72); ledger rows for 011E `$1.05` and the Astra subscription entry (R72); updated totals (R72). |
| `site/history.html` | `~128 GB/s` attribution qualified (R21); topology equivalence recorded as open question (R21); `43` oracle comparisons definition and `48/48` = six blocks × eight inputs (R21); sentiment-erratum wording (R18/R55 wording family). |
| `site/faq.html` | Platform/RAM framing (R22); RSS rewrite + single-config totals + `009I.4A`/`009I.4D` (R01/R04/R28); act-probe answer rewritten (R09/R18/N04); inventory/cost sentence (R08/R72). |
| `site/assets/benchmark-27b-prefill-decode.svg`, `site/assets/benchmark-27b-memory-and-08b-contrast.svg`, `site/assets/demo-c-intervention.svg` | Axis/label/disclosure fixes (R14/R15/R18); XML re-validated after edits. |
| `README.md` | Portable Forth core card (R19); scientific-record topology caveat (R21); quick-start heading (R19); Native Acceleration comment (R19); benchmark intro ID-agreement + warm-timing wording (R14/R26/R36); llama.cpp unmeasured-alternatives disclosure (R10); results table retitled and RSS row rewritten (R01/R13/R28); single-config totals row; boundaries bullets incl. `009I.4A` (R04); act-probe demo wording (R09/R18/N03/N04); model table Tested-vs-Stretch (R06); expenditure paragraph (R72); "documented AI model contributors" link label (R08). |
| `docs/benchmarks.md` | `expf` fix (R42); ID-agreement + timing-class rows (R14/R26/R36); §2 retitled, totals rows, worst-case pooling, dispersion note (R13/R28/R29); §3 retitled, RSS column removed, corrected RSS paragraph (R01/R13/R30); §4 condensed table filled at 16 threads (R29); `009I.4A`/`009I.4D` + erratum links (R04/R39); token-0 definition (R14); memory-measurement scope (R01); unmeasured CPU alternatives (R10/R34); evidence links incl. recalculation + stale Section D flag (R39/R71). |
| `docs/faq.md` | Benchmark answer rewritten (R01/R04/R26/R28); methodology sentence (R14/R36); platform/RAM framing (R22); act-probe answer (R09/R18/N04); cost paragraph (R72); zero-build wording (R19). |
| `docs/models.md` | Context limits rewritten Tested-vs-Stretch with `010C.2`/`010C.2.R` facts (R06/R74). |
| `docs/sillytavern.md` | Seed row rewritten: any integer honored, no `-1` exception, generator-reset caveat (R05); model-ID row: `/v1/models` authoritative, canonical `qwen38-27b` (R52/R53); loopback wording (R75); context row Tested-vs-Stretch (R06). |
| `docs/research-index.md` | `46,080` addressability vs evidence (N02/R60); `expf` fix (R42); `directional_consistency` sign convention (N01/R56); 27B context bullet (R74); loopback/API scope (R75); new milestone row for 011E/012A/012B (R71); new errata rows for 011E and 012B (R39/R71). |
| `docs/vision.md` | Stale "has not been publicly released" replaced relative to the public alpha tag (N05). |
| `docs/demonstrations.md`, `docs/programmable-neural-computation.md` | Demo C byte-count/restore-scope/scientific-honesty rewrites (R18/N03/N04); tracked-invalidation and `/forth` trusted-code wording (R16/R47). |
| `AI-DEVELOPMENT.md` | Additive correction: `007D`/`008` are recorded (environment.json) not unrecorded (R08); inventory cutoff + non-development review note (R08/R67); `375/375` mixed-suite labels (R20/R70). |
| `CONTRIBUTING.md` | Regression-runner reference replaced with the actually-present command `python3 -m unittest discover -s tests -p "test_*.py"` (`tests/run_regressions.py` confirmed absent) (R76). |
| `AGENTS.md` | New "Evidence verification for published claims" policy section (`evidence-policy-changes.md`). |
| `docs/development-costs.json` / `.md`, `site/data/development-costs.json` | `011E` DeepSeek V4 Flash Latest `$1.05` row added; Astra subscription entry added with `reported_cost: null` (R72). Post-008E subtotal `$219.54`→`$220.59`; metered lower bound `$305.99`→`$307.04`; combined subtotal `$373.39`→`$374.44`. Site copy is a verbatim duplicate of `docs/development-costs.json` (verified by diff at commit time). Arithmetic: `215.43 + 2.56 + 1.55 + 1.05 = 220.59`; `86.45 + 220.59 = 307.04`; `307.04 + 67.40 = 374.44`. |

## 2. Per-finding dispositions applied in 012B

| ID | Finding (abridged) | 012B action applied |
|---|---|---|
| R01 | Ten-thread memory comparison never isolated | RSS rewritten as observed whole-process peaks with per-process thread scopes; see `memory-attribution-erratum.md`. |
| R03 | Original 008 reported a confirmation test it did not perform | Historical; already corrected in 008B–008E. Verified no active surface repeats the claim; no further action. |
| R04 | "Only archived" 009I.4D claim contradicted by 009I.4A | "Only archived" removed everywhere; both records now cited with batched/sequential distinction. |
| R05 | Client guide wrong seed meaning (`-1` sentinel) | `docs/sillytavern.md` seed row corrected; runtime policy question → RH-5. |
| R06 | "Validated Context" mixes capacity with sequence length | Tested-vs-Stretch wording on README, `docs/models.md`, `docs/sillytavern.md`, site. |
| R08 | "Full" AI inventory overlooks 007D/008 records | "Documented AI Model Contributors" on site; additive AI-DEVELOPMENT.md correction; inventory cutoff dated. |
| R09 | Constant offset predicts 63/64 decisions | Fitted-offset limitation added to all act-probe claim surfaces. |
| R10 | Most relevant CPU alternative unmeasured | Unmeasured-alternatives disclosure (BLAS default-on, no attached pool, no ARM NEON BF16 dot path, ~4.89 GB BF16 work/step) on benchmark surfaces. |
| R11 | Overview/quick-start framing; meta scope | Tagline kept; experimental scope added to meta/OG copy. |
| R12 | Quick-start execution context; Demo A labels | Checkout context, download/digest note, illustrative-session caption. |
| R13 | Benchmarks labels combine scopes | Phase-winner and ten-thread-rate headings separated; screen/confirmation links. |
| R14 | Throughput figure wording defects (five) | All five fixed: axis/warmup labels; token-0 definition; ID-agreement wording; `exp` label; GPU sentence. |
| R15 | Memory/0.8B chart framing | Contrast SVG panel labels, thread scopes, `-6.2%`, boundaries note; caption corrected. Hidden-loss attack remains a failed attack (register §4). |
| R16 | Programmable page unbounded assurances | Tracked-invalidation, rebuild-after-hidden-change, trusted-`/forth` wording. |
| R17 | Demo B typeset-excerpt scope | Caption: one exact-prefix KV reuse case; unsupported features return HTTP 400. |
| R18 | Demo C wording scope | "Consistent label-margin shift within this task frame"; byte counts explained (`49,152` logits × 8 B); neutral row and honesty bound kept. |
| R19 | Architecture page/diagram scope | Portable Forth / Native Acceleration terminology across site, README, SVG. |
| R20 | AI development page inventory & cost framing | Site inventory/cost/375-label fixes; AI-DEVELOPMENT.md alignment. |
| R21 | History page claims | `~128 GB/s` qualified as project report; topology equivalence = open question; `43` = shared oracle comparisons; `48/48` = six blocks × eight inputs. |
| R22 | FAQ platform/RAM framing | Dependencies named; SmolLM2-only RAM figure; no broader platform matrix. |
| R26 | API overhead boundary | All benchmark figures labeled warm internal timings, not client latency. |
| R27 | Row reconciliation verification | Recorded: recalculation reconciles 128/128 rows, 48 screen + 80 confirmation, all `raw_samples` match. |
| R28 | Thread cherry-pick attack refuted; headlines preserved | `~66–89%` prefill and `~47–48%` committed-forward decode retained; single-config totals added and labeled. |
| R29 | Optimum stability & dispersion | Dispersion notes and CV spans added; condensed table filled at 16 threads from raw cells. |
| R34 | BF16/BLAS counterfactual unmeasured | Disclosed with R10; counterbenchmark protocol → RB-3/RB-7, informs 012C. |
| R36 | Quality/logits equivalence boundary | "Identical IDs do not establish identical logits or output quality" everywhere; fidelity-before-ranking protocol recorded as open question (RB-3). |
| R39 | Stale CARD pair 155.3 vs 45.3 | No active surface repeats the pair (verified by sweep); 011E erratum linked; stale 011A Section D flagged additively (§6). |
| R42 | `expf` label | Replaced with "scalar binary64 system `exp` per element" at all four routed locations plus additional occurrences found. |
| R47 | Dynamic ≠ unconstrained | Verified: no surface overstates dynamic guarantees; tracked-invalidation wording added. |
| R48 | No learning-through-use implication | Verified: "not learning or training" boundary retained on all act surfaces. |
| R52 | Inconsistent interfaces (seed/stop/model-ID) | Guide wording corrected (R53/R75); runtime consistency → RH-4. |
| R53 | SillyTavern default-model-ID wording | `/v1/models` authoritative; CLI spellings vs canonical request ID documented. |
| R56 | Offset-comparator evidence & sign convention | Addressed via N01 (research-index erratum row). |
| R60 | Asymmetric selection menu | Addressed via N02 (research-index addressability wording). |
| R67 | Review-process independence | Review distinguished from outside replication on site and AI-DEVELOPMENT.md; replication → RB-10. |
| R70 | 375/375 circularity charge | Labeled mixed regression suite (Forth fixtures + synthetic oracle gates + incumbent-equivalence + Python/llama.cpp comparisons in one count); no external replication claimed. |
| R71 | Archive volume & traceability | Research index extended with 011E/012A/012B rows; raw-log digests recorded in `benchmark-recalculation.json`; §7 index below. |
| R72 | Ledger completeness (011E `$1.05`) | Row added; totals updated on all surfaces; no invented review cost. |
| R74 | Context guide contradiction (`ctx <= 4096` vs 4,110-token run) | Resolved with Tested-vs-Stretch facts everywhere (`010C.2`, `010C.2.R`). |
| R75 | Loopback wording | "Default and supported use is loopback; binding is configurable" on `docs/sillytavern.md` and research index. |
| R76 | Missing regression runner | CONTRIBUTING now references the present `unittest discover` command. |
| N01 | `directional_consistency` sign convention | Stated in research-index errata row; runner fix deferred to 012C (low priority). |
| N02 | 46,080 addressability vs evidence | Research-index wording: addressable; evidence covers selected sites + 760-row replay. |
| N03 | Demo C restoration scope | Restoration described as captured-buffer restoration only, on all surfaces. |
| N04 | "Not literally constant" wording | "Consistent label-margin shift within this task frame" used everywhere. |
| N05 | Stale pre-public sentence (`docs/vision.md`) | Replaced relative to the public alpha tag. |
| N06 | "Zero tracking" not a verified logging account | Softened to "No third-party analytics or tracking scripts are loaded". |

## 3. Non-surfaces (deliberately not edited) and why

| Surface | Rationale |
|---|---|
| `experiments/**` (all archived documents, including `011a-public-release-engineering/public-benchmark-results.md` Section D) | Immutable point-in-time records; corrections are additive (see §6). |
| `docs/releases/v0.1.0-alpha.1.md`, `docs/releases/github-release-v0.1.0-alpha.1.md` | Historical record of the published `v0.1.0-alpha.1` tag, which must not be moved; the register does not route these surfaces to 012B. Editing the repo copies would desynchronize them from the published release text. Any corrected wording belongs in the **next** release notes (out of 012B scope; alpha.2 is not authorized). Flagged here for owner decision. |
| `docs/announcements/**` (bluesky/reddit/article drafts under `ready-to-post/` and `bluesky-thread.md`) | Drafts and records of past publication events tied to the alpha tag; the register does not route them to 012B. The new article draft lives separately under `docs/announcements/ready-to-review/`. Flagged here for owner decision before any future republication. |
| Production source (`src/`, `tools/`, `forthbrain.fs`, `cli.fs`, `server.fs`, tests) | 012B changes no production source; runtime items are in `runtime-remediation-handoff.md` for 012C. |

## 4. Failed attacks (unchanged; preserved with limitations)

The 20 failed attacks in register §4 remain `rejected-failed-attack` with their attached limitations. 012B did not reopen, concede, or restate them on any public surface. Notable examples relevant to public wording: the "repack off erases all advantages" comment (demonstrably false — the `~6.2%` RSS gap vs `repack=0` survives, and throughput groups remain separated at worst-case pooling, §5), the "eight forwards while doing seven" comment (the seven-committed-forward convention is now defined precisely, R14), and the "C inference library in a Forth costume" comment (refuted; R41).

## 5. Reviewer figure not reproduced (later evidence governs)

The review's pooled worst-case pairing figures (`1.721×`/`1.571×` prefill, `1.408×`/`1.392×` decode) could not be reproduced from the archived raw rows. An independent minimum-median-`llama.cpp` over maximum-median-FORTHBrain recalculation (`benchmark-recalculation.json`, pooling all confirmed `llama.cpp` cells — both repack modes, `10/12/16` threads — against all FORTHBrain cells) yields **`1.79×`/`1.58×` (prefill, W3/CARD)** and **`1.47×`/`1.45×` (committed-forward decode)**. The conclusion is identical (groups remain separated at worst-case pairing); the published figures are the recalculated ones. The discrepancy is recorded here rather than silently adopting either number.

## 6. Stale archived text flagged additively

- `experiments/011a-public-release-engineering/public-benchmark-results.md` Section D still carries the retracted `155.3` vs `45.3 tok/s` pair. The file is **not** edited; the [011E erratum](../011e-final-publication-corrections/benchmark-claims-erratum.md) governs, and `docs/benchmarks.md` now carries an inline note at its evidence link.
- `experiments/011a-public-release-engineering/` derived summary JSON remains usable for reconciliation only; `benchmark-recalculation.json` is the recalculation of record for 012B-published figures.

## 7. Traceability index (R71)

| Assignment | Primary evidence | Digest / status |
|---|---|---|
| 011A raw stage logs | `experiments/011a-public-release-engineering/logs/cpu-bench-stage1.log` | SHA-256 `b41d74d88182f632cb831c00c784e54ae8f7d0be09bf516bae4c59ec633798a6` |
| 011A raw stage logs | `experiments/011a-public-release-engineering/logs/cpu-bench-stage2.log` | SHA-256 `d03cb8a4ce178628c07fd22e1ad2f4589096d7539e1f059f2ed35cdc6b3c9b12` |
| 011A derived summary | `experiments/011a-public-release-engineering/cpu-thread-sweep-results.json` | SHA-256 `4dfdc9b2740671782c2bb624bc26c21495791c799bfcb77b1721bb394bba491e`; reconciliation only |
| 012A review archive | `experiments/012a-adversarial-public-review/evidence-manifest.json` | All ten document digests re-verified post-write (012A commit `dbbc816d83692989f4a8a9d7f6e1b51622c0f711`) |
| 012B recalculation | `experiments/012b-adversarial-claims-remediation/benchmark-recalculation.json` | 128/128 rows reconcile; method in-file |
| Model identity | `unsloth/Qwen3.8-27B-UD-Q8_K_XL.gguf` | `31,457,991,680` bytes; SHA-256 `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377` |
| llama.cpp pin | commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` | `GGML_METAL=OFF`, `GGML_BLAS=OFF`, `n_batch=512`, `n_ubatch=512` |

**Known gaps flagged, not filled:** the exact custom-C probe compile/link command for 011A is not recovered (recorded inference only); library hashes are prefixes at execution time; unrecorded API windows (`008`–`008D`, `009I.6.R`) remain `unknown`; the 012A review has no metered cost figure.

## 8. Retained supported headlines (unchanged)

- `~66–89%` higher prefill (`1.66–1.89×`) and `~47–48%` higher committed-forward decode (`1.47–1.48×`), best confirmed median per phase after a `{8,10,12,16}`-thread screen (R28; thread cherry-pick attack refuted).
- Single-config whole-request totals: W3 `4.436645 s` vs `8.051439 s` (`~44.9%` less); CARD `11.369451 s` vs `18.899655 s` (`~39.8%` less) versus `repack=1` — labeled warm internal timings.
- Corrected RSS statement: see `memory-attribution-erratum.md`.