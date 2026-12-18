# 012C — bounded runtime remediation

**Assessment A: the bounded remediation is ready for independent verification.** RH-1 through RH-6 and N01 have dispositions in [the finding register](finding-dispositions.md). The two required small models produced byte-identical complete logits at all four checked stages. The final broad suite had 314 passes, zero failures or errors, and 66 methods skipped or held out. Independent sign-off and a 27B run remain outstanding before making release-wide claims.

## Runtime results

| Finding | Before | After |
|---|---|---|
| RH-1: handled failures | Three rounds of an HTTP rejection and a failed CLI load left 15 data cells; the FP stack was unchanged. | Same sequence: zero data and FP delta. Cold load, CLI recovery, lifecycle capture and strict server setup have separate checks. |
| RH-2: interrupted load | A `-7111` progress throw left readiness false but the mapping open. A later load rejected the stranded mapping. | Ten targeted notification cases preserved the diagnostic. Failed live initialization unloaded; failed preflight kept the incumbent. Reload and generation succeeded. |
| RH-3: partial allocation | Capacity could be published with a missing array. Formatting followed by failed token-ID allocation retained the prompt; the CLI also retained temporary buffers on specific paths. | Failure at each of three sampler and two request-buffer acquisitions, plus both CLI persistent-buffer growth boundaries, was followed by clean recovery. Evidence counts exact acquisitions/releases and checks pointers. |
| RH-4/RH-5: requests | An explicit seed could overwrite the ongoing stream. Overlong startup stops were ignored. | Signed 64-bit seeds other than `-1` are request-local. Omitted, `null` and `-1` continue the ongoing stream. Seeded success, cancelled generation and injected failure restore RNG state. Startup and HTTP use the same stop bounds; `/v1/models` already supplied the canonical case-sensitive ID. |
| RH-6: stop search | Buffered output submitted 8,256 haystack bytes to `SEARCH` for 128 one-byte appends and a missing four-byte stop. | Same input: 506 bytes. The cursor retains at most three prior bytes for this stop. This measures search input, not time or individual byte comparisons. |
| N01: historical metric | `directional_consistency` did not identify the reference arm. | `fraction_matching_primary_direction` preserves the calculation. Recalculation from held-out rows: 32 negative shifts in the primary arm, 32 positive in the opposite arm, 32 unchanged for identity. |

See [before/after evidence](before-after-reproductions.json), [the seed contract](sampling-seed-contract.md), and [exact reproductions and code locations](independent-review-handoff.md). The fixes target the named synchronous paths. The allocation fixtures do not establish general OOM resilience, and rollback tests did not inject an OS-level unmap or free failure.

## Numerical coverage

The [direct-engine comparison](numerical-equivalence-results.json) used the same model and generated kernel libraries for starting and candidate source, one worker, batch size one, greedy selection, and capacity 32. Each revision/model/mode ran in its own process. There are 24 paired observations: two models × three mode selections × four phases. The phases are sequential states in a process. The zero-byte-difference result is **within each revision pair**, not a claim that different backends or models give each other's output.

| Per mode and revision | SmolLM2-135M | Qwen3.5-0.8B |
|---|---:|---:|
| FP32 values per complete vector | 49,152 | 248,320 |
| Prefill only | 2 positions used; 0 samples | 2 positions used; 0 samples |
| Decode | 2 samples; 1 committed forward; 3 used | 2 samples; 1 committed forward; 3 used |
| Continuation | 3 reused; 5 used | 3 reused; 5 used |
| Edited history | 0 reused; full replay; 5 used | 0 reused; full replay; 5 used |

Across those pairs, 14,278,656 bytes per revision were compared. Individual SHA-256 hashes and byte differences are in [`raw/parity.json`](raw/parity.json); state counters are in [`raw/parity.log`](raw/parity.log). The last direct-probe position index was 4, not 31. A separate [Qwen API-versus-fresh comparison](raw/api-fresh-logits.json) matched both complete vectors and sampled IDs in ten states, including post-cancellation and strict continuation; the longest of those comparisons used 131 positions. These are different comparisons with different denominators. [`raw/token-accounting.json`](raw/token-accounting.json) also shows why `completion_tokens` cannot be substituted for committed forwards.

## Regression runs and failure history

**Final broad result:** `python3 -m unittest discover -s tests -p 'test_*.py' -v` exited 0 in **1,829.615 s** on the source and test bytes committed at `3100df1`. Of 380 discovered methods, unittest counted 350: **314 passed and 36 skipped**. Four `setUpClass` skips prevented another **30 methods** (8 + 9 + 6 + 7) from starting. Thus unittest reported `OK (skipped=40)`; method-level coverage is 314 passed, 66 not run, zero failures or errors. The outstanding gates require a 27B model, sometimes alongside another prerequisite. The final output has no import failures. [Transcript](raw/broad-final.log) · [counts and skip reasons](broad-regression-results.json).

Discovery at the starting revision found 375 test methods without import errors. Five new methods drive the 012C fixtures. [Focused results](focused-regression-results.json) include repeated runs of the same cases; summing them would overstate distinct coverage.

The first broad run started at `c0e27c3` and overlapped two subsequent edits. It is diagnostic only. Of 380 discovered methods, unittest counted 345 in 1,846.436 seconds: 295 passed, two failed, 12 errored and 36 skipped. Four skipped class setups represented another 30 methods; one class setup error prevented five methods from running. That is why unittest printed **13 errors and 40 skips**. [Raw output](raw/broad-first.log) · [count reconciliation](raw/broad-first-counts.json).

* Eleven method errors referenced private-history object IDs missing from the public clone. The active tests now use the exact public equivalents verified against the 011C manifest. The archive assertions and thresholds remain intact.
* One method failure came from the archived 009I.5A fixture's absolute model path. The active driver now supplies the configured small model and executes the original kernel assertions. The 27B setup error was a model load before the individual tests' existing availability guards.
* One method error and one failure came from the extra `drop` in `api-apply-strict`. The targeted rerun passed both tests, including complete Qwen logits, alongside all five 012C methods. [Seven-test transcript](raw/strict-retry.log).
* Earlier missing reference tools, fixture compilation errors, and an extracted-baseline native-library load failure are retained under `raw/`. The failed baseline library attempt returned `-9`, not the callback diagnostic. With the same libraries physically present in the baseline's `build/`, the probe again showed `-7111`, readiness false and mapping open.

## Provenance and limits

Start: `b661e97204ec6fcd0fd4b25917cc95a8d9e5f4b4`; branch `development/012-adversarial-review-remediation`. OpenAI `gpt-6.2-astra` performed the work; no local advisor or delegated reviewer. The historical 375/375 result predates public history sanitization. The 012C handoff provides material for independent verification; these executions are not an independent sign-off.

| Commit | Validated change |
|---|---|
| `6198f9d` | Handled request/load exceptions and fixture stacks |
| `91669c4` | Progress callback rollback |
| `daf07f8` | Sampler and request buffer acquisition |
| `cb640fb` | Signed, request-local seeds |
| `c0e27c3` | Stop cursor, interface limits, N01 |
| `376d303` | CLI storage lifetime, cold architecture load and lifecycle stack checks |
| `4415d72` | Seeded cancellation and N01 raw-row recalculation; direct-engine comparison revision |
| `37a3089` | Strict selection and outer request error stack |
| `3100df1` | Public test prerequisites; same runtime as `37a3089` |
| `517d3f4` | Paired vector hashes, regression transcripts and evidence |
| `47d8331` | Astra's final report and closeout evidence, preserved after the provider interruption |

An owner-operated inference service and about 25 GiB of swap in use were recorded [before model validation](raw/host.json). Only the two smaller models were admitted. The handoff includes a bounded 27B command for an available host. Cached-token counts, context allocation, and a 27B alias-validation fixture do not establish 27B inference or long-context numerical parity.

## Follow-up evidence audit

OpenRouter `~moonshotai/kimi-pro-latest` performed a separate read-only evidence audit after Astra's final provider interruption. It preserved Astra's remaining files at `47d8331`, aligned the two regression-result filenames with the assignment contract, and added [a reproducible closeout audit](probes/audit_closeout.py) with [its raw result](raw/follow-up-audit.json). This was not a full production-source review or independent inference sign-off.

The follow-up audit:

* Independently compared all 24 retained binary capture pairs byte-for-byte and recalculated their SHA-256 hashes; all matched the archived rows and 14,278,656-byte total. The archived rows remain the permanent evidence if the optional captures under `build/tmp/012c/` are removed.
* Recounted the final broad log directly: 314 passes, 36 method skips, four class-setup skips holding out another 30 methods, zero failures or errors, 350 executed and 380 discovered.
* Parsed all archived JSON, checked every local report link and required deliverable, reran the historical integrity verification, and found no production/test differences between the final-broad revision `3100df1` and the evidence head.
* Reran the five focused 012C tests sequentially using only SmolLM2-135M; all five passed in 2.089 seconds. [Raw follow-up transcript](raw/follow-up-focused.log). The broad suite and 27B model were not rerun because an owner-operated inference service was active and about 25.5 GiB of swap was in use. [Sanitized follow-up host snapshot](raw/follow-up-host.json).

The follow-up found no evidence contradicting Assessment A. That assessment still means **ready for independent final verification**, not release approval: the code changes require independent review, 66 discovered methods were not run in the final broad execution, and the previously stated 27B, long-context, general-OOM and OS-level cleanup limitations remain.

## Closeout

* Astra's session ran from 03:22:23 to 13:48:02 UTC on December 18 (**10 h 25 min 40 s** wall time). Its two engaged session windows totaled approximately **1 h 20 min 56 s**, including local test execution and waiting, separated by a **9 h 4 min 44 s** overnight gap. Provider-only active time is not available from the session record. [Extracted session timestamps and reconciliation](raw/follow-up-session-accounting.json). The two broad executions took 30 min 46 s and 30 min 30 s. [Focused durations](focused-regression-results.json) are per invocation, including failed attempts.
* The [handoff smoke check](raw/handoff-check.log) reproduced the seed-stream, request allocation and CLI ownership failures on their specified earlier source, then passed their corrected counterparts. Evidence from the final suite includes [transport cancellation](raw/010b2-final/cancellation-validation.json), [post-cancellation full logits](raw/010b2-final/numerical-equivalence-results.json), [capacity versus usage](raw/010b3-final/context-capacity-validation.json) and [token accounting](raw/010b3-final/token-accounting-validation.json).
* The [archive audit](archive-integrity.json) matched 2,685 historical Git blobs and modes, the ten original review document hashes, and all twelve protected untracked files. The release branch, `main`, and the peeled tag remain at `00cc7b73dc85ee37de948a1273708928ffdbb232`; the annotated tag object remains `24609968c5a12da944995e32b018a2608746b084`.
* The [closeout checks](closeout-checks.json) and [follow-up audit](raw/follow-up-audit.json) cover assignment process records, privacy screening, edited public surfaces and evidence reconciliation. No assignment-owned processes remained. The development branch remains active for independent verification. Nothing was merged, pushed, published or deployed. The commit containing this version of the report is the final evidence commit; resolve it with `git log -1 --format=%H -- experiments/012c-adversarial-runtime-remediation/REPORT.md`. The accompanying completion response records that hash and the final Git status.
