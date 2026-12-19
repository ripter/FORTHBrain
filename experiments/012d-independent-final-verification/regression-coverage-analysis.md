# 012D — Regression coverage analysis

Answers: what did the final 012C broad run actually execute, why was each group
skipped, were any prerequisites introduced or hidden by the implementation, what
could be restored locally, and what does the 012D run show.

## 1. Environment actually used (inspected, not assumed)

| Item | State | Effect |
|---|---|---|
| Gforth | `gforth-fast` → `gforth-fast-1.0.2-arm64`; `gforth --version` = `gforth 1.0.2 arm64` | documented environment ✓ |
| `TERM` | `xterm-256color` | documented ✓ |
| `OPENBLAS_NUM_THREADS` | `1` | documented ✓ |
| Native builds | 20 `build/libforth*.dylib` + `libc_*` present; `libgflibc/libgfmmap/libgfpthread/libgfsocket` present in the warm cache | native paths available ✓ |
| Reference tools | `build/llama-capture-qwen35`, `llama-bench-qwen35`, `llama-generate-qwen35`, `llama-capture-block`, `llama-capture-model`, `llama-capture-tok-gen` all present; `build/pinned-llama-build/bin` holds the pinned GGML/llama libraries and headers | the 20 "capture tool" skip messages are **not** caused by a missing tool |
| SmolLM2 | `build/models/SmolLM2-135M-Instruct-Q4_0.gguf`, 91,893,088 B | present ✓ |
| Qwen3.5-0.8B | 1,186,443,520 B, SHA-256 `167183ae…2805` = the `SMALL_SHA256` pin | present and identity-verified ✓ |
| Qwen3.8-27B | file present (31,457,991,680 B) but **not configured** for the broad run | the only real gap |
| libcc cache | `XDG_CACHE_HOME` = a private copy of `build/gforth-cache-009` | see §5 |
| 010B evidence dirs | `FORTHBRAIN_010B2/010B3/010B4/FIXTURE_EVIDENCE_DIR` pointed at `build/tmp/012d/*` | fresh evidence produced, `build/tmp/012c` untouched |

## 2. Independent recount of the archived 012C final log

Recounted with this archive's own parser
([`probes/count_log.py`](probes/count_log.py)), not 012C's `probes/test_results.py`:

| Quantity | 012C/Kimi claim | Independent recount |
|---|---|---|
| `Ran` line | 350 tests in 1829.615 s | identical |
| Status | `OK (skipped=40)` | identical |
| Passed | 314 | 314 |
| Failed / errors | 0 / 0 | 0 / 0 |
| Method-level skips | 36 | 36 |
| Class-level `setUpClass` skips | 4 | 4 |
| Methods held out by those classes | 8 + 9 + 6 + 7 = 30 | verified by static per-module method counts (each of those four files contains exactly one `TestCase` class) |
| Discovered | 380 | 350 + 30 = 380 ✓ |

**All 66 non-exercised methods are 27B-gated.** Skip-reason inventory:
20 × "target Brain or pinned capture tool missing" (the two 27B block-execution /
BF16-activation classes), 7 × "Qwen3.8-27B model not present" (the 012A 27B class
guard), 4 × "local Qwen3.8-27B Brain required", 2 × "27B inspection model not
present", 1 × "Qwen reference model not present", 1 × "local Qwen Brains required",
1 × "Qwen3.8-27B read-only inspection model not present"; plus the four class-setup
skips, all naming the 27B model or 27B target. The "capture tool" half of the
20-message is not the binding cause: the pinned capture binaries exist.

## 3. The 012D broad run (my own execution, HEAD bytes)

Command: `python3 -m unittest discover -s tests -p 'test_*.py' -v`
Raw transcript: [`raw/broad-012d.log`](raw/broad-012d.log) · counts:
[`regression-results.json`](regression-results.json)

| Quantity | Value |
|---|---|
| Discovered | **380** (independent discovery at HEAD: 380 methods, 0 import errors) |
| Counted by unittest | **350** |
| Passed | **314** |
| Failed | **0** |
| Errors | **0** |
| Method-level skips | **36** |
| Class-level exclusions | **4** (holding out 8 + 9 + 6 + 7 = **30** methods) |
| Not exercised | **66** |
| Exit status | **0** |
| unittest duration | **2470.432 s** (41 min 10 s) |
| Wall window | `2026-12-19T03:55:49Z` → `04:37:00Z` |

The pass/fail/skip counts are **identical** to 012C's final run, on the same
production and test bytes (independently confirmed: `git diff 3100df1 HEAD` shows
no change outside `experiments/`). The 012D run was slower on a host under
materially higher pressure (swap 40.7 of 42.0 GiB in use, two owner-operated
inference processes, 30% system-free memory, versus 25.5 GiB and one process at
012C's start); no timing claim is attached to the difference.

**A zero exit with 66 discovered methods not exercised is not a completely passing
regression suite.** It is a passing run of the subset whose prerequisites were
available.

## 4. Prerequisite restore / audit

| Prerequisite | Status | Action |
|---|---|---|
| 27B model file | present, 31,457,991,680 B | not configured in the broad run (see below) |
| 27B metadata/small-slice methods | restorable without loading | **restored and passing** |
| pinned reference tools, GGML libs/headers, C competitors | present | none needed |
| native libraries | present | none needed |
| libcc cache | warm cache used | see §5 |
| private-history git objects (13 test pins) | absent from the public clone by design | pins already corrected in 012C; 13/13 verified against the 011C `commit_mapping` |

**Bounded restoration executed** (no model loaded): with `FORTHBRAIN_QWEN38_27B`
set to the real file, `tests.test_qwen27b_compatibility_009i1` (**9 methods,
OK, 10.281 s**) and
`tests.test_009hr1_remediation.Test009HR1Forth.test_04_27b_selection_metadata_only_after_graduation`
(**1 method, OK, 0.067 s**) pass; swap in use and the system-free percentage were
**unchanged** before and after (`raw/host-27b-metadata.json`). These 10 methods
were part of the 66 not exercised in the broad run, so **66 → 56 remain
unexercised**, and none of the 56 can be executed without loading the 27B model or
running the 27B capture binary.

Exact follow-up for the remaining 56 (requires a host without the owner services):
`python3 -m unittest discover -s tests -p 'test_batched_prefill_009i4d.py' -k qwen27b -v`
followed by a full `python3 -m unittest discover -s tests -p 'test_*.py' -v` with
`FORTHBRAIN_QWEN38_27B` configured. A skipped result is not validation.

## 5. libcc cache configuration (inspected)

`012C`'s archived logs already contain the same `dlopen … no such file` /
`ld: warning … building for macOS-11.0` noise that a cold or rebuilt libcc cache
produces (`raw/stack-after.log`, `raw/callback-after.log`, `raw/build.log`), so the
cache is a known environment variable, not an implementation defect. In 012D both
regimes were exercised: an initially empty `XDG_CACHE_HOME` produced the warnings
and left four Gforth-internal wrappers (`libgflibc`, `libgfmmap`, `libgfpthread`,
`libgfsocket`) unbuilt in that cache while the tested paths still ran; switching to
a populated cache reduced the noise to two lines. The broad run and all archived
probes used a populated cache. Nothing in 012C changes the cache policy.

## 6. Test-discovery and prerequisite changes introduced by 012C

| Change | Effect on coverage reporting | Assessment |
|---|---|---|
| 13 `START_COMMIT`/`START` pins → public equivalents | turns 11 "git object not found" errors (verified in `raw/broad-first.log`) into passes; 2 of the 13 sit in classes that were class-skipped, so they produced no error | necessary and correct; archive assertions and thresholds unchanged |
| `@unittest.skipUnless(QWEN27.is_file(), …)` on `TestQwen27BLoading010A` | converts a class-`setUpClass` **error** (27B load before the per-test guards) into 7 method-level skips | acceptable and conventional, but it does change how a missing prerequisite is *reported*: a missing 27B is now a skip rather than an error. It matches `fb_config.require_qwen27b` used elsewhere and the first-broad log preserves the original failure |
| `tests/test_009i5a_acceptance.py` fixture path substitution | replaces only the archived fixture's model pathname at the same directory depth; original kernel assertions execute | correct; it creates and removes one temporary `.fs` file under `build/tmp/012c/` per run |
| 010B.2 fixture: `0 gq-search-from !` + two new stop cases | adds case coverage (not methods) | correct |
| `tests/test_runtime_012c.py` (new, 5 methods) | 375 → 380 discovered | the five new methods are the 012C acceptance probes; all five pass in both runs |

No prerequisite was introduced or hidden: the only missing prerequisite before and
after 012C is the 27B model configuration, and it is reported as a skip in both
runs.

## 7. Focused 012D evidence

The five 012C acceptance methods (`tests.test_runtime_012c`) passed inside the
broad run, and the same fixtures were additionally run directly against both
revisions for the before/after matrix in
[`runtime-verification.md`](runtime-verification.md) and
[`raw/probes/`](raw/probes/).
