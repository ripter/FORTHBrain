# FORTHBrain — 009I.6.R: Independent CPU Verification and Pre-Release Assessment

**Repository:** `/Users/<user>/dev/FORTHBrain` (`main`)
**Starting HEAD:** `b986f5661a6c65921f27caec1127ef951031f41b`
**Previous independently verified commit:** `ebe086460fedbf6401bc7d0d5b8c637214652c99`
**R002 worktree:** `/Users/<user>/dev/.worktrees/FORTHBrain/r002` at
`0fc033800f7dcf74cbbf6a8e943dd3211779e384`, clean, unchanged.
**Model used:** MiniMax-M4 (`openrouter/minimax/minimax-m4`), established from runtime
information (`tools.opencode.models`, session environment). No Claude or Anthropic model and no
subagent was used.
**Duration:** about 1 h 15 m wall-clock (15:31–16:45 local), of which about 37 minutes was
bounded test execution that ran while review and writing continued.

---

## 1. Executive summary and assessments

### CPU implementation assessment: **A — Native elementwise integration verified; CPU optimization cycle ready to close.**

The four Forth-authored ARM64 kernels delivered by 009I.6 (RMS normalization, SiLU-gated
multiply, sigmoid-gated multiply, vector addition) are bit-identical to the portable Forth
references under every test performed, are actually invoked in production on all three
supported models, compose correctly with the worker pool, the R002 GEMM selection and the
strict-parity selection, and preserve persistent-state semantics. No material numerical,
dispatch or lifecycle defect was found. The corrected GEMM validation harness is verified.
The 27B improvement, previously a projection, is now measured on the real model. The remaining
findings are documentation, evidence-granularity or test-coverage items.

### Release preparation assessment: **B — Specific technical blockers should be addressed first.**

The engine builds and runs from a clean clone on the tested host once Gforth 1.0.2 is available
and the complete engine build has been run. Five bounded blockers stand between the repository
and an unassisted new developer: the documented no-build portable paths fail (RB-1), Gforth
acquisition is undocumented (RB-2), the test suite is bound to developer paths (RB-3), the
activation example is broken at HEAD (RB-4), and the engine-only build sequence is undocumented
and partly fails without the pinned GGML source (RB-5). None is architectural.

**Neither assessment constitutes authorization to publish.**

## 2. Repository state

| Item | Expected | Actual |
|---|---|---|
| 009I.6 final commit | not recorded in the 009I.6 report | `b986f5661a6c65921f27caec1127ef951031f41b` (2026-12-13 10:51) |
| Commits after the last independently verified commit | — | `4d4fe64` (GEMM harness correction + evidence rule), `61aa848` (residual profile + operation inventory), `6b75dfb` (kernels, selection, complete-logit validation), `b986f56` (clean-host benchmarks, closure, durable tests, 364/364 regression, report) |
| Implementation and evidence committed | yes | yes — every 009I.6 deliverable listed in its report is tracked under `experiments/009i6-native-elementwise/` |
| Working tree at start | clean except protected drafts | clean except the two protected drafts |
| R002 worktree | `0fc0338…`, clean | `0fc033800f7dcf74cbbf6a8e943dd3211779e384`, clean |

The 009I.6 completion report's omission of the final commit hash is resolved: it is `b986f56`.

## 3. What was independently verified

| Area | Result | Evidence |
|---|---|---|
| Corrected GEMM harness | 7,628 cases, 0 failures, 6 independent guards, stack balance, 7/7 negative injections (each targeting exactly one fault) | `gemm-validation-review.md`, `logs/gemm-validation-*.log` |
| Elementwise numerical contracts | 598 cases, 0 differing bytes, 0 guard violations, 0 stack failures; 7/7 negative injections; 2,053-element Python IEEE-754 reference ×4 ops with 0 mismatches; durable contract test PASS with 7/7 negatives | `numerical-contract-review.md`, `logs/elem-*`, `logs/python-independent-ref.log` |
| New adversarial differential check | 106 cases, 225,218 elements, serial and pooled, `nw ∈ {1,4,8,10}`: 0 mismatches, 0 guard violations | `probes/009i6r_adv_check.py`, `probes/009i6r-adv-runner.fs`, `logs/adv-independent-check.log` |
| Production invocation (0.8B) | dispatch counts `rmsnorm=6734 silu_mul=378 sigmoid_mul=102 vec_add=144`, identical to the archive; 33/33 complete-logit cases 0 bytes | `production-dispatch-verification.json` |
| Production invocation (SmolLM2) | `rmsnorm=782 silu_mul=390 vec_add=780`; 5/5 cases 0 bytes | same |
| Production invocation (27B) | `rmsnorm=158401 silu_mul=3088 sigmoid_mul=880 vec_add=896`; 14/14 cases 0 bytes, in two independent runs | same |
| Persistent state | incremental reuse, edited replay, committed continuation, selection invalidation both directions, custom-op fallback, dynamic-context dirty-slot reset, portable fallback — 0 bytes on 0.8B, SmolLM2 and 27B | `persistent-state-verification.json` |
| 0.8B performance | reproduced within 2 % of the archived values: card 1,048.1 → 703.6 ms (1.490×) → 670.6 ms (1.563×); long 1,927.8 → 1,326.3 (1.453×) → 1,283.8 (1.502×); decode 1.115–1.156× | `independent-performance-results.json` |
| Server performance (0.8B) | Turn 1 prefill 989.1 → 663.5 → 641.5 ms (1.491× / 1.542×); Turn 2 incremental prefill 191.5 → 135.7 → 130.6 ms (1.411× / 1.467×); identical outputs | same |
| **Qwen3.8-27B (real model)** | 14/14 logit cases 0 bytes (twice); prefill 1.25–1.35× faster, decode 1.09–1.10×; greedy token IDs identical to llama.cpp's | `qwen27b-qualification.md` |
| Matched llama.cpp comparison | pinned binaries verified by SHA-256; llama.cpp 8.21 tok/s prefill / 2.49 tok/s decode (default repack), 7.03 / 2.51 (mmap); FORTHBrain 18.16–18.85 / 4.05–4.10 → 2.2–2.3× and 1.6× | `matched-cpu-benchmark.md` |
| Focused regression | 39/39, 0 failures, 0 errors, 0 skips, 655.5 s (archived 660.3 s) | `focused-regression-results.json` |
| Fresh checkout | clean clone builds and runs (portable CLI, native CLI with `/elem native`, durable test, server); several no-build paths fail | `developer-preview-readiness.md`, `fresh-checkout-verification.json` |
| Archive integrity | 2,355 historical experiment files byte-identical to the previous verified commit; protected drafts unchanged and untracked; R002 unchanged; model digests recomputed and matching | `archive-integrity.json` |

## 4. Findings

### Material (release preparation)

| ID | Finding |
|---|---|
| RB-1 | Without a native build, the server's `--backend portable` mode and the CLI's default mode fail with `libtool link failed`; the CLI does not fall back to portable, contradicting the README. Only `FORTHBRAIN_PORTABLE_CORE=1` works with no build. |
| RB-2 | Gforth 1.0.2 is required but no acquisition or build path is documented. |
| RB-3 | 32 of 66 Python test files and 63 files under `tests/` contain developer-specific absolute paths. |
| RB-4 | `examples/activation-research-demo.fs` no longer loads at HEAD (removed engine internals); the capability works through the current API. |
| RB-5 | The engine-only build sequence is undocumented; `bench/build-opt-007a.sh` exits 1 without the pinned GGML headers, and `bench/build.sh` (which builds the required `libforthneon.dylib`) is not mentioned in the README. |

### Minor

| ID | Finding |
|---|---|
| F1 | The 009I.5C.R statement that the 009I.5C probe "leaks two stack cells" and discards W/X guard results is a misquote of the committed file; 009I.6's correction is accurate. |
| N1 | The archived "partial overlap" case tests only the overlap direction that serial and SIMD loops share, or a sequential recurrence; the 009I.6 wording overstates it. No production call site overlaps. |
| N2 | `ELEM-EXP-POOL-MIN = 2048` is bracketed by measurements at 1024 and 2048 (nw=8) rather than located; production sizes are far above it. |
| N3 | `pool-vec-add` is faster in cache at `n = 40960` but is not bound; modelled 27B share about 0.2 %. |
| N4 | The pooled elementwise wrappers are non-reentrant by design (pool lock). |
| N5 | SiLU and sigmoid kernels are scalar `libm exp` loops; public wording must not call them vectorized. |
| S1 | The 009I.6 server change that preloads the native backend also applies to strict/gemm-only requests, so `--model smollm2 --gemm r002` may now be accepted on an untested path. |
| B1 | Benchmark sensitivity: after a 55.8 GB process the native 27B configurations ran 4–5 % slower in the next run (memory compressor about 7 GB). |
| B2 | The 009I.4D report's hardware line ("14 CPU cores: 10 Performance + 4 Efficiency") is wrong; the host has 16 cores (12 P + 4 E). |
| D1 | README: stale 27B performance sentence and roadmap row; `/gemm`, `/elem`, `--gemm`, `--elem` and the environment variables are undocumented. |
| T1 | The archived elementwise probe writes its Python fixtures to `build/tmp/009i6/data/pyref/…` without creating the directory. |

## 5. Deliverables

All files are under `experiments/009i6r-cpu-optimization-closure/`:

`REPORT.md`, `gemm-validation-review.md`, `numerical-contract-review.md`,
`production-dispatch-verification.json`, `persistent-state-verification.json`,
`independent-performance-results.json`, `qwen27b-qualification.md`,
`matched-cpu-benchmark.md`, `public-performance-claims.md`,
`execution-defaults-recommendation.md`, `developer-preview-readiness.md`,
`demonstration-readiness.md`, `preliminary-publication-audit.md`,
`cpu-optimization-closure.md`, `release-preparation-handoff.md`,
`focused-regression-results.json`, `archive-integrity.json`, plus
`fresh-checkout-verification.json`, `logs/` (74 raw logs and host snapshots), `data/`
(summaries and Python-reference fixtures) and `probes/` (13 reproduction scripts and probes).

## 6. Host resources and benchmark integrity

* Host: Mac15,9, Apple M3 Max, 16 cores (12 P + 4 E), 128 GiB, macOS 27.2.1, AC power, no
  thermal warnings.
* The owner-operated `llama-server` (PID 2062, Qwen4-35B-A3B, GPU-offloaded, port 8080) was
  resident and idle throughout; it was never signalled and its port was never bound.
* The 27B was loaded only after a host gate (memory free 94 %, owner service 0.0–0.1 % CPU,
  swap 20.44 MB). All heavy processes ran strictly one at a time.
* Every child process was recorded through `tools/bench-pids.py`; the ownership directory is
  empty and no owned process is running.
* Host snapshots before and after every benchmark step are archived (`logs/host-state-*.txt`).
* The load-contaminated 009I.5C timings are not used anywhere.

## 7. What was not done

* No production code, default, numerical contract or historical archive was modified.
* The complete 364-test broad regression was not re-run (no discrepancy warranted it).
* No license was selected, no history rewritten, nothing published or pushed.
* Metal, Qwen4, MoE, Q8_0 kernels, Brainware and tool calling were not started.

## 8. Recommended next step

Proceed to **011A — Public Developer Preview Preparation** after the owner decides on the
items in `release-preparation-handoff.md` §3, with RB-1 to RB-5 addressed first.
