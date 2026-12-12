# FORTHBrain — 009I.5C.R: Independent GEMM Verification and Prefill Bottleneck Assessment

## 1. Executive summary

**Overall assessment: A — GEMM integration verified; ready for subsequent
performance optimization.**

The completed 009I.5C batched GEMM production integration is **correct**. All four
integrated candidates and both production dispatchers are byte-identical to the
production incumbent across **8,496 independently generated numerical cases**,
including adversarial binary64 cancellation fixtures, exceptional values, unaligned
buffers, `ldy > M`, every documented domain boundary, and shapes outside the
documented domains. Production dispatch, guard boundaries, persistent-state
lifecycle and complete-logit equivalence were independently verified with zero
differing bytes.

Three findings qualify the *evidence*, not the *integration*:

1. **Material (evidence).** The 009I.5C complete-model performance timings were
   measured under heavy concurrent owner CPU load and are inflated by **16–20×**.
   The claimed `1.471×` small-model complete-prefill gain does not reproduce; the
   clean-host figure is **1.036×**. The `100.0 s → 92.7 s` 27B standalone figures
   should not be quoted as production timings.
2. **Minor (evidence).** The 009I.5C numerical probe's guard-canary accumulation
   binds only the two Y-buffer guards; the W and X guard results are computed and
   then discarded, and two stack cells leak per case. Its `canary_bad=0` claim is
   therefore weaker than stated. This assignment's probe fixes the accumulation and
   verifies all six guard regions.
3. **Minor (evidence durability).** The raw measurement logs referenced by the
   009I.5C archive lived only in gitignored temporary storage and no longer exist.

The prefill bottleneck assessment produces a **bottom-up model**, not a measured
27B prefill: the 27B model was **not loaded** because an owner-operated
`llama-server` held ~54 GB resident. Q8_0 GEMM is **43.6%** of prefill, BF16/FP16
GEMM **14.4%**, elementwise and normalization **15.8%**, and an **unmeasured 25.6%
residual** (Gated DeltaNet, cached causal GQA attention, RoPE, synchronization,
copies) remains uncharacterized.

**Recommended next assignment: bounded prefill residual measurement plus native
elementwise and normalization** — not native Q8_0 batched GEMM research. Q8_0
prefill is *already genuinely batched* (4.4–5.4× per-token efficiency versus GEMV
at the dominant shapes); the remaining opportunity is kernel efficiency at one
specific weak shape, which is a larger and riskier undertaking that should follow
measurement.

## 2. Repository state

| Item | Expected | Actual |
|---|---|---|
| Starting HEAD | `19672b3f22173d8eab43918707b87b11b019d89d` | `19672b3f22173d8eab43918707b87b11b019d89d` ✓ |
| Branch | `main` | `main` ✓ |
| Pre-GEMM baseline | `48fb4e9043f7258ddccaa13712b90867e0438be8` | present ✓ |
| R002 worktree HEAD | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | `0fc033800f7dcf74cbbf6a8e943dd3211779e384` ✓ |
| R002 worktree clean | yes | yes ✓ |
| Protected drafts untracked | yes | yes ✓ |
| Working tree | clean except protected drafts | clean except the two protected drafts ✓ |

Historical archive integrity: **0** pre-existing tracked `experiments/` files
modified or deleted between the baseline and HEAD; all 25 changed paths are
additions under `experiments/009i5c-batched-gemm-integration/`. See
`archive-integrity.json`.

## 3. Independent GEMM integration verification

### 3.1 Numerical contracts

Probe: `probes/num-probe.fs` — own generators, own guard layout, own comparison
logic, own negative control, own negative self-tests. No production code modified.

```
V_SUMMARY cases=8496  fails=0  guard_bad=0  bytes_differ=0  stack_fail=0  status=PASS
```

| Category | Cases | Failures |
|---|---|---|
| Adversarial binary64 cancellation (2 fixtures × 10 kernels) | 20 | 0 |
| Negative control (must mismatch) | 2 | 0 (mismatched as required) |
| Direct raw-kernel sweeps (b4_pw, l1tile × bf16, f16) | 5,056 | 0 |
| Production dispatcher sweeps (bf16, f16) | 3,410 | 0 |
| `B = 1` GEMV parity vs production fused2 GEMV | 4 | 0 |
| Exceptional values | 6 | 0 |

**Comparison against the correct production incumbent** was verified: the reference
is `gemm-{bf16,f16}-f32-raw` (and `gemv-{bf16,f16}-f32-forth-fused2` for `B = 1`),
confirmed by reading `src/gemm-native.fs` and by the byte-parity result.

**Adversarial accumulation fixtures.** Two independent fixtures
(`K = 264` → `3.875`, `K = 520` → `7.875`) discriminate binary64 from binary32
accumulation. The binary32-accumulating control returned `$0` with **8
mismatches** on both, proving the fixtures are genuinely adversarial; every
production kernel returned the exact expected value with **0 mismatches**.

**Negative self-tests.** `INJECT=1` (guard canary corruption) → `rc=1`,
`guard_bad=1`. `INJECT=2` (1-ULP output corruption) → `rc=1`, `bytes_differ=1`.
The harness is sensitive to both.

**No numerical contract or acceptance criterion was weakened.** Full detail:
`numerical-contract-review.md`.

### 3.2 Accumulation ordering and rounding boundaries

The archived disassembly audit records `176` `fmla.2d`, `0` narrow/F32 FMA, `11`
`fmadd d` and `11` single-rounding `fcvt s, d` per dylib. This assignment did not
repeat that audit; it verified the same property **behaviourally and more
strongly** — byte identity across 8,496 cases spanning every `M` parity, every
`K` tail, unaligned buffers, `ldy > M`, all `B` values and exceptional inputs.
`TIER-FUSED2` qualification is upheld.

### 3.3 Shape, alignment, scratch and worker restrictions

- All `M`/`K`/`B` combinations in the sweep, including `M` and `K` of `0` and `1`,
  odd `M = 1025`, and `K` above and below every boundary: **0** differing bytes.
- Unaligned `W+2` / `X+4`: **0** differing bytes. Published `min_align = 0`.
- `l1tile` writes exactly `B × M × 4` output bytes; an isolation test confirmed no
  overrun at `M = 1, 2, 7, 31, 32`. Its `~40.1 KiB` stack scratch is well within
  the Gforth pthread default stack.
- Production records declare `m_parity = 0` and `min_align = 0`, so
  `pool-prepare-contract-slices` returns immediately and the default
  `partition-align4` partitioner applies. Worker boundaries are multiples of 4
  rows whenever `M >= 4*nw`. `l1tile`'s `M_STRIP = 32` is a blocking factor, not a
  partition constraint.
- The pool partitions over `M` rows only, so `B` and `K` are preserved per slice
  and the dispatcher decision is slice-invariant.

## 4. Actual production dispatch

Full detail: `production-dispatch-verification.json`.

### 4.1 Routing and guard boundaries

The dispatcher (`src/r002-gemm-native.fs:47-77`) decides in this order:

1. `B > 8` **or** `K > 16384` → incumbent
2. `K > 1024` **and** `B >= 4` → `l1tile`
3. `K > 5120` → incumbent
4. otherwise → `b4_pw`

This matches the documented qualified domains. Every boundary was verified
behaviourally, and the **hazards were independently confirmed** by calling the raw
kernels directly, bypassing the dispatcher (`probes/hazard-probe.fs`):

| Regime | Direct raw kernel | Production dispatcher | Interpretation |
|---|---|---|---|
| `K > 16384` | **56 of 56 output bytes wrong** (all four kernels) | 0 differing bytes | **Correctness necessity — confirmed** |
| `B > 8` (`B = 9`, `B = 16`) | 0 differing bytes | 0 differing bytes | Precautionary / unmeasured-performance guard |
| `B <= 3` with `K > 5120` | 0 differing bytes | 0 differing bytes | Performance guard (documented −37% regression) |

The `K > 16384` result is the important one: the guard is not defensive
over-engineering. Bypassing it produces silently wrong output.

### 4.2 Qualification enforcement and defaults

- `contract-check-dispatch` runs on every `op-matmul-*` and `pool-gemm-*`
  invocation and enforces pool-safe, worker-invariant, min-k, k-blk, min-align,
  m-parity and max-b preconditions.
- **Production `max_b = 0` (unlimited).** The 009I.5C archive's "C4 max-b=8
  exceeded raises −2081" result is a *synthetic* mechanism test (the probe sets
  `contract-max-b` to 8 itself and then resets it). In production, `B > 8` is
  handled by the **dispatcher fallback**, not by a C4 rejection. This is correct
  behaviour; the archive's phrasing is imprecise.
- Unqualified-implementation rejection and custom-operation fallback are covered
  by the durable tests re-run in this assignment.
- **Incumbent remains the default.** After `backend-load` the record is the
  portable scalar record (`tier = 1`); `forthbrain-use-native` publishes
  `TIER-FUSED2` (`tier = 3`). The R002 words are opt-in only.

### 4.3 Selection mechanisms

`/gemm r002`, `--gemm r002` and `FORTHBRAIN_GEMM` are covered by
`tests/test_009i5c_batched_gemm.py::test_03_cli_gemm_selection` and
`::test_04_server_gemm_selection_and_nonregression`, re-run in this assignment.
The Forth-level selection words, dispatcher routing and guard behaviour were
independently verified.

### 4.4 Sub-kernel identity

Directly observing which sub-kernel the dispatcher selects would require
intercepting libcc-bound words, i.e. modifying committed production code — out of
scope. Instead: the decision function was read from source and matched against the
documented domains; every boundary is behaviourally verified; and all four
candidates were individually exercised and are byte-identical to the incumbent.

## 5. Persistent-state and context compatibility

Probe: `probes/state-probe.fs` — own synthetic prompts tokenized at run time, own
case set, **complete-logit** byte comparisons (993,280 bytes per step), never
generated-text comparisons.

```
ST_SUMMARY cases=10  fails=0  status=PASS
```

| Case | Result |
|---|---|
| Clean incremental reuse (incumbent, r002-gemm) | `reused=20 new=24 replay=false`, **0** differing bytes |
| Seed-state reproducibility (both modes) | **0** differing bytes |
| Implementation change `inc → r002` | `sig_match=0 cache_valid=0 pending_err=-2081 reason=state-invalidated`, full replay, **0** differing bytes |
| Implementation change `r002 → inc` | `sig_match=0 cache_valid=0 pending_err=-2082 reason=state-invalidated`, full replay, **0** differing bytes |
| Batch-size change `B8 → B4`, `B8 → B2` | reuse preserved (`reused=20`), **0** differing bytes |
| Partial final batch (44 tokens at `B = 8`) | `eff=8 fb=none`, **0** differing bytes |
| Long-to-short conversation reset | `reused=0 reason=forced`, **0** differing bytes |

Not independently reproduced (covered by the durable dynamic-context suite re-run
here): dirty-slot boundary preservation, recovery following interrupted
execution, and the archived actual long-position execution beyond 4096 tokens
(`ctx_used=4102`, `dirty=4102`, compatible 4120-token continuation with
`reused=4102 new=18 replay=false`, `fb-reset` clearing exactly
`101,286,080 = 4120 × 24584` bytes).

**The previously verified dynamic-context architecture was not reopened.** No
concrete material finding warranted it, and none was found.

## 6. Performance evidence verification

Full detail: `performance-evidence-review.md`.

### 6.1 Independent clean-host reproduction

| Prompt | Config | 009I.5C (loaded host) | 009I.5C.R (clean host) | Ratio |
|---|---|---|---|---|
| `w2` (22 tok, `B=8`, `nw=8`) | incumbent | `2.458 s` (`8.95 tok/s`) | `0.1245 s` (`176.7 tok/s`) | **19.7×** |
| `charcard` (`B=8`, `nw=8`) | incumbent | `20.427 s` / 221 tok | `1.0362 s` / 185 tok | **16.5×** |

The clean-host figure matches the 009I.4D clean-host measurement (`185 tok/s`)
almost exactly — strong independent corroboration that the 009I.5C complete-model
numbers were dominated by concurrent owner load.

| Prompt | 009I.5C reported | 009I.5C.R measured (clean) |
|---|---|---|
| `w2` | **1.471×** | **1.036×** |
| `charcard` | **1.110×** | **1.029×** |

### 6.2 Independent kernel A/B reproduction

| Shape | Incumbent | `r002-gemm` | Speedup | 009I.5C archive |
|---|---|---|---|---|
| `27b_attn_q` `12288×5120` `B=8` `nw=10` | `4,399 us` | `3,925 us` | **1.121×** | `1.081×` (`0.931–1.268×`) |
| `27b_attn_k`/`v` `1024×5120` `B=8` `nw=10` | `364 us` | `256 us` | **1.422×** | `1.243–1.257×` |
| `08b_attn_q` `4096×1024` `B=8` `nw=8` | `283 us` | `193 us` | **1.466×** | `1.289–1.489×` |

The kernel-level gains **do reproduce** on a clean host. It is the end-to-end
translation that the archive overstates.

### 6.3 Three independent lines now agree at ~+3%

1. Clean-host 0.8B end-to-end: `1.036×` (this assignment).
2. Archived 27B warm server: `+0.8%` Turn 1, `+3.5%` Turn 2.
3. Bottom-up 27B cost model: `1.0268×` component speedup.

### 6.4 Retaining incumbent as the default

**Justified — more strongly than the 009I.5C report argued.** The end-to-end gain
is ~3% on both models, `r002-gemm` is byte-identical to the incumbent, and the
candidate adds two dispatch branches, an `l1tile` path with `~40.1 KiB` of stack
scratch, and a `K > 16384` guard whose absence is a confirmed correctness hazard.

## 7. Prefill bottleneck assessment

Full detail: `prefill-bottleneck-assessment.md`, `prefill-profile-results.json`.

**Scope limitation:** the 27B model was **not loaded**. Per-operation costs were
measured with the real production dispatch paths on synthetic buffers at the exact
27B tensor shapes; the GGUF header supplied the tensor inventory.

### 7.1 Architecture

64 trunk layers = 48 Gated DeltaNet + 16 full attention (+1 MTP layer not
executed). `d = 5120`, `ffn = 17408`, `ssm.inner_size = 6144`,
`ssm.state_size = 128`, `ssm.group_count = 16`, `full_attention_interval = 4`.

### 7.2 Measured profile (model, per `B = 8` batch)

| Component | us / batch | Share |
|---|---|---|
| **Q8_0 GEMM** | 247,376 | **43.6%** |
| **BF16/FP16 GEMM** | 82,032 | **14.4%** |
| SiLU gated elementwise | 44,864 | 7.9% |
| RMS normalization | 27,952 | 4.9% |
| Vector add (residual) | 16,640 | 2.9% |
| Activation quantization | 3,840 | 0.7% |
| Measured component total | 422,704 | 74.4% |
| **Unmeasured residual** | 145,296 | **25.6%** |
| Reference total (009I.4D, 71 ms/tok × 8) | 568,000 | 100% |

Q8_0 is **95.2% of GEMM arithmetic** (23.18 of 24.36 GMACs per token), confirming
the report's Q8_0-dominance claim quantitatively rather than by tensor count.

### 7.3 Q8_0 prefill is already genuinely batched

| Shape | Batched us/token | GEMV us/token | Speedup |
|---|---|---|---|
| `ffn_gate`/`ffn_up` `17408×5120` | 115.9 | 629.0 | **5.43×** |
| `ffn_down` `5120×17408` | 124.4 | 654.0 | **5.26×** |
| `attn_qkv` `10240×5120` | 68.4 | 301.0 | **4.40×** |
| `ssm_out`/`attn_output` `5120×6144` | 40.5 | 72.0 | **1.78×** |

The `5120 × 6144` shape (64 calls per token-batch) is the clear weak spot.

### 7.4 Elementwise operations remain portable single-threaded Forth

`op-rmsnorm` → `rms-norm-f32`, `op-silu-mul` → `silu-mul-f32`,
`op-sigmoid-mul` → `sigmoid-mul-f32`. `backends/apple-arm64/backend.fs` does
**not** rebind them. Measured `5.0–5.2 ns/element` (~20 cycles/element) — both
unvectorized and single-threaded, a serialized bottleneck next to 10-worker GEMMs.

The 009I.4D elementwise figures are **stale by ~2 orders of magnitude** and should
not be used for planning.

### 7.5 Items that are not material

- **27B BF16 LM head:** dispatched **once per prefill** as a `B = 1` GEMV
  (`src/qwen35-model.fs:609-616`), ~20.0 ms per prefill ≈ `0.14%` of a 169-token
  prefill.
- **Activation quantization:** `0.68%`; caching saves at most `~0.35%`.

### 7.6 The unmeasured residual

`25.6%` of prefill — Gated DeltaNet recurrent computation, cached causal GQA
attention, RoPE, `sigmoid-mul` gating, worker synchronization, memory copies.
**Not measured.** The GDN part likely dominates at short prompts; the attention
part grows with context length (009I.4A and 009I.4D already flag single-threaded
cached attention at `L >= 2048`). **The §7.2 shares are short-prompt shares and
must not be extrapolated to long context.**

### 7.7 Failed attempt, preserved

`probes/gemm-share-08b.fs` attempted to measure the in-production GEMM share via
contract-level timing proxies. Invocation counting worked (11,316 F16 GEMM
dispatch calls in a 185-token `B = 8` prefill) but the per-call `utime` delta
returned zero, so the accumulated time was unusable. Recorded as a failed attempt
per AGENTS.md; the bottom-up model is the basis instead.

## 8. Projected optimization impact

Full detail: `projected-optimization-impact.md`. **All values are Amdahl
projections under stated assumptions; none is a measured result.**

| Candidate | Share | 1.5× | 2× | 4× | Eliminated |
|---|---|---|---|---|---|
| Native Q8_0 GEMM efficiency | 43.55% | 1.170 | 1.278 | 1.485 | 1.772 |
| Unmeasured residual | 25.58% | 1.093 | 1.146 | 1.231 | 1.344 |
| Native BF16/FP16 GEMM | 14.44% | 1.051 | 1.078 | 1.121 | 1.169 |
| Native SiLU-mul | 7.90% | 1.027 | 1.041 | 1.063 | 1.086 |
| Native RMS norm | 4.92% | 1.017 | 1.025 | 1.038 | 1.052 |
| Native vector add | 2.93% | 1.010 | 1.015 | 1.022 | 1.030 |
| Activation quantization | 0.68% | 1.002 | 1.003 | 1.005 | 1.007 |

Combined: Q8_0 2× + BF16 2× + all elementwise 4× → **1.709×**; the same plus the
residual halved → **2.187×**.

**Is 2× realistic without GPU?** Achievable as a *program* target, not by any
single optimization. Even idealized elimination of the largest component yields
`1.772×`. Reaching 2× additionally requires progress on the unmeasured 25.6%
residual. The 2× factor on Q8_0 GEMM is the least certain assumption: the existing
kernel already runs at ~30% of the 10-worker SDOT ceiling and 4× above the DRAM
floor.

## 9. Recommended CPU optimization sequence

Full detail: `next-optimization-recommendation.md`.

**Next assignment: bounded prefill residual measurement plus native elementwise and
normalization.**

| # | Assignment | Objective | Expected benefit |
|---|---|---|---|
| 1 | Residual measurement + native elementwise/normalization | Measure the 25.6% residual; implement native `op-rmsnorm`, `op-silu-mul`, `op-sigmoid-mul`, `vec-add-f32` | Removes the largest uncertainty; projected `1.058–1.133×` (projection) |
| 2 | Q8_0 batched GEMM efficiency at the weak shape | Improve `5120 × 6144` (currently `1.78×` vs GEMV) | Projected `1.170–1.485×` if a 1.5–4× factor is achievable (projection; high risk) |
| 3 | Reserved | Decided by Assignment 1's measurement: attention, GDN, or pool synchronization | Unknown until measured |

**Not recommended next:** native Q8_0 batched GEMM *research* (the premise that
prefill is not batched is false) or native Q8_0 *production integration* (no
candidate exists).

**Proposed stopping point:** after Assignment 1, with Assignment 2 executed only
if the measurement shows the Q8_0 GEMM share is still dominant and a bounded
kernel A/B at the weak shape demonstrates a non-overlapping gain. Closure criteria:
`cpu-optimization-closure-criteria.md`.

## 10. Post-reboot environment

Full detail: `post-reboot-environment.md`.

Gforth 1.0.2, libcc compilation, the prebuilt native GEMM libraries, the contract
records, the backend selection words, the worker pool lifecycle, the required local
GGUF models, the reference binaries and the process-ownership tooling are all
**available and operating**. `ENV_RESULT status=PASS`.

**Nothing was rebuilt and no cache was deleted.** `build/*.dylib` mtimes were
unchanged. This assignment used its own Gforth cache under
`build/tmp/009i5cr/gforth-cache`.

`build/tmp/009i5c/` no longer exists, which is why the 009I.5C raw logs are gone.
No causal claim is made about the crash.

## 11. Focused regression

Full detail: `focused-regression-results.json`; raw log: `logs/focused-regression.log`.

```
Ran 26 tests in 610.660s
OK
```

| Metric | 009I.5C archived | 009I.5C.R (this run) |
|---|---|---|
| Discovered | 26 | 26 |
| Executed | 26 | 26 |
| Passed | 26 | 26 |
| Failed | 0 | 0 |
| Errored | 0 | 0 |
| Skipped | 0 | 0 |
| Duration | 689.371 s | 610.660 s |

Per module: `test_009i5c_batched_gemm` 4, `test_009i5b_acceptance` 4,
`test_009i5a_acceptance` 9, `test_server_compat_010c1` 4,
`test_dynamic_context_010c2` 5.

The run was 11% faster than the archived run, consistent with the cleaner host
(AC power, no concurrent owner compute load). Pass/fail outcome is identical.

This suite covers the `/gemm` CLI selector and its `/portable` rejection, the
`--gemm r002` server option with `/health` reporting and SSE streaming, production
dispatch, the batch-size matrix, persistent-state lifecycle, capacity
independence, long-position logits, complete-logit equivalence, unqualified
custom-operation fallback and contract-binding checks.

**The broad suite was not re-run.** The focused suite passed with zero failures,
errors or skips, and no material finding affecting the regression surface was
produced. The archived broad result (358/358 on commit `166699f`, 2468.308 s)
stands. The archived preserved failed run (commit `296edab`, 353 executed, 2
failures, 2 errors, 5 skipped by setup error) was reviewed: all four reported
causes are timeouts or races under CPU contention, plus one legitimate
test-expectation update following a deliberate CLI change. None indicates a
production defect, and all are consistent with the load-contamination finding in
`performance-evidence-review.md`.

**Process hygiene note.** One orphaned `gforth-fast` process from an earlier
scratch probe in this assignment (PID 19821, `build/tmp/009i5cr/scratch/t3.fs`,
started 00:15:10, spinning at 99% CPU for 28 minutes) survived the termination of
its shell wrapper. Its identity was verified (pid + command line + start time
against the assignment's own scratch file) before it was terminated. No other
process was touched, and the owner's `llama-server` (PID 2062) was verified
untouched afterwards.


## 12. Host resource discipline

- The owner's `llama-server` (PID 2062, ~54 GB resident) was identified **before**
  any model load or timing work and was never touched.
- Memory pressure and swap were checked (`vm.swapusage` = 0 used; ~23.8 GB free).
- The 27B model was **not** loaded; the 0.8B model was used instead.
- All benchmarks ran sequentially on a quiet host (load average 1.85–2.20, AC
  power, no Blender, no MoonSweepers).
- Assignment-owned PIDs were recorded under `build/tmp/009i5cr/pids/` and verified
  to leave no live ownership records.
- No owner-operated process was terminated.

## 13. Findings

| # | Severity | Finding |
|---|---|---|
| F1 | **Material (evidence)** | 009I.5C complete-model timings are load-contaminated by 16–20×. The `1.471×` small-model gain does not reproduce; clean-host figure is `1.036×`. The `100.0 s → 92.7 s` 27B standalone figures are not production timings. |
| F2 | Minor (evidence) | The 009I.5C numerical probe's guard-canary accumulation binds only the two Y-buffer guards; W and X guard results are discarded and 2 stack cells leak per case. `canary_bad=0` is weaker than stated. |
| F3 | Minor (evidence durability) | Raw measurement logs referenced by the 009I.5C archive lived only in gitignored temporary storage and no longer exist. |
| F4 | Minor (documentation) | The 009I.5C archive's "C4 max-b=8 exceeded raises −2081" is a synthetic mechanism test; production `max_b = 0`, and `B > 8` is handled by the dispatcher fallback. |
| F5 | Minor (documentation) | The archived `prefill_tps` and `ttft` "speedups" are the same measurement reported twice. |
| F6 | Informational | The `K > 16384` dispatcher guard is a **confirmed correctness necessity**: bypassing it produces 56 of 56 wrong output bytes on all four kernels. |
| F7 | Informational | The `B > 8` and `B <= 3 && K > 5120` guards are precautionary/performance guards, not correctness necessities — direct raw-kernel calls at those shapes are numerically correct. |
| F8 | Informational | Q8_0 prefill is already genuinely batched (4.4–5.4× per token vs GEMV); the `5120 × 6144` shape at `1.78×` is the weak spot. |
| F9 | Informational | `op-rmsnorm`, `op-silu-mul` and `op-sigmoid-mul` remain portable single-threaded Forth and are not rebound by the native backend. |
| F10 | Informational | The 27B BF16 LM head is dispatched once per prefill as a `B = 1` GEMV (~0.14% of a 169-token prefill), not per batch. |

**No material numerical, dispatch or lifecycle defect was found.**

## 14. Remaining limitations and uncertainties

1. **No measured 27B prefill.** The profile is a bottom-up model. The 25.6%
   residual's internal composition is not established.
2. **The reference total is the 009I.4D clean-host figure**, whose own elementwise
   component is stale by ~2 orders of magnitude. If the true residual share
   differs materially, every projection shifts.
3. **Short-prompt shares only.** The §7.2 profile is valid for ~170–250-token
   prompts at `B = 8` and must not be extrapolated to long context, where the
   attention share grows.
4. **Sub-kernel identity is not directly observable** without modifying committed
   production code.
5. **The 009I.5C archive's raw logs are gone**, so its reported results cannot be
   re-analysed from raw captures.
6. **The historical worker-mismatch and wider-module `SIGILL` limitations remain
   separate unresolved issues.** They were not reopened.
7. **The 2× CPU milestone is an engineering target**, not a guaranteed result.

## 15. Metadata

- **Model used:** MiniMax-M4 (OpenCode harness). No Claude or Anthropic models or
  subagents were used, per AGENTS.md model authorization.
- **Models exercised:** `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (loaded);
  `Qwen3.8-27B-UD-Q8_K_XL.gguf` (GGUF header only — weights not loaded).
- **Content:** synthetic prompts only. No owner character cards or conversations
  were inspected.
- **Duration:** active review, independent probe development and profiling
  approximately 55 minutes of agent time, plus approximately 8 minutes of
  focused-regression wall-clock and approximately 3 minutes of benchmark
  wall-clock.
- **Production code modified:** none.

## 16. Deliverables

| File | Contents |
|---|---|
| `REPORT.md` | This document |
| `numerical-contract-review.md` | Numerical contract verification and the archive harness finding |
| `production-dispatch-verification.json` | Routing, guard boundaries, hazard probes, qualification |
| `persistent-state-verification.json` | State lifecycle cases and complete-logit equivalence |
| `performance-evidence-review.md` | Performance evidence verification and the load-contamination finding |
| `post-reboot-environment.md` | Environment availability and the 27B host-resource decision |
| `focused-regression-results.json` | Focused independent regression results |
| `prefill-bottleneck-assessment.md` | Prefill profile, batching analysis, target ranking |
| `prefill-profile-results.json` | Measured per-op costs and the profile model |
| `projected-optimization-impact.md` | Amdahl projections and the 2× milestone assessment |
| `next-optimization-recommendation.md` | Prioritized three-assignment sequence |
| `cpu-optimization-closure-criteria.md` | Closure and stop conditions |
| `archive-integrity.json` | Historical archive, R002 worktree and protected-draft integrity |
| `probes/` | Independent reproduction probes (Forth and Python) |
| `logs/` | Raw probe logs |
| `data/` | Tensor inventory summaries and the profile model |

## 17. Overall assessment

**A — GEMM integration verified; ready for subsequent performance optimization.**

The integration is numerically exact, correctly dispatched, correctly guarded and
lifecycle-compatible. The findings are about the *evidence base*, not the
integration, and they are correctable in the archive and in future measurement
practice. The prefill bottleneck is now characterized well enough to choose the
next assignment on evidence rather than on assumption.
