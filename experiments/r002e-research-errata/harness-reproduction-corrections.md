# R002.E — Harness reproduction corrections

Corrected, reproducible replacement for the `R002.P` kernel-comparison harness.
The historical `R002.P` archive is unmodified.

## 1. What was wrong

### 1.1 The archived reproduction command crashed (SIGSEGV)

`R002.P` `REPORT.md` §7 documents this command:

```sh
FB_R002P_KERNEL_FILE=$PWD/experiments/r002p-hardware-research-preparation/tools/r002p-wrong-candidates.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.offset \
gforth-fast experiments/r002p-hardware-research-preparation/tools/r002p-harness.fs
```

Run at the same commit it **crashes with SIGSEGV** (`exit 139`) after the first
case (`R002.V` §7.1). The archived evidence was produced by an unarchived
working-copy variant (`build/r002p/r002p-harness-wrong.fs`) whose case matrix is
restricted to `nw=1`; the archived driver has no such restriction, and
`USAGE.md`'s statement that the restriction is "documented in the driver" is
inaccurate for the archived driver.

### 1.2 Demonstrated cause of the crash

The archived demonstration kernels index the weight matrix and the activation
vector with **swapped loop indices**. Inside a nested loop Gforth's `i` is the
*inner* index and `j` the *outer* index (verified by execution:
`experiments/r002e-research-errata/evidence/…`, and reproduced in
`tools/r002e-fill-defect-probe.fs` context). The kernels compute
`W i rowbytes * + j 2 * +` and `x j 4 * +`, i.e. they treat the inner index as
the row and the outer index as the column.

For the harness case `real-attn-q` (`M=4096`, `K=1024`, `rowbytes=2048`):

| Configuration | Max weight offset read | Weight bytes available | Result |
|---|---:|---:|---|
| `nw=1` (whole matrix) | 2,103,294 | 8,388,608 | in bounds (wrong numbers, no fault) |
| `nw=8` (512-row chunk) | 2,096,126 | 1,048,576 | **1,047,551 bytes past the chunk** |

At `nw>1` each worker receives a chunk-sized `W` pointer, so the last worker's
over-read runs past the end of the whole allocation — the observed
`Invalid memory address` / SIGSEGV. The same kernels also read `x` up to
`(M-1)*4 = 16,380` bytes from a `K*4 = 4,096`-byte buffer even at `nw=1`, so they
are memory-unsafe in every configuration; at `nw=1` the over-read stays inside
the heap and merely produces wrong numbers.

### 1.3 The archived harness's input fill is defective

The same transposed-index mistake is present in the historical core's weight
fills (`fill-w-u16`, `fill-w-u16-finite`), which write at
`W i K 2 * * + j 2 * +`:

| Consequence | Measurement |
|---|---|
| `M > K`: only part of the weight buffer is written | `real-attn-q`: `1,051,648` of `4,194,304` u16 elements written (**25.07%**) |
| Rows computed from uninitialized memory | `3,069` of `4,096` output rows of a serial portable GEMV are **exactly zero** |
| `M < K`: writes run past the buffer | `(K-1)*K*2 + (M-1)*2 >= M*K*2` whenever `K > M`; `tail-M128` shows `nan=9` in the archived self-check and `nan=6` in a fresh run |
| `fill-w-u16-special` called with a byte count | historical call passes `M*K*2` where the word expects an element count, doubling the writes |

Evidence: `evidence/fill-defect-probe.log`. With the corrected fill the same case
gives `4,194,304` written elements (100%) and `0` zero rows, and `tail-M128`
becomes finite (`nan=0`).

This defect affects **all** archived `R002.P` case evidence: the byte-identity
and oracle verdicts were measured against partially uninitialized weights, and
the `M < K` cases corrupted adjacent heap memory.

## 2. The corrected harness

`tools/r002e-common.fs` + `tools/r002e-harness.fs` replace
`r002p-common.fs` + `r002p-harness.fs`.

| Correction | Mechanism |
|---|---|
| Pool-safety registry | Every kernel carries a pool-safety flag. The historical three-argument `r002p-register` now registers **not pool-safe** (fail-closed); `r002e-register-safe` is the explicit opt-in. |
| Pre-dispatch gate | A case at `nw>1` whose candidate is not pool-safe emits `R002E SKIP … reason=candidate-not-pool-safe` **before** any allocation or dispatch. No unsafe kernel is ever handed to the pool. |
| Deterministic reference | The reference buffer used for the verdict is always computed **serially**. The historical driver computed it through the pool, which is unsound for a portable reference (see `oracle-repeatability-assessment.md`). |
| Corrected weight fills | `r002e-fill-w-u16`, `r002e-fill-w-u16-finite`, `r002e-fill-w-u16-special` write row-major with full coverage; the special fill takes an element count. The defective historical words are retained, clearly marked, only so the defect can be reproduced and measured. |
| Corrected bandwidth | Decimal GB/s and binary GiB/s with the raw `(bytes, µs)` pair echoed (see `bandwidth-corrections.md`). |
| Pooled reference timing | Reported only when the reference is pool-safe; otherwise `ref_us_nw=0` and `ref_us` is the serial time. |

Valid multi-worker experimental kernels remain supported: any kernel that
implements the `( W x y M K -- )` contract, is re-entrant, and is registered
with `r002e-register-safe` is dispatched at `nw=8` exactly as before.

## 3. Corrected demonstration kernels

`tools/r002e-wrong-candidates.fs` provides memory-safe, correctly indexed,
re-entrant replacements registered pool-safe, plus a correct re-entrant kernel:

| Kernel | Deliberate defect | Registered |
|---|---|---|
| `wrong.bf16.f32acc` | binary32 accumulation (violates the binary64 contract) | pool-safe |
| `wrong.bf16.offset` | adds `+1.0` to every output row | pool-safe |
| `good.bf16.reentrant` | none (binary64, re-entrant, correctly indexed) | pool-safe |

They use `r002e-bf16>f32`, a re-entrant bf16→binary32 conversion that is
bit-identical to `src/bf16.fs` `bf16>f32` single-threaded but uses the calling
thread's data stack instead of the shared `bf16-tmp` cell, and a per-call
data-stack scratch for the binary32 accumulation.

## 4. Exact replacement usage (supersedes `R002.P` REPORT §7)

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export OPENBLAS_NUM_THREADS=1 TERM=dumb
H=experiments/r002e-research-errata/tools/r002e-harness.fs

# 1. full self-check suite (19 cases, incumbent vs itself)
gforth-fast $H

# 2. reject deliberately incorrect candidates (byte gate)
FB_R002P_KERNEL_FILE=$PWD/experiments/r002p-hardware-research-preparation/tools/r002p-wrong-candidates.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.offset \
gforth-fast $H
FB_R002P_KERNEL_FILE=$PWD/experiments/r002p-hardware-research-preparation/tools/r002p-wrong-candidates.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.f32acc \
gforth-fast $H

# 3. oracle gate: incumbent vs portable binary64
FB_R002P_REF=bf16.portable FB_R002P_CANDIDATE=bf16.fused2 FB_R002P_GATE=oracle \
gforth-fast $H

# 4. oracle gate: reject a deliberately incorrect candidate
FB_R002P_KERNEL_FILE=$PWD/experiments/r002p-hardware-research-preparation/tools/r002p-wrong-candidates.fs \
FB_R002P_REF=bf16.portable FB_R002P_CANDIDATE=wrong.bf16.f32acc FB_R002P_GATE=oracle \
gforth-fast $H

# 5. memory-safe demonstration kernels (rejected numerically at nw=1 AND nw=8)
FB_R002P_KERNEL_FILE=$PWD/experiments/r002e-research-errata/tools/r002e-wrong-candidates.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.offset gforth-fast $H
FB_R002P_KERNEL_FILE=$PWD/experiments/r002e-research-errata/tools/r002e-wrong-candidates.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=wrong.bf16.f32acc gforth-fast $H

# 6. a valid multi-worker experimental kernel (must still pass)
FB_R002P_KERNEL_FILE=$PWD/experiments/r002e-research-errata/tools/r002e-wrong-candidates.fs \
FB_R002P_REF=bf16.fused2 FB_R002P_CANDIDATE=good.bf16.reentrant FB_R002P_GATE=oracle gforth-fast $H

# 7. bandwidth unit self-test
FB_R002E_UNIT_SELFTEST=1 gforth-fast $H
```

All seven commands exit `0`.

## 5. Verification results

Every scenario completed (`R002E DONE` present) with exit status `0`; no process
crash occurred.

| Scenario | Exit | PASS | FAIL | SKIP | Note |
|---|---:|---:|---:|---:|---|
| self-check (incumbent vs itself, byte gate) | 0 | 19 | 0 | 0 | every case `bytes_differ=0` |
| oracle gate (portable vs incumbent) | 0 | 19 | 0 | 0 | reference computed serially |
| archived `wrong.bf16.offset` (byte gate) | 0 | 6 | 8 | 5 | `nw=1` rejected numerically; `nw=8` skipped pre-dispatch |
| archived `wrong.bf16.f32acc` (byte gate) | 0 | 6 | 8 | 5 | same |
| archived `wrong.bf16.f32acc` (oracle gate) | 0 | 7 | 7 | 5 | same |
| corrected `wrong.bf16.offset` | 0 | 8 | 11 | 0 | rejected at `nw=1` **and** `nw=8`; `maxabs=1.00000005960464` |
| corrected `wrong.bf16.f32acc` | 0 | 8 | 11 | 0 | rejected at `nw=1` **and** `nw=8`; `maxabs=1.788e-7` |
| corrected `good.bf16.reentrant` (oracle gate) | 0 | 19 | 0 | 0 | `bytes_differ=0` at `nw=8`; multi-worker support preserved |

Rejection is numerical in every case: the corrected offset kernel is rejected
with a `+1.0` signature (`maxabs = 1.00000005960464`) rather than the archived
kernels' mis-indexing signature (`maxabs ≈ 1.19e36`), and the corrected
binary32-accumulation kernel is rejected with a rounding-scale signature
(`maxabs ≈ 1.79e-7`).

## 6. Acceptance-criteria consequence: the oracle gate does not detect accumulation violations

With the corrected kernels, the oracle gate (`maxabs ≤ 1e-5`) **passes** the
binary32-accumulation candidate in `19/19` cases (`evidence/harness-corrected-oracle-wrong.log`),
because binary32-versus-binary64 accumulation deviates by only `~1.8e-7` at
these shapes.

`R002.P`'s archived claim that the oracle gate "rejects the FP32-accumulating
candidate 5/5" was produced with the mis-indexed historical kernels, whose
deviations are enormous (`maxabs ≈ 1.9e36`); it does not demonstrate rejection
of an accumulation-contract violation.

**Implication:** the `1e-5` oracle gate is not a sufficient guard for the
binary64 accumulation contract. Contract-preserving kernels must be gated by
**byte identity at `nw=1`**; the oracle gate remains useful only for bounding
differences against an independent mathematical reference.

## 7. Scope and limits

- The historical `R002.P` archive (including `tools/r002p-common.fs`,
  `tools/r002p-harness.fs`, `tools/r002p-wrong-candidates.fs`, and all evidence)
  is preserved byte-for-byte.
- No production file was modified: no kernel, no pool or scheduler code, no
  numerical contract, and no default binding.
- The shared `bf16-tmp` scratch in `src/bf16.fs` `bf16>f32` is documented as a
  concurrency hazard (see `oracle-repeatability-assessment.md`) but was **not**
  changed; production numerical code is out of scope for this correction round.
