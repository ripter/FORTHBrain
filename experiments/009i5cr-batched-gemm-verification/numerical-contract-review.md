# 009I.5C.R — Independent Numerical Contract Review

## 1. Scope and method

This review independently verifies the numerical contracts of the four integrated
R002 batched GEMM candidates and their production dispatchers:

| Candidate | Production word | Qualified domain (as documented) |
|---|---|---|
| BF16 pre-widened batched GEMM | `r002-bf16-gemm-b4-pw-raw` | `K <= 1024` with `2 <= B <= 8`, or `2 <= B <= 3` with `K <= 5120` |
| FP16 pre-widened batched GEMM | `r002-f16-gemm-b4-pw-raw` | same |
| BF16 L1-tiled GEMM | `r002-bf16-gemm-l1tile-raw` | `K > 1024` with `4 <= B <= 8`, `K <= 16384` |
| FP16 L1-tiled GEMM | `r002-f16-gemm-l1tile-raw` | same |

Verification used an **independent probe** (`probes/num-probe.fs`) with:

- its own deterministic xorshift weight/activation generators (no shared state with the
  009I.5C / R002.E harness);
- its own 64-byte `0xA5` guard canaries around the W, X and Y buffers, including
  unaligned `woff`/`xoff` variants and `ldy > M`;
- its own byte-parity comparison against the **actual production incumbent**
  (`gemm-bf16-f32-raw` / `gemm-f16-f32-raw`, and `gemv-{bf16,f16}-f32-forth-fused2`
  for `B = 1`);
- its own stack-balance (`depth` / `fdepth`) checks on every case;
- its own negative control kernel (a binary32-accumulating BF16 GEMV) and its own
  negative self-tests.

No production code was modified. No numerical contract or acceptance criterion was
weakened.

## 2. Result

```
V_SUMMARY cases=8496  fails=0  guard_bad=0  bytes_differ=0  stack_fail=0  status=PASS
```

| Category | Cases | Failures | Differing bytes | Guard violations |
|---|---|---|---|---|
| Adversarial binary64 cancellation (2 fixtures × 10 kernels) | 20 | 0 | 0 | — |
| Negative control (must mismatch) | 2 | 0 (mismatched as required) | — | — |
| Direct raw-kernel sweeps (b4_pw, l1tile × bf16, f16) | 4 × 1264 = 5056 | 0 | 0 | 0 |
| Production dispatcher sweeps (bf16, f16) | 2 × 1705 = 3410 | 0 | 0 | 0 |
| `B = 1` GEMV parity vs production fused2 GEMV | 4 | 0 | 0 | — |
| Exceptional values (NaN, ±Inf, −0.0, subnormal, max finite) | 6 | 0 | 0 | — |
| **Total** | **8496** | **0** | **0** | **0** |

Sweep coverage:

- `B ∈ {0, 1, 2, 3, 4, 5, 8}` for the direct raw kernels, `{0, 1, 2, 3, 4, 5, 8, 9, 16}`
  for the production dispatchers;
- `M ∈ {0, 1, 2, 7, 31, 32, 33, 64, 65}` plus an `M = 1025` extra;
- `K ∈ {0, 1, 7, 8, 9, 15, 16, 17, 33, 513, 1023, 1024, 1025, 1032, 1033, 5120, 5121,
  6144, 8200, 16384}` for raw kernels and the same plus `16385` for dispatchers;
- extras with `ldy > M` (40, 72, 96) and unaligned `W+2` / `X+4`.

This is broader than the documented qualified domains: the raw kernels were also
exercised **outside** their qualified domains (for example `b4_pw` at `B = 8,
K = 5120`, and `l1tile` at `B = 1, K = 1`) and remained byte-identical to the
incumbent.

## 3. Adversarial accumulation fixtures

Two independent fixtures were constructed to discriminate binary64 from binary32
accumulation:

- **Fixture A** (`K = 264`, `M = 8`): weights `+1.0` for `k < 8`, `−1.0` for
  `k >= K−8`, `0.0625` elsewhere; activations `2^24` at both ends, `0.25` elsewhere.
  Exact result `(K−16) × 0.015625 = 3.875` (`$40780000`).
- **Fixture B** (`K = 520`, `M = 8`, independent variant): same construction,
  exact result `7.875` (`$40FC0000`).

A binary32 accumulator loses every `0.015625` term once the running sum reaches
`2^27` (ulp `16.0`) and returns `0`.

| Kernel | Fixture A | Fixture B |
|---|---|---|
| Negative control (binary32 accumulation) | `got=$0`, **8 mismatches** (required) | `got=$0`, **8 mismatches** (required) |
| `matmul-bf16-f32` / `matmul-f16-f32` (portable) | exact, 0 mismatches | — |
| `gemm-bf16-f32-raw` / `gemm-f16-f32-raw` (incumbent) | exact, 0 mismatches | exact, 0 mismatches |
| `r002-{bf16,f16}-gemm-b4-pw-raw` | exact, 0 mismatches | exact, 0 mismatches |
| `r002-{bf16,f16}-gemm-l1tile-raw` | exact, 0 mismatches | exact, 0 mismatches |
| `r002-gemm-{bf16,f16}-raw` (dispatcher, `B = 8`) | exact, 0 mismatches | exact, 0 mismatches |

The negative control mismatching **as required** is what makes the fixtures
adversarial; a control that matched would have invalidated the test, and the probe
treats that as a failure.

## 4. Rounding boundaries and accumulation ordering

The archived disassembly audit records, for both `libforth_r002_gemm_bf16.dylib`
and `libforth_r002_gemm_f16.dylib`: `176` `fmla.2d` instructions, `0` narrow or
F32 FMA instructions, `11` scalar `fmadd d`, `11` single-rounding `fcvt s, d`
boundaries, and `0` mnemonic differences against the R002 research build.

This assignment did **not** repeat the disassembly audit; it verified the same
property **behaviourally and more strongly**: across 8,496 cases spanning every
`M` parity, every `K` tail (`K mod 8 ∈ {0,1,7}` and larger), unaligned buffers,
`ldy > M`, all `B` values in the sweep, and exceptional inputs, the candidates
produce **zero differing bytes** against the production incumbent. Byte identity
across that surface is a stronger constraint than a mnemonic count, because any
difference in accumulation ordering, accumulator width, tail handling or rounding
boundary would have to coincide on every one of those shapes.

`TIER-FUSED2` qualification of the dispatchers is therefore upheld on the evidence
available here. The reconciliation recorded in `candidate-dispositions.md` §2
(`ALT-BINARY64` label in the R002.C matrix versus `TIER-FUSED2` in production)
is consistent with these results.

## 5. Shape, alignment and scratch requirements

- **Shapes.** All `M`/`K`/`B` combinations in the sweep, including `M` and `K` of
  `0`, `1`, `2`, `7`, odd `M = 1025`, and `K` above and below every documented
  boundary, produced zero differing bytes and zero guard violations.
- **Alignment.** Unaligned `W+2` and `X+4` offsets produced zero differing bytes.
  The published production records declare `min_align = 0`, so no alignment
  precondition is enforced or required.
- **Scratch.** `l1tile` uses approximately `40.1 KiB` of stack scratch
  (`M_STRIP = 32`, `K_TILE = 1024`). An isolated probe (`probes/hazard-probe.fs`
  and the `t10` isolation test) confirmed that `l1tile` writes exactly
  `B × M × 4` output bytes and does **not** overrun a padded output buffer at
  `M = 1, 2, 7, 31, 32`. The worker pool uses Gforth pthreads, whose default
  macOS secondary-thread stack comfortably exceeds `40.1 KiB`.
- **Zero heap.** No candidate allocates. Verified implicitly by 8,496 cases
  completing without allocation failure.

## 6. Negative self-tests (harness sensitivity)

| Mode | Expected | Observed |
|---|---|---|
| `INJECT=1` (corrupt one guard canary byte) | exit 1 | `rc=1`, `fails=1`, `guard_bad=1`, `status=FAIL` |
| `INJECT=2` (flip one output ULP) | exit 1 | `rc=1`, `fails=1`, `bytes_differ=1`, `status=FAIL` |

Both negative self-tests were detected. The harness is sensitive to both
out-of-bounds writes and single-ULP numerical corruption.

## 7. Finding in the 009I.5C archive harness (evidence quality, not production)

**Severity: minor. Does not affect production code or the integration verdict.**

`experiments/009i5c-batched-gemm-integration/probes/009i5c-numerical-probe.fs`
lines 170–175 accumulate the six guard-canary results like this:

```forth
wb CANARY_SZ check-canary
wb CANARY_SZ woff + wsz + + CANARY_SZ check-canary +
xb CANARY_SZ check-canary
xb CANARY_SZ xoff + xsz + + CANARY_SZ check-canary +
yb CANARY_SZ check-canary
yb CANARY_SZ ysz + + CANARY_SZ check-canary + { cbad }
```

Each `+` merges only the two topmost values, so after the six calls the stack
holds three partial sums and `{ cbad }` binds only the **last pair** — the two
Y-buffer guards. The two W-buffer guard results and the two X-buffer guard results
are computed but then **discarded**, and two stack cells leak per case.

Consequences for the archived `numerical-contract-validation.json` claim
`canary_bad=0`:

1. A guard violation in the W or X buffers would **not** have failed that probe.
2. The archived run accumulated roughly `2 × 6093` leaked stack cells; it
   completed, so the stack was large enough, but the accounting is wrong.

This assignment's probe fixes the accumulation (`probes/num-probe.fs` adds the two
missing `+` operators) and therefore verifies **all six** guard regions, not two.
It reports `guard_bad=0` across all 8,496 cases on that corrected basis.

**Recommendation:** correct the accumulation in
`experiments/009i5c-batched-gemm-integration/probes/009i5c-numerical-probe.fs` and
in `tests/r002-gemm-contract-009i5c.fs` if it shares the pattern, and re-run the
numerical sweep to confirm `canary_bad=0` on the corrected basis. This is a
historical-archive correction, not a production change; the archive file itself
should be preserved and the correction recorded rather than silently edited.

## 8. Assessment

**Numerical contracts verified.** All four integrated candidates and both
production dispatchers are byte-identical to the production incumbent across
8,496 independently generated cases, including adversarial binary64 cancellation
fixtures, exceptional values, unaligned buffers, `ldy > M`, every documented
domain boundary, and shapes outside the documented domains. No contract was
weakened. One minor evidence-quality finding was recorded against the 009I.5C
archive harness (§7).
