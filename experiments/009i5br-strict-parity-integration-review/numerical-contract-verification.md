# 009I.5B.R — Numerical contract verification

Independent verification of the numerical contract of the integrated
strict-parity BF16 and FP16 fused2 pre-widened LDNP kernels
(`r002-bf16-f2-pw-ldnp`, `r002-f16-f2-pw-ldnp`), R002.C Step 2.

All checks below were re-executed by this review against the current
production tree at `aedcb65a1c5d04a4d8d44ab649b9078ab12357fe`. Raw outputs are
in `evidence/logs/`.

## 1. Implementation identity with the qualified research candidates

| Check | Method | Result |
|---|---|---|
| Generator is the research generator | `diff` + SHA-256 of `src/arm64/generate-r002-strict.fs` against `experiments/r002-m3-max-hardware-optimization/kernels/generate-r002-u16-gemv.fs` in the R002 worktree | **byte-identical** (`99ccb42b…`, 27,063 bytes both sides) |
| Only the qualified kernel is emitted | `nm -gU` on both production dylibs | `libforth_r002_strict_bf16.dylib` exports **only** `_r002_bf16_f2_pw_ldnp`; `libforth_r002_strict_f16.dylib` exports **only** `_r002_f16_f2_pw_ldnp`. The other four research suite members are not built into production. |
| Emit drivers select the qualified variant | `emit-r002-strict-{bf16,f16}.fs` call `emit-f2-pw-clean` with exactly the argument tuples used by the research generator's own default block (generator lines 716 / 722) | matches |
| Production code is instruction-identical to the archived research build | `objdump -d` of the production dylib vs `build/r002/libforth_r002_{bf16,f16}.dylib` in the R002 worktree; per-function extraction, encoding-word and mnemonic comparison | **253 / 250 instructions, all 253 / 250 encodings identical, mnemonics identical** (only the printed absolute branch targets differ, by the function base offset `0x850 → 0x2a0`) |
| Rebuild reproducibility | re-emit + `clang` into a scratch directory | emitted `.s` byte-identical; `__TEXT,__text` section bytes byte-identical; instruction encodings identical to research. The whole-file SHA-256 differs **only** because the linker stamps a fresh `LC_UUID` per link (evidence: `evidence/logs/dylib-pre.txt`, `dylib-post.txt`, `instruction-identity/`) |

Note on the reproducibility claim: the archived statement that the dylibs
"rebuild byte-identically: NO DRIFT" is accurate for the emitted assembly, the
code section and the instruction stream, but the whole-file SHA-256 of the two
new strict dylibs is **not** a stable handle — a fresh link produces a different
`LC_UUID`. This is a documentation nuance, not a correctness issue.

## 2. Numerical contract of the emitted kernel

Structural census of the emitted production functions
(`evidence/logs/instruction-identity/p-{bf16,f16}.mn`):

| Property | BF16 | FP16 | Verdict |
|---|---:|---:|---|
| `fmla` instructions | 37 | 37 | all `fmla.2d` — **binary64 accumulation** |
| Any binary32 accumulate (`fmla.*s`, `fmadd.*s`, `fadd.*s`) | 0 | 0 | **none present** |
| Narrowing sites | `fcvtn v0.2s, v0.2d` (2 rows) + `fcvt s0, d0` (1-row tail / K>8192 fallback) | same | **exactly one binary32 rounding per output row** |
| Weight widening | 18 × `shll/shll2 .4s … #16` (BF16 `u16 << 16`) | 0 × `shll`, `fcvtl .4h` used instead | correct per format |
| Activation widening | `fcvtl/fcvtl2 .2d` from binary32 | same | exact binary64 |
| Reduction tree | `fadd v0,v1`; `fadd v2,v3`; `fadd v0,v2`; same for `v4..v7`; `faddp v0,v4` | same | 4-accumulator `fused2` tree |
| ABI preservation | `sub sp,#96`; `stp x19,x20 / x21,x22 / d8,d9 … d14,d15`; matching `ldp` + `add sp` in the epilogue | same | callee-saved `x19..x22`, `d8..d15` saved/restored |
| Pre-widened stack buffer | 4 × 16 KiB, each page probed (`str xzr,[sp]`) | same | macOS guard-page safe |
| K > 8192 | branches to a non-prewidened 1-row path with the same 4-accumulator tree and a single `fcvt s0, d0` | same | fallback present |

## 3. Independent re-execution of the numerical fixtures

Both fixtures were re-run from the repository root against the production tree.

### Canary (`tools/009i5b-canary.fs`) — `evidence/logs/indep-canary.out`

```
009I5B_BINDING sweep=bf16.r002.f2_pw_ldnp candidate_xt=r002-bf16-f2-pw-ldnp reference_xt=gemv-bf16-f32-forth-fused2
009I5B_SWEEP  kind=gemv sweep=bf16.r002.f2_pw_ldnp cases=96 cumulative_fails=0
009I5B_BINDING sweep=f16.r002.f2_pw_ldnp  candidate_xt=r002-f16-f2-pw-ldnp  reference_xt=gemv-f16-f32-forth-fused2
009I5B_SWEEP  kind=gemv sweep=f16.r002.f2_pw_ldnp  cases=96 cumulative_fails=0
009I5B_NW_INVARIANCE … M=4096 K=1024 nw=8  bytes_differ=0   (both formats)
009I5B_NW_INVARIANCE … M=1025 K=5120 nw=8  bytes_differ=0   (both formats)
009I5B_NW_INVARIANCE … M=1025 K=5120 nw=10 bytes_differ=0   (both formats)
009I5B_SUMMARY cases=198 fails=0  canary_bytes_bad_total=0 bytes_differ_total=0  status=PASS
```

Exit status 0. Byte-for-byte identical to the archived
`evidence/logs/canary.out`. This covers: accumulation-tree compatibility
(96 edge shapes per candidate against the **production fused2 incumbents**, not
pooled aggregates), canary guard integrity (198 cases × 6 guard regions,
`canary_bytes_bad_total = 0`), shape/alignment/tail behaviour (K ∈ {0,1,7,8,9,
15,16,17,33,513,5120,8200} — including the K>8192 fallback — and odd M), and
worker partition invariance at nw=8 and nw=10 including the odd-M 27B shape
(M=1025).

### Adversarial binary64 fixture (`tools/009i5b-adversarial.fs`) — `evidence/logs/indep-adversarial.out`

```
kernel=wrong.bf16.f32acc      got_r0_u32=$0          mismatches=8  expect_bad=-1
kernel=bf16.portable          got_r0_u32=$40780000   mismatches=0  expect_bad=0
kernel=f16.portable           got_r0_u32=$40780000   mismatches=0  expect_bad=0
kernel=bf16.fused2            got_r0_u32=$40780000   mismatches=0  expect_bad=0
kernel=f16.fused2             got_r0_u32=$40780000   mismatches=0  expect_bad=0
kernel=bf16.r002.f2_pw_ldnp   got_r0_u32=$40780000   mismatches=0  expect_bad=0
kernel=f16.r002.f2_pw_ldnp    got_r0_u32=$40780000   mismatches=0  expect_bad=0
009I5B_ADV_SUMMARY cases=7 fails=0  status=PASS
```

Exit status 0. **The deliberately incorrect FP32-accumulation control
(`wrong.bf16.f32acc`) remains detectable on all 8 rows**, while both candidates,
both production incumbents and both portable serial references produce the exact
binary32 value `0x40780000` (3.875) at K=264, M=8. A candidate that regressed to
binary32 accumulation would fail this fixture exactly like the control.

### Fail-closed exit discipline (R002.C F1/F2)

| Mode | Exit | Summary |
|---|---:|---|
| `009I5B_SELFTEST=canary` (corrupt one guard byte) | **1** | `cases=198 fails=1 canary_bytes_bad_total=1 bytes_differ_total=0 status=FAIL` |
| `009I5B_SELFTEST=numeric` (perturb one output by 1 ULP) | **1** | `cases=198 fails=1 canary_bytes_bad_total=0 bytes_differ_total=1 status=FAIL` |

Both injection modes are detected and produce a non-zero exit. Evidence:
`evidence/logs/indep-canary-selftest-{canary,numeric}.out`.

## 4. Contract record fields actually published

Resolved by `probes/009i5br-binding-report.fs`
(`evidence/logs/binding-report.out`) in every selection state:

| Field | Pooled strict | Single strict | Incumbent |
|---|---|---|---|
| tier | 3 (`TIER-FUSED2`) | 3 | 3 |
| declared concrete GEMV | `r002-{bf16,f16}-f2-pw-ldnp` | same | `gemv-{bf16,f16}-f32-forth-fused2` |
| GEMM raw | `gemm-{bf16,f16}-f32-raw` | same | same |
| GEMM single | `gemm-{bf16,f16}-f32-forth-neon` | same | same |
| GEMM op-mm | `pool-gemm-*` / `gemm-*-forth-neon` | `gemm-*-forth-neon` | same |
| `max-b` | 0 | 0 | 0 |
| pool-safe / worker-invariant | 1 / 1 | 1 / 1 | 1 / 1 |
| m-parity / min-k / k-blk / min-align | 0 / 0 / 0 / 0 | same | same |
| batch-capable | 1 | 1 | 1 |

Dispatch-time enforcement (`src/kernel-contract.fs`) was read to confirm the
meaning of each permissive field: `contract-max-b` refuses only when
`mx <> 0 and B > mx`; `contract-m-parity` refuses only when the flag is set and
M is odd; `contract-min-k` only when set and `K < mk`; `contract-k-blk` only when
set and `K mod (kb*32) <> 0`; `contract-min-align` only when set and the W
remainder is non-zero. With every field at 0 the candidates impose **no shape,
alignment, tail or B restriction**; the only enforced preconditions are
`pool-safe` and `worker-invariant`, both satisfied.

### `max-b=1` restriction interpretation — confirmed correct

`src/kernel-contract.fs:446` reads `mx 0<> B mx > and if throw`, so `max-b = 0`
means *no B restriction* and `max-b = 1` would refuse every batched GEMM. The
R002.C Step-2 record sketch's `max-b=1` is therefore correctly rejected: the
candidates are GEMVs that only ever execute at B=1, while the record's `max-b`
governs the batched GEMM path, which is unchanged. Publishing `max-b=0` keeps
the GEMV/GEMM pair numerically compatible and preserves effective batching.
The final contract records accurately describe the supported operation domain.

## 5. Gate eligibility and the load-bearing nature of qualification

`probes/009i5br-model-invocation.fs` installed a delegating proxy into the pool
GEMV slots and observed:

```
009I5BR_GATE_UNQUALIFIED_PROXY bf16_pair_eligible=0  f16_pair_eligible=0
009I5BR_GATE_QUALIFIED_PROXY   bf16_pair_eligible=-1 f16_pair_eligible=-1
```

An unqualified token in the pool GEMV slot is refused by `contract-pair-eligible?`
(GATE-FAIL-TIER-MISMATCH at `src/kernel-contract.fs:389`), and the production
prefill falls back with `fb=custom-op`, `eff_batch=1`. After qualifying the same
proxy at `TIER-FUSED2` the gate passes and `eff_batch=8, fb=none, sig=match`.
This independently confirms that (a) the batch gate is fail-closed, and (b) the
candidates' own `TIER-FUSED2` qualification in `src/r002-strict-native.fs` is
load-bearing for batch eligibility rather than decorative.

## 6. Conclusion

The integrated BF16 and FP16 implementations **are** the qualified research
candidates: the generator is a byte-identical copy, only the qualified function
is emitted, and the emitted code is instruction- and encoding-identical to the
archived research build. Strict fused2 accumulation-tree compatibility, binary64
accumulation, single-rounding-per-row, ABI and register preservation, shape /
alignment / tail behaviour, worker-partition compatibility and the deliberately
incorrect FP32 control are all independently confirmed. No correctness criterion
was relaxed and no greedy-token substitution was used anywhere in this review.

**No numerical defect found.** One documentation nuance is recorded in §1
(whole-file dylib hash is not a stable reproducibility handle because of the
linker `LC_UUID`).
