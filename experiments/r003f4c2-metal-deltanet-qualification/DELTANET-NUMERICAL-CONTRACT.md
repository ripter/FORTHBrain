# R003.F.4C.2 — DeltaNet Numerical Contract

Date: 2026-12-22. Branch: `feature/metal-deltanet-conv1d` (continuing; no new
branch or worktree). Starting commit: `80575f2`.

Companion documents: `GUARD-ANALYSIS.md` (fast-path guard soundness),
`CANDIDATE-DISPOSITIONS.md` (integration dispositions), `REPORT.md`.

---

## 1. Scope and provenance

The contract below is the **executed arithmetic** of the incumbent native CPU
operator, transcribed from the Forth-authored ARM64 NEON generator
`src/arm64/generate-ssm.fs :: emit-delta` (lines 35–237, exported as
`ssm_delta_f32_forth_neon`, bound through `src/arm64/bind-ssm.fs` and
`src/ssm-native.fs` as `ssm-delta-f32-native`). The CPU reference used by every
test in this assignment is that operator, executed on the host.

The GPU candidate is `ssm_delta_f32_exact` in
`experiments/r003f4c2-metal-deltanet-qualification/metal/r003f4c2-kernels.metal`
(corrected copy of the recovered `experiments/r003f4c-metal-deltanet-conv1d/
metal/r003f4c-kernels.metal`).

An independent Python model of both sides —
`tools/delta_model.py` — was validated against the hardware: on three fixtures
the incumbent model reproduces the native CPU bit-for-bit (outputs **and**
persistent state, `0` differing elements) and the fast-path model reproduces
the recovered GPU kernel bit-for-bit, including its rejection decisions
(`evidence/campaign-*`, `evidence/counterexample-*`).

## 2. Data representations

| Quantity | Representation | Layout |
|---|---|---|
| Persistent state | binary32, `n_v · s_k · s_k` | row-major `[h][row][col]` ("transposed M"), `row` indexes the value dimension, `col` the key dimension |
| `q`, `k` | binary32, `n_k · s_k` per token | `hk = h mod n_k`; `q` occupies the first `key_dim` elements of the per-token `qk` buffer, `k` the next `key_dim` |
| `v` | binary32 slice of the Conv1D output | `v[t·v_stride + v_col_offset + h·s_k + row]` |
| `decay` | **binary64**, one per value head | `decay[t·n_v + h]` (from `ssm_gate_decay_f32_exact`) |
| `beta` | binary32, one per value head | `beta[t·n_v + h]` (sigmoid output) |
| Output | binary32, `n_v · s_k` per token | `out[t·value_dim + h·s_k + row]` |

Persistent state is the only mutated buffer; delta values are transiently
written into the output array (pass 1) and overwritten by the final outputs
(pass 2).

## 3. Incumbent arithmetic (executed, not mathematical)

For one token, for each value head `h` (`hk = h mod n_k`):

```
scale   = fl64(1 / fl64(sqrt(fl64(s_k))))            once per call
δ_h     = decay[h]            (binary64)
β_h     = fl64(beta[h])       (exact widening)

pass 1 (every row r of the head, rows independent):
  for each column c:
      m'[c] = fl32( fl64( m[c] · δ_h ) )             stored back to the state
  p  = ((a0 + a2) + (a1 + a3)) + tail                binary64, RNE
       a_j = chain of binary64 FMA term) over c ≡ j (mod 4), c increasing
       tail = chain of binary64 FMA over the last (s_k mod 4) columns
  delta = fl32( fl64( fl64(v[r] − p) · β_h ) )       stored into out[r]

pass 2 (every row r of the head):
  delta_f32 = fl32 value re-read from out[r]
  for each column c:
      m''[c] = fl32( fl64( m'[c] + delta_f32 · k[c] ) )     fused binary64
  S  = same 4-chain reduction over m''·q
  out[r] = fl32( fl64( S · scale ) )
```

Consequences that a GPU candidate must reproduce exactly:

1. **Every binary32 store is a double rounding** — a binary64 operation
   followed by `fcvtn` (round-to-nearest-even). The fused multiply-add is the
   only operation with a single rounding.
2. **The chain order is `(a0+a2)+(a1+a3)+tail` with `a_j` collecting
   `c ≡ j (mod 4)`** — four interleaved chains of length `⌈s_k/4⌉` reduced in
   one fixed association. Any classical parallel reduction differs.
3. **The prediction uses the *rounded* decayed state** `m'`, and the output
   reduction uses the *rounded corrected* state `m''`.
4. **The delta is binocular**: computed in binary64, rounded once to binary32,
   then reused from the output array — so the correction uses the rounded
   delta, not the binary64 one.
5. `s_k = 0` or `n_v = 0` returns immediately (no writes). Rows and heads are
   independent; only the token index is sequentially dependent.

## 4. Exceptional behaviour of the incumbent

| Situation | Incumbent behaviour |
|---|---|
| Subnormal result of a binary32 store | Preserved (ARM64 `FPCR.FZ = 0`; verified against the host reference and consistent with the R003.F.4B hardware probe of the GPU/CPU difference) |
| Subnormal operand | Preserved in binary64 arithmetic and in `fcvtl`/`fcvtn` |
| Binary64 overflow | `+Inf`/`−Inf` (f32-typed inputs cannot overflow binary64 unless `decay` itself is astronomically large) |
| Signed zero | IEEE-754 rules through FMA/multiply/add; e.g. `(−0)·k = −0`, `(+0) + (−0) = +0` |
| NaN | NEON propagates the operand payload (quieted); the reference keeps the payload bits |
| Tail (`s_k mod 4 ≠ 0`) | Scalar FMA chain appended after the four vector chains |

## 5. Measured Apple-GPU arithmetic (this machine)

`metal/probe_ftz.metal` + `forth/probe-ftz.fs`, compiled through the same
bridge with `compile_flags = 0` (`fastMathEnabled = NO`), run under
`MTL_DEBUG_LAYER=1` (`evidence/probe-ftz.log`, raw bit patterns in
`evidence/probe-ftz-results.bin`):

| Property | Result | Probe case |
|---|---|---|
| Subnormal **inputs** treated as zero (DAZ) | **Yes** | 1, 6, 12, 13 (`2^-126 + 2^-127 → 2^-126`, `2^-149 · 1 → 0`) |
| Subnormal **outputs** flushed to zero (FTZ) | **Yes** | 0 (`2^-70 · 2^-70 → 0`), 2 (`−2^-149 → −0`) |
| Error-free `two_prod` residue flushed when subnormal | **Yes** | 3 (`fma(x,x,−x²)` for `x = 2^-51(1+2^-23)` → `0`, IEEE would give `2^-148`) |
| Residual kept when normal | Yes | 14 (`2^-97` preserved) |
| `a*b + c` contracted to `fma(a,b,c)` | **Yes** | 4 (`2^-46` instead of `0`), 5 |
| No reassociation | Yes | 8 (`(x+y)+z = 1.0`, `x+(y+z) = 1+2^-23`, both preserved) |
| NaN payload canonicalised to `0x7FC00000` | **Yes** | 9, 10 |
| Signed-zero rules preserved | Yes | 11 |

These facts are properties of the *device*, not of one shader: they are what
the recovered fast path (double-single +/- hardware arith) actually experiences.

## 6. The Metal candidate

### 6.1 General path (`s_k ≠ 128`, one lane per row)

A literal transcription of §3 through the R003.F.4B-certified software
binary64 library (`Sd`): identical chain structure, identical double rounding,
no hardware floating-point arithmetic. Bit-exact by construction; the tail
cases in the campaign (`s_k ∈ {6,7,127,129}`) confirm it on hardware.

### 6.2 Fast path (`s_k = 128`, the production configuration)

* State row resident in four registers per lane over all `B` tokens, written
  back once per dispatch (equivalent to the incumbent's per-token stores
  because rows are independent).
* `decay` truncated to a float-float pair (`sd_to_dd`, ≤ 2^-48 relative).
* Doubles-single (`DdPair = float+float`, ≈48 significant bits) accumulation
  with per-lane strided chains and a 32-lane butterfly — **a different
  reduction order and a different accumulator precision from §3**.
* Three guarded steps (decay, delta, correction) plus a guarded output step;
  each guard either certifies the double-single value or falls back to the
  exact software-binary64 transcription for that step.
* Under FTZ/DAZ the double-single library silently loses error terms; see
  `GUARD-ANALYSIS.md` for the resulting unsoundness and the correction.

### 6.3 Where the Metal fast path differs from the incumbent

| # | Aspect | Incumbent | Fast path | Handling |
|---|---|---|---|---|
| D1 | Reduction order | 4 chains by `c mod 4`, `(a0+a2)+(a1+a3)+tail` | 32 lanes × 4 elements, 5-level butterfly | Difference bounded by the guard budget |
| D2 | Accumulator precision | binary64 (53 bit) | float-float (~48 bit) | Guard budget |
| D3 | Rounding of a store | double rounding (binary64 then binary32) | single rounding of a ~48-bit value | Guard budget (both errors ≪ 2^-25 ulp) |
| D4 | `decay` | full binary64 | 48-bit truncation | 10^-12 relative slack (≈ 2^14× the truncation error) |
| D5 | Subnormal intermediate handling | preserved | **flushed (FTZ/DAZ)** | Corrected guard: absolute floor (see `GUARD-ANALYSIS.md`) |
| D6 | `a*b+c` contraction | FMA already in the contract |不止 explicit FMA + contraction in second-order terms | Second-order |
| D7 | NaN payload | propagated | canonicalised by the device | Not exercised by the fast path (NaN is excluded from the fast domain); the exact fallback's payload behaviour is still to be qualified (§7) |
| D8 | Guaranteed fallback | n/a | per element / per row / per token | Never silent |

## 7. Mathematical equivalence vs execution equivalence

Over the reals, §3 and §6 compute the same recurrence. Under the actual
floating-point execution they do not: the incumbent's value is a specific
sequence of binary64 roundings, the fast path's value is a different rounding
of a nearly exact value, and the two agree **only** when the certificate in
`GUARD-ANALYSIS.md` shows that the true difference is smaller than the distance
to the nearest binary32 rounding boundary. That certificate is the contract; a
randomised agreement of the two implementations is not.

## 8. Generator / shader / contract agreement

* `tools/assemble_kernels.py` rebuilds the merged shader from the R003.F.4B
  archive, the R003.F.4C tables and this assignment's kernels; `--check`
  confirms the committed merged file matches a fresh assembly.
* The R003.F.4C table generator (`gen_r003f4c_kernels.py`) reproduces
  `r003f4c-tables.metal` byte-for-byte (verified at the start of this
  assignment).
* The contract in §3 was re-read from the generator itself, not from a
  summary; the tail/association/order statements are the assembly's, and the
  Python model reproduces the reference bit-for-bit on every fixture run.

## 9. Model validation

| Check | Result |
|---|---|
| Python incumbent model vs native CPU (3 fixtures incl. counterexample) | `0` differing output and state elements |
| Python fast-path model (with the measured DAZ/FTZ/contraction behaviour) vs recovered GPU kernel | `0` differing elements, identical fast/fallback decisions |
| Python fast-path model vs corrected GPU kernel | `0` differing elements |
