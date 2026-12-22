# R003.F.4C.1 — DeltaNet Feasibility and Reference-Kernel Results

Status: the recovered draft `ssm_delta_f32_exact` **qualifies bit-exactly**
against the incumbent NEON contract on a bounded but adversarial fixture set
(24/24 checks × 3 runs). It is retained as a **qualified reference component**;
no production registration was performed (see REMAINING-WORK.md).

---

## 1. Exact computation dependency inventory

Per token `t`, per value head `h` (0 ≤ h < n_v), with key head `hk = h mod n_k`
and state matrix `S_h [s_k × s_k]` (row-major, "transposed M[row][col]"):

1. `decay[t,h]` (binary64, from `ssm_gate_decay_f32_exact`) and
   `beta[t,h]` (f32 sigmoid) are scalar per (t, h).
2. **State decay** — elementwise: `m'[r][c] = (float)((double)m[r][c] * decay)`
   (single binary64 multiply, single RNE f32 store).
3. **Prediction** — `p = reduce4LC( m' , k )`: a **4-chain binary64 L→R FMA
   reduction** over the 128 columns of the row, where chain `j` accumulates
   elements `c ≡ j (mod 4)`, then reduced as `(a0 + a2) + (a1 + a3) + tail`
   (NEON `fcvtl/fmla` → `fadd v0,v0,v1` → `faddp` → `fadd tail`; verified
   against `src/arm64/generate-ssm.fs::emit-delta`, lines 90–150).
4. **Delta** — `delta = (float)(((double)v − p) * beta)`: binary64 subtract,
   binary64 multiply, single f32 store. (`v` is the V slice of the conv
   output: `v[stride·t + voff + h·128 + row]`.)
5. **Correction** — `m''[r][c] = (float)((double)m'[r][c] + delta·k)`:
   fused binary64 add of an exact 48-bit product, single f32 store.
6. **Output** — `o = (float)(reduce4LC(m'' , q) * (1/sqrt(s_k)))` where the
   scale is the correctly rounded binary64 `1 / sqrt((double)s_k)` and the
   multiply is a single binary64 op before one f32 store.
7. Sequential dependency: `t = 0..B-1` *within one row* only; rows and heads
   are independent (parallelism across `n_v × s_k = 6144` rows for 27B).

Provenance of the contract: `ssm-conv-f32` / `ssm-delta-f32-native`
(`ssm_delta_f32_forth_neon`, Forth-authored ARM64 NEON AOT assembly) — the
same incumbent binding named in `OPERATION-INVENTORY.md`. The GPU kernel must
reproduce this arithmetic **bit-for-bit**, including the unusual 4-chain
reduction order; classic parallel reductions do not do so.

## 2. Recovered kernel design assessment

`ssm_delta_f32_exact` (recovered, `metal/r003f4c-kernels.metal:884-1192`):

- **General path** (`s_k ≠ 128`, single lane per row): every operation
  through the certified binary64 `Sd` library (`sd_mul_exact`/`sd_add_ieee`,
  4B lineage) in exactly the contract's association order, including
  `delta_dot_neon4_exact` which is a literal transcription of the NEON
  reduction (`a0..a3` contiguous-quad chains → `(a0+a2)+(a1+a3)+tail`).
  Bit-exact by construction, modulo the 4B-qualified `Sd`/`sd_sqrt_exact`
  primitives (already used by the certified strict RMSNorm).
- **s_k = 128 fast path** (full SIMD group per row; both 0.8B and 27B):
  register-resident state across all B tokens, DD-pair (float-float)
  arithmetic with conservative guard budgets, and **exact per-token
  fallbacks**: if any input is not "nice" (subnormal/zero/large exponent,
  NaN/Inf), or the DD rounding-ambiguity margin is not exceeded, the row
  recomputes the contract value through the exact 4-chain path.
  - **Order caveat (documented honestly):** the fast path's reduction order
    differs from the contract (per-lane strided chains + butterfly across 32
    lanes vs contiguous-quad chains). Its guards therefore must absorb, in
    addition to DD error, the ~2⁻⁴⁸-scale order difference; the budgets are
    empirically sized for that but are **not formally proven**. The
    qualification below is evidence, not proof; see REMAINING-WORK.md §1.
- `sk == 128` is the production configuration for both Qwen3.5-0.8B and
  Qwen3.8-27B; the fast path is therefore the path that matters in practice.
- The kernel writes the state row back once after all B tokens (register
  residency), preserving the per-row sequentiality at full throughput.

## 3. Independent comparison harness

`forth/qualify-delta.fs` (new, this assignment) — GPU vs `ssm-delta-f32-native`:

- Five-token sequence in three consecutive GPU sub-batches (B = 1 + 2 + 2)
  against a non-zero initial state living only in the per-context GPU state
  buffer (never re-uploaded between sub-batches) → exercises sequential
  dependency, batched prefill, partial batches, and persistent state.
- Full sequence executed a **second time** after reset-by-upload; outputs and
  final state must be bit-identical to pass 1 and to the CPU reference
  (repeatability + state-reset correctness).
- Shapes: 27B `B=5, n_v=48, n_k=16, s_k=128, vstride=10240, voff=4096`;
  0.8B `n_v=16, vstride=6144, voff=4096`; synthetic `s_k=6` (one quad + 2
  tail) and `s_k=7, n_v=2, n_k=2` (tail + key-head wrap) for the general path.
- Adversarial injections: decay exactly 1.0; decay `exp(-70)` (outside the
  fast-path "nice" guard → forces the exact decay path); beta 0.0 / subnormal
  / 1.0 (subnormal forces the exact delta fallback); all-zero state row;
  min-subnormal state element; a ±1e3 cancellation pair with k=1.0 placed
  **across accumulation chains 0 and 1** of the contracted reduction; a 1e4
  v element. Deterministic LCG fixtures (same generator as the Conv1D
  harness), canaries on all downloaded buffers, stack-balance checks.

## 4. Results

| Run | Layer | Checks | Summary |
|---|---|---|---|
| `qualify-delta-debug-d2.log` | MTL_DEBUG_LAYER=1 | **24/24 PASS** | live_bufs=0 live_grps=0 depth=0 fdepth=0 |
| `qualify-delta-debug-repeat-d3.log` | MTL_DEBUG_LAYER=1 (repeat) | **24/24 PASS** | identical modulo timing |
| `qualify-delta-nodebug-d4.log` | no debug layer | **24/24 PASS** | identical checks |

Per case: outputs, final state, repeat outputs, repeat state, canaries,
stack balance — all `diffs=0`.

Microbenchmark (wall time per begin→encode→commit→blocking-wait cycle, warm,
20 iters, 27B shape `n_v=48 n_k=16 s_k=128 B=1`, single encode):

| Shape | debug layer | non-debug |
|---|---|---|
| delta B=1 27B-shape | 893.4 / 1008.4 µs | 593.3 µs |

Timing class: warm client round-trip including the blocking wait, on real
hardware but with **uninitialized scratch slot contents** (fallback paths may
trigger on garbage patterns) — an order-of-magnitude feasibility probe, not a
production throughput claim. For context only: the R4B handoff measured the
entire 48-layer CPU DeltaNet island at ≈154–161 ms per 16 decode steps
(≈9.6–10 ms/step) — the GPU kernel computes the same per-step recurrence
outputs in ≲1 ms for all 6144 rows, so the optimization target named in the
handoff (removing the 48 CPU islands) remains credible, subject to
command-buffer fusion and integration costs.

## 5. Optimization strategies (credible, not yet pursued)

1. **Guard work:** formally bound the fast-path error budget (DD error +
   order difference) or restructure the fast-path reduction into the exact
   4-chain order (e.g. 4 threads per row × sequential 32-element chains), then
   widen randomized adversarial sweeps. Until then the exact fallback is the
   safety net.
2. **Fusion:** the entire linear core (sigmoid → gate/decay → conv1d →
   commit_hist → l2 → delta → ssm_norm → silu_mul → ssm_out → residual →
   FFN → residual) is already recordable in one `MTLCommandBuffer` by the
   gx-ctx recorders; the remaining work is production registration and
   per-layer state offsets (see RECURRENT-STATE-DESIGN.md §6).
3. **Batch re-use:** for B > 1 the fast path already keeps state rows in
   registers across all tokens of one subtask; the persistent buffer traffic
   is one row load + one row store per row per command buffer.
4. **Avoiding the F32 fallback stalls:** injections show fallbacks are rare in
   normal data; a cheap host-side "numerically boring" data policy check
   (weights/activations finite and normal-range) could select fast vs exact
   dispatch paths deterministically, mirroring the 4B RMSNorm strategy.
