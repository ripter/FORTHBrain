# R003.F.4B — Candidate Dispositions

Every kernel and architectural candidate evaluated during R003.F.4B is recorded here with its exact numerical outcome, measured performance, and final disposition.

---

## 1. Residual Addition Kernels (`metal/r003f4b-kernels.metal`)

| Candidate | Description | Numerical Qualification | Measured GPU Cost (27B `B=1` / `B=32`) | Disposition |
|---|---|---|---|---|
| `vec_add_f32_hw_probe` | Raw Metal hardware FP32 `a + b` (`compile_flags = 0`) | **FAILED** — Apple M3 Max hardware FP32 flushes subnormal inputs and outputs to zero (`156 / 1,024` edge diffs, `1,024 / 4,096` cancellation diffs) | Probe only | **REJECTED** (retained as empirical probe) |
| `sd_add_ref` (inherited from R003.F.4A) | Existing software binary64 add | **INCOMPATIBLE SIGNED-ZERO** — returns `-0.0` (`sd_zero(1u)`) for `(+0)+(+0)` and exact cancellations `x+(-x)` | — | **NOT USED FOR RESIDUAL** (preserved untouched for existing BF16/SiLU callers) |
| **`vec_add_f32_exact`** | Normal-finite FP32 fast path + exact IEEE-754 RNE `sd_add_ieee` fallback for zeros/subnormals/overflow/Inf/NaN | **PASSED (`26 / 26` suites, `0` bit diffs)** including 32×32 IEEE edge matrix, cancellation, odd lengths, `B=1..32`, `1M` elements, in-place `dst==a/b/ab`, canaries, `MTL_DEBUG_LAYER=1` | **`14 µs` / `20 µs`** | **INTEGRATED (Production)** |

---

## 2. Strict RMSNorm Kernels (`metal/r003f4b-kernels.metal`)

| Candidate | Description | Numerical Qualification | Measured GPU Cost (0.8B `B=1` / 27B `B=1` / 27B `B=32`) | Disposition |
|---|---|---|---|---|
| `rmsnorm_r1_sd_exact` | Single-thread exact left-to-right binary64 (`Sd`) sum + exact `Sd` `inv_rms` + parallel `Sd` Pass 2 | **PASSED** (`0` bit diffs) | `~245 µs` / `~1,120 µs` / `~1,150 µs` | **RETAINED AS REFERENCE / FALLBACK BASIS** (too slow as primary path) |
| `rmsnorm_r2_sd_cert` | Parallel positive-only `Sd` Pass 1 + exact `Sd` `inv_rms` + `Sd` Pass 2 tie check -> `R1` fallback | **PASSED** (`0` bit diffs) | `~55 µs` / `~84 µs` / — | **SUPERSEDED BY R4** (incorporated as Stage 2 of R4) |
| `rmsnorm_r3_dd_cert` | Parallel DD Pass 1 + exact `Sd` `inv_rms` + DD Pass 2 -> `R1` fallback | **PASSED** (`0` bit diffs) | `~52 µs` / `~58 µs` / — | **SUPERSEDED BY R4** (`Sd` `inv_rms` added ~35 µs to Stage 1) |
| Cooperative TG-SRAM `rmsnorm_lr_sum_coop` | 256-thread cooperative prefix/shift attempt with 120 threadgroup barriers | **NO SPEEDUP** (`~1,204 µs` vs `~1,120 µs` scalar) | `~1,204 µs` | **ABANDONED** (barrier overhead exceeded scalar `uint4` + `mulhi`) |
| **`rmsnorm_f32_exact` (Candidate R4)** | 3-stage certified cascade (256 threads/row): Stage 1 parallel DD + 2-step DD `rsqrt` Newton + 6-FMA DD Pass 2 -> Stage 2 parallel positive-only `Sd` + tight tie check -> Stage 3 exact L→R `rmsnorm_lr_sum_normal` / `rmsnorm_lr_sum_exact` | **PASSED (`42 / 42` suites, `0` bit diffs)** including exact opposite-rounding L→R vs parallel killer trap (`x[0]=2^27, x[1..5119]=1.0, w[0]=0x3f801aa1`), out-of-place & in-place `y==x`/`y==w`/`y==x==w`, `MTL_DEBUG_LAYER=1` | **`12.8 µs` / `23.2 µs` (Stage 1), `~84 µs` (Stage 2), `~267–855 µs` (B=32)** | **INTEGRATED (Production)** — clear decode win (`+7%` to `+15%`); documented `B=32` straggler tradeoff on `d=5,120` |

---

## 3. Execution Graph & Connection Candidates

| Candidate | Description | Outcome | Disposition |
|---|---|---|---|
| **Connected cross-layer graph (`MT-GRAPH-LAYER`, `graph=2`)** | Portable `op-layer-pre`, `op-layer-post`, `op-final-norm`, `op-final-logits`, `op-graph-flush` hooks over 16-slot per-context `gx-ctx` | Eliminated **112 waits/tok** on 27B `auto` (`177 -> 65`), **128 waits/tok** on 27B `strict` (`193 -> 65`), **22 waits/tok** on 0.8B (`49 -> 27`); `0 / 248,320` logit diffs across all 39 whole-model qualification cases | **INTEGRATED (Default `FORTHBRAIN_METAL_GRAPH=2`)** |
| **Preserved R003.F.4A FFN-only graph (`MT-GRAPH-FFN`, `graph=1`)** | Explicit selector `metal-use-graph-ffn` / `metal-use-graph-on` / `FORTHBRAIN_METAL_GRAPH=1` | Exact R003.F.4A behavior preserved; `tests/test_metal_exec_graph_r003f4a.py` passes unmodified | **RETAINED (Explicit Selector)** |
| **Multi-tap selective sync (`GX-TAP-0..7`)** | 8 observation/intervention boundaries with `GX-OFF-OP-CNT > 0` empty-group guard & CPU-fallback `OUTPUT-NORM` tap | `16 / 16` taps pass across 0.8B & 27B (`0` activation diffs, `0` obs logit diffs, `0` intervention diffs vs `graph=0`) | **INTEGRATED (Production)** |
| Attention / DeltaNet / Conv / KV / F16 projection offload | Out of scope for R003.F.4B | Intentionally retained on CPU; leaves irreducible 65 waits/tok (27B) and 27 waits/tok (0.8B) | **DEFERRED TO R003.F.4C+** |
| Relaxed FP32/parallel RMSNorm or relaxed BF16 contracts | Prohibited by R003.F.4B numerical policy | Not implemented or explored | **OUT OF SCOPE / REJECTED** |
