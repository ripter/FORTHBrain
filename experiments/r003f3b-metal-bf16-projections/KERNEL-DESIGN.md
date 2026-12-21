# R003.F.3B — Metal BF16 Kernel Design

## 1. Design Goal

Reproduce the incumbent FORTHBrain CPU `TIER-FUSED2` BF16 projection contract **bit-for-bit** on Apple M3 Max Metal (where scalar `double` is unavailable and GPU FP32 exhibits FTZ/DAZ subnormal flushing in tested configurations), while evaluating whether strict GPU execution can beat the optimized 10-core Apple M3 Max CPU implementation (`cpu_r002_nw10`) on Qwen3.8-27B's 49 BF16 projections (~4.89 GB weights).

All Metal libraries are compiled with `compile_flags = 0` (`fastMathEnabled = NO`). No GPU-side persistent duplicate model weights are created; all GGUF BF16 tensors resolve directly through the existing zero-copy `mmap` wrapper (`mt-resolve-weight-bf16`).

## 2. Exact `TIER-FUSED2` Contract Semantics

The incumbent CPU `op-matvec-bf16` / `op-matmul-bf16` contract (`r002` / `TIER-FUSED2`) computes each output element `(b, m)` as:

1. Exact BF16 → binary64 conversion (`(uint32_t)bf16 << 16`, preserving signed zero, subnormals, infinities, and quiet/signaling NaN payloads).
2. Binary32 activation → binary64 conversion.
3. A **FUSED2** two-lane binary64 FMA reduction over `k = 0..K-1`:
   - `acc0 = fma(w[k], x[k], acc0)` for even `k` (`+0.0` initial)
   - `acc1 = fma(w[k], x[k], acc1)` for odd `k` (`+0.0` initial)
4. Final binary64 addition `sum = acc0 + acc1`.
5. Round-to-nearest-even (RNE) conversion from binary64 to binary32.

### New Hardware Discovery: ARM64 `fmla.2d` NaN Priority

Direct 13-case CPU probing during R003.F.3B Milestone 3 uncovered an ARM64 `FPMulAdd` (`fmla.2d`) NaN-priority behavior missed by R003.F.3A: when computing `acc_qnan + Inf * 0` (or `x_snan + Inf * 0`), ARM64 hardware returns the default quiet NaN `0x7fc00000` (overriding an existing quiet-NaN accumulator payload). Checking the `Inf * 0` invalid-operation condition *before* `if (acc.cls == 3u) return acc;` in both `sd_fma_fast` and `sd_fma_ref` eliminated all 26 `pat=9` mismatches and brought Track A qualification to `839/839` (`track_a_fail=0`).

## 3. Kernel Suite (`metal/bf16-kernels.metal` — 18 Kernels)

### Track A — Strict Bit-Exact Binary64 (`TIER-FUSED2`, 9 kernels)

| Kernel | Architecture | Role |
|---|---|---|
| `bf16_a0_emu64_ref` | R003.F.3A scalar integer binary64 reference | Differential oracle |
| `bf16_a1_strict_s8` | 8 SIMD lanes per row (`s8`), split `k` across lanes + tree merge | Baseline optimized strict |
| `bf16_a2_strict_s8_r2` | `s8`, 2 rows per threadgroup slice | Row-reuse exploration |
| `bf16_a3_strict_s8_b2` / `_b4` | `s8`, 2 or 4 batch tokens per weight load | Weight-reuse exploration |
| `bf16_a4_strict_s8_r2_b4` | `s8`, 2 rows × 4 batch tokens | Combined tiling exploration |
| `bf16_a5_strict_s8_u32` | `s8`, 32-bit unsigned integer fast-path arithmetic | Fastest pure-integer strict |
| **`bf16_a6_strict_dd_cert_s8`** | **Certified-EFT double-single + exact `sd_fma_fast` fallback** | **Production strict (`B=1`, `output.weight`)** |
| **`bf16_a6_strict_dd_cert_s8_b4`** | **Certified-EFT double-single, 4 batch tokens per weight load** | **Production strict (`attn_q`, `B >= 16`)** |

#### Certified-EFT Proof Sketch (`a6_strict_dd_cert`)

On the fast path, each lane accumulates a binary64-equivalent **double-single** pair `(hi, lo)` using hardware FP32 `TwoProd` (`fma(a, b, -p)` — exact for finite non-underflowing/non-overflowing products) and full Knuth `TwoSum` (6 FP32 ops, exact for non-overflowing/non-underflowing sums), maintaining a conservative running magnitude bound `sum_abs` and tracking sticky exception flags (`op_err`, `acc_err`, `tree_err`, `rexp_err`).

A row is **certified bit-exact** and bypasses integer emulation when:
1. No operand, product, or intermediate addition encountered NaN, Inf, subnormal, or extreme exponent near FP32 flush/overflow boundaries.
2. The accumulated rounding error bound (worst-case `<= 3.12 * 2^-48 * sum_abs`) is strictly inside the certification margin:
   `err_bound = 2^-45 * sum_abs + 1e-33` (>2.5× safety margin).
3. The final RNE conversion from `(hi, lo)` to binary32 is separated from every halfway tie boundary by strictly more than `err_bound`.

Whenever *any* lane flags a potential exception, tie ambiguity, or margin breach, **that row alone** (no global fallback, no relaxed threshold) re-executes through the exact integer `sd_fma_fast` path mirroring the FUSED2 even/odd lanes and ARM64 NaN priority.

Measured fallback rates on real Qwen3.8-27B zero-copy mmap weights with deterministic RMSNorm-like activations (`evidence/a6-fallback-stats.json`):
- `output.weight` (`248,320 × 5,120`): **1,997 / 248,320 (0.8042%)**
- `blk.3.attn_q.weight` (`12,288 × 5,120`): **81 / 12,288 (0.6592%)**
- `blk.3.attn_k.weight` (`1,024 × 5,120`): **6 / 1,024 (0.5859%)**
- `blk.3.attn_v.weight` (`1,024 × 5,120`): **6 / 1,024 (0.5859%)**
- Fallback cause breakdown: **100% `cert_margin`** (`op=0, acc=0, tree=0, rexp=0`).

### Track B — Intermediate Precision (Unqualified Research, 4 kernels)

- `bf16_b1_dd_tree_s8` / `bf16_b1_dd_tree_s8_b4`: Uncertified double-single tree reduction (fast, exact on ordinary activations in bounded tests, but fails adversarial cancellation & subnormal/nonfinite fixtures).
- `bf16_b2_neumaier_tree_s8`: Neumaier compensated FP32 tree reduction.
- `bf16_b3_dd_safe_s8`: Double-single with exception/NaN guards but without the `2^-45` tie-margin certification fallback.

### Track C — Hardware-Native Ceiling (Unqualified Research, 5 kernels)

- `bf16_c1_f32_gemv_s32` / `bf16_c1_f32_gemv_s32_r2`: 32-lane FP32 GEMV ceiling (hits **372.4 GB/s** logical weight bandwidth on `output.weight`).
- `bf16_c2_f32_gemm_t8_r4_b4`: 2D register-tiled FP32 GEMM (`1.390 ms` on `attn_q B=32`, **12.1×** faster than CPU `16.882 ms`).
- `bf16_c3_sgmm_f32`: `simdgroup_float8x8` hardware matrix multiply (`0.888 ms` on `attn_q B=16`, **9.6×** faster than CPU).
- `bf16_c4_sgmm_bf16`: `simdgroup_bfloat8x8` hardware matrix multiply — **confirmed supported and compiling cleanly on Apple M3 Max** (unlike scalar `double`).

## 4. Production Dispatch Policy (`FORTHBRAIN_METAL_BF16`)

Combined shader `experiments/r003f3b-metal-bf16-projections/metal/kernels.metal` merges frozen R003.F.2 Q8_0 kernels with the R003.F.3B BF16 kernels.

Forth owns scheduling, dtype-aware zero-copy resolution, command-buffer grouping, and fallback policy:

| Mode | Policy | Contract Tier | Reuse Qualified |
|---|---|---|---|
| `off` | All BF16 on CPU R002 (exact R003.F.2 behavior) | CPU `TIER-FUSED2` | Yes (Q8_0 contract) |
| **`auto` (default)** | GPU `a6_cert_s8` for `M >= 65536` (`output.weight`); GPU `a6_cert_s8_b4` for `M >= 8192 && B >= 16` (`attn_q` prefill); CPU R002 otherwise | **`TIER-FUSED2`** | **Yes** |
| `output` | GPU `a6_cert_s8` for `output.weight` (`M >= 65536`) only | `TIER-FUSED2` | Yes |
| `strict` | GPU `a6_cert` for all 49 BF16 projections | `TIER-FUSED2` | Yes |
| `qkv` | GPU `a6_cert` for Q/K/V (`M < 65536`) only | `TIER-FUSED2` | Yes |
| `dd_exp` | Research only: `b1_dd_tree_s8/_b4` | `TIER-EXPERIMENTAL` | **No** (`batch_capable=0`) |
| `f32_exp` | Research only: `c1_f32_gemv_s32` / `c2_f32_gemm_t8_r4_b4` | `TIER-EXPERIMENTAL` | **No** (`batch_capable=0`) |

### BF16 Q/K/V Command-Buffer Grouping

Minimal hooks were added to `src/batch-config.fs` (`proj-group-bf16-no`, `Defer op-proj-group-bf16?`) and `src/qwen35-block.fs` (`type dup 8 = swap 30 = op-proj-group-bf16? and or`) so full-attention layers can group BF16 Q, K, and V projections into a single Metal command buffer with input-activation upload deduplication keyed on `(dtype, X, B, K)`. Toggleable via `FORTHBRAIN_METAL_BF16_GROUP=1|0` to isolate grouping overhead from offload savings.

### Execution Signature & Binding Safety

- `mt-exec-id` incorporates `mt-bf16-mode`, `mt-bf16-group-enabled`, and all BF16 pipeline handles so switching modes automatically invalidates cached incremental state.
- `mt-overlay-bf16` detects when `cli.fs` / `api.fs` re-run `forthbrain-parallel-r002-gemm`, re-captures the updated CPU `op-matvec-bf16`/`op-matmul-bf16` bindings, and cleanly re-overlays Metal BF16.
- Switching back to CPU/portable or closing restores the saved CPU BF16 bindings and contract intact.
