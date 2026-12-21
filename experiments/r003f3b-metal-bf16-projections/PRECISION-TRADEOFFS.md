# R003.F.3B — Precision vs. Performance Tradeoffs

## 1. Headline Finding

Strict `TIER-FUSED2` binary64 parity on Apple M3 Max Metal is **NOT** inherently slow when certified double-single arithmetic replaces pure integer emulation:

| Tensor (`M×K`, `B`) | CPU R002 (`nw=10`) | Pure-Int Strict (`a5`) | Certified-EFT Strict (`a6`) | Track B DD (`b1`) | Track C FP32 (`c1`/`c2`/`c3`) |
|---|---:|---:|---:|---:|---:|
| `output.weight` (`248,320×5,120`, `B=1`) | 20.752 ms (122.5 GB/s) | 57.315 ms (44.4 GB/s) | **9.649 ms (263.5 GB/s, 2.15×)** | 6.928 ms (367.0 GB/s) | 6.829 ms (372.4 GB/s) |
| `attn_q` (`12,288×5,120`, `B=16`) | 8.509 ms (14.8 GB/s) | 45.690 ms (2.8 GB/s) | **7.416 ms (17.0 GB/s, 1.15×)** | 2.653 ms (47.4 GB/s) | 0.888 ms (`c3`, 141.7 GB/s, 9.6×) |
| `attn_q` (`12,288×5,120`, `B=32`) | 16.882 ms (7.5 GB/s) | 90.838 ms (1.4 GB/s) | **13.721 ms (9.2 GB/s, 1.23×)** | 5.027 ms (25.0 GB/s) | 1.390 ms (`c2`, 90.5 GB/s, 12.1×) |
| `attn_k/v` (`1,024×5,120`, `B=1`) | **0.160 ms** (65.5 GB/s) | 0.711 ms (14.7 GB/s) | 0.708 ms (14.8 GB/s) | 0.263 ms (39.9 GB/s) | 0.176 ms (59.6 GB/s) |

*Source: `evidence/microbench-bf16.json` (`e2e_ms`, `reps=7`, logical single-pass weight bandwidth `(M*K*2)/1e9/s`, zero-copy mmap Qwen3.8-27B weights).*

## 2. The Cost of Strict Parity

1. **Against pure integer binary64 emulation (`a5` / `a0`)**: `a0_emu64_ref` pays a **7.8×–11.0×** penalty on `output.weight` (`75.367 ms` vs `6.829 ms` FP32 ceiling). Even optimized pure-integer `a5` still pays **8.4×** (`57.315 ms` vs `6.829 ms`) and loses badly to the 10-core CPU (`20.752 ms`).
2. **Certified-EFT double-single (`a6`) collapses the strict-parity tax dramatically**:
   - On **`output.weight` (`B=1`, memory-bandwidth bound)**: `a6` is **2.15× faster than CPU R002** (`9.649 ms` vs `20.752 ms`) and only **1.41× slower than the raw FP32 hardware ceiling** (`6.829 ms`)! The entire remaining gap to FP32 is the cost of `TwoProd`/`TwoSum` error-free arithmetic + certification checks + the **0.8042%** row fallback rate.
   - On **`attn_q` (`B=32`, compute bound)**: `a6_b4` still beats CPU R002 by **1.23×** (`13.721 ms` vs `16.882 ms`), but is **9.9× slower than `c2` FP32 GEMM** (`1.390 ms`) and **9.3× slower than `c3` `simdgroup_float8x8`** (`1.477 ms`), because double-single cannot use Apple M3 Max's `simdgroup_matrix` tensor units and executes ~6× more scalar FP32 ops per MAC.
   - On **`attn_k/v` (`1,024×5,120`)**: Launch/synchronization latency (~0.2–0.7 ms) dominates kernel runtime, so CPU R002 remains faster at all batch sizes `B=1..32`.

## 3. Numerical Accuracy Across Tracks

### Controlled Qualification Suite (`evidence/projection-qual-summary.json`, 839 rows, `MTL_DEBUG_LAYER=1`)

| Kernel | Track | Exact Rows | `diff_elems` | `max_abs` | `nonfin_mism` | `nonfin_diff` |
|---|---:|---:|---:|---:|---:|---:|
| All 9 Track A (`a0..a6_b4`) | 1 (Strict) | **100%** (447/447) | **0** | **0.0** | **0** | **0** |
| `bf16_b3_dd_safe_s8` | 2 (Interm.) | 63/64 | 4 | `3.815e-6` | 0 | 0 |
| `bf16_b1_dd_tree_s8` | 2 (Interm.) | 40/64 | 347,703 | `3.969` | 163,733 | 297,146 |
| `bf16_b1_dd_tree_s8_b4` | 2 (Interm.) | 30/38 | 95 | `1.0` | 31 | 89 |
| `bf16_b2_neumaier_tree_s8` | 2 (Interm.) | 26/64 | 347,844 | `3.969` | 163,733 | 297,146 |
| `bf16_c1_f32_gemv_s32` | 3 (Ceiling) | 21/64 | 185,494 | `15.75` | 510 | 133,923 |
| `bf16_c2_f32_gemm_t8_r4_b4` | 3 (Ceiling) | 8/38 | 1,292 | `800.0` | 31 | 89 |
| `bf16_c3_sgmm_f32` | 3 (Ceiling) | 4/23 | 2,276 | `798.75` | 0 | 52 |
| `bf16_c4_sgmm_bf16` | 3 (Ceiling) | 4/23 | 2,550 | `798.75` | 0 | 52 |

Key insight: **`b3_dd_safe_s8`** passed 63/64 rows (including all nonfinite/subnormal/overflow checks), yet still failed 4 elements by `3.815e-6` on **49-bit catastrophic cancellation**. That directly proves uncertified double-single *cannot* be claimed binary64-equivalent, even though it matches 100% of real model logits below.

### Whole-Model Complete 248,320-Logit Evaluation (`evidence/approx-whole-model-eval.json`, `B=1` research-only)

| Research Mode | Prompt | `diff_elems / 248,320` | `max_abs` | `max_scaled_rel` | Argmax Match | Greedy / Seeded Match |
|---|---|---:|---:|---:|---|---|
| `dd_exp` (`b1_dd_tree`) | `p17_prefill` | **0 / 248,320** | **0.0** | **0.0** | `271 == 271` | Yes / Yes |
| `dd_exp` (`b1_dd_tree`) | `p55_after8` | **0 / 248,320** | **0.0** | **0.0** | `248046 == 248046` | Yes / Yes |
| `f32_exp` (`c1`/`c2`) | `p17_prefill` | 248,320 / 248,320 | `0.43391` | `0.40659` | `271 == 271` | Yes / Yes |
| `f32_exp` (`c1`/`c2`) | `p55_after8` | 248,317 / 248,320 | `0.07086` | `0.07086` | `248046 == 248046` | Yes / Yes |

*Important caution*: Passing 248,320 logits on ordinary prompts with `dd_exp` does **not** qualify it as `TIER-FUSED2`, because adversarial cancellation, subnormals, and NaN/Inf fixtures prove real divergences (`3.969` max abs for `b1`, `3.815e-6` for `b3`).

## 4. Strategic Implication

1. **For decode (`B=1`, `output.weight`)**: Strict `a6` is already **2.15× faster than CPU** and only **2.7 ms slower than FP32** (`9.65 ms` vs `6.83 ms`, ~1.3% of total ~200 ms decode step). Relaxing precision on `output.weight` buys very little today.
2. **For prefill (`B=16..32`, `attn_q`)**: Relaxing precision unlocks **~5×–10× faster BF16 `attn_q` GEMM** via `b1_dd_tree` or `c2`/`c3` `simdgroup_matrix` (`0.89–1.39 ms` vs `7.42–13.72 ms` for `a6`). See `PERFORMANCE-CONTRACT-PROPOSAL.md` for a proposed opt-in contract awaiting explicit owner decision.
