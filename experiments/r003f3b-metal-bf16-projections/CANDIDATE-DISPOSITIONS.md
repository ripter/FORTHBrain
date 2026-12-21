# R003.F.3B — Candidate Dispositions

Every evaluated BF16 projection implementation (2 CPU baselines + 18 Metal kernels across Tracks A, B, and C), with qualification status, representative latency on Qwen3.8-27B zero-copy mmap weights (`evidence/microbench-bf16.json`), and final disposition.

| Candidate | Track | Exact (`proj-qual`) | `output.weight` B=1 | `attn_q` B=32 | `attn_k/v` B=1 | Disposition |
|---|---|---:|---:|---:|---:|---|
| `cpu_fused2_nw1` | 0 (CPU Ref) | Reference | 138.019 ms | — | 0.576 ms | Reference oracle only |
| `cpu_r002_nw10` | 0 (CPU Inc.) | Exact | 20.752 ms | 16.882 ms | **0.160 ms** | **Retained default** for `attn_k/v`, `attn_q B<16`, and `BF16=off` |
| `bf16_a0_emu64_ref` | A (Strict) | 64/64 | 75.367 ms | 107.345 ms | 5.676 ms | Rejected for prod (slow); kept as differential oracle |
| `bf16_a1_strict_s8` | A (Strict) | 64/64 | 60.124 ms | 95.386 ms | 0.726 ms | Rejected (dominated by `a6` and CPU) |
| `bf16_a2_strict_s8_r2` | A (Strict) | 53/53 | 60.611 ms | 95.939 ms | 1.134 ms | Rejected (row reuse regresses pure-int latency) |
| `bf16_a3_strict_s8_b2` | A (Strict) | 38/38 | — | 96.213 ms | — | Rejected (dominated by `a6_b4` and CPU) |
| `bf16_a3_strict_s8_b4` | A (Strict) | 38/38 | — | 95.948 ms | — | Rejected (dominated by `a6_b4` and CPU) |
| `bf16_a4_strict_s8_r2_b4` | A (Strict) | 38/38 | — | 96.587 ms | — | Rejected (register pressure, dominated) |
| `bf16_a5_strict_s8_u32` | A (Strict) | 64/64 | 57.315 ms | 90.838 ms | 0.711 ms | Retained in library as best pure-int baseline; not selected by `auto` |
| **`bf16_a6_strict_dd_cert_s8`** | **A (Strict)** | **64/64** | **9.649 ms** | 14.616 ms | 0.708 ms | **INTEGRATED & DEFAULT** (`auto` for `M >= 65536`; `output`/`strict`/`qkv`) |
| **`bf16_a6_strict_dd_cert_s8_b4`** | **A (Strict)** | **38/38** | — | **13.721 ms** | — | **INTEGRATED & DEFAULT** (`auto` for `M >= 8192 && B >= 16`; `strict`/`qkv`) |
| `bf16_b1_dd_tree_s8` | B (Interm.) | 40/64 | 6.928 ms | 5.830 ms | 0.263 ms | Unqualified research (`dd_exp`); proposed for future opt-in contract |
| `bf16_b1_dd_tree_s8_b4` | B (Interm.) | 30/38 | — | 5.027 ms | — | Unqualified research (`dd_exp`); proposed for future opt-in contract |
| `bf16_b2_neumaier_tree_s8` | B (Interm.) | 26/64 | 7.068 ms | 4.784 ms | 0.259 ms | Unqualified research only; slightly slower than `b1` on `output.weight` |
| `bf16_b3_dd_safe_s8` | B (Interm.) | 63/64 | 7.090 ms | 8.873 ms | 0.279 ms | Unqualified research; proves uncertified DD fails 49-bit cancellation (`3.815e-6`) |
| `bf16_c1_f32_gemv_s32` | C (Ceiling) | 21/64 | **6.829 ms** | 2.881 ms | 0.176 ms | Unqualified research (`f32_exp`); defines B=1 bandwidth ceiling |
| `bf16_c1_f32_gemv_s32_r2` | C (Ceiling) | (bench only) | 6.848 ms | 2.587 ms | 0.188 ms | Unqualified research ceiling |
| `bf16_c2_f32_gemm_t8_r4_b4` | C (Ceiling) | 8/38 | — | **1.390 ms** | — | Unqualified research (`f32_exp`); defines B=32 FP32 tiled ceiling |
| `bf16_c3_sgmm_f32` | C (Ceiling) | 4/23 | — | 1.477 ms | — | Unqualified research; fastest `attn_q B=16` (`0.888 ms`) |
| `bf16_c4_sgmm_bf16` | C (Ceiling) | 4/23 | — | 1.497 ms | — | Unqualified research; proves `simdgroup_bfloat8x8` support on M3 Max |

## Summary

- **Integrated into strict production (`TIER-FUSED2`)**: `bf16_a6_strict_dd_cert_s8` and `bf16_a6_strict_dd_cert_s8_b4` via shape-specific `auto` default, with `cpu_r002_nw10` retained for small `attn_k/v` and `attn_q B < 16`.
- **Research-only opt-in (`TIER-EXPERIMENTAL`, `reuse_qualified=no`, `batch_capable=0`)**: `dd_exp` (`b1_dd_tree`) and `f32_exp` (`c1`/`c2`).
- **Not integrated**: All remaining Track A/B/C kernels (preserved in `metal/bf16-kernels.metal` for reproducibility).
