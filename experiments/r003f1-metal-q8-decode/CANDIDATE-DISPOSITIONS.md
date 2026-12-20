# R003.F.1 — Candidate Dispositions

Evidence: [`evidence/kernel-bench-summary.json`](evidence/kernel-bench-summary.json), [`evidence/projection-qualification.json`](evidence/projection-qualification.json), [`evidence/numerical-validation-08b.json`](evidence/numerical-validation-08b.json), [`evidence/numerical-validation-27b.json`](evidence/numerical-validation-27b.json), [`evidence/simd-unqualified-eval.json`](evidence/simd-unqualified-eval.json).

Weighted `27B B=1` totals aggregate the 6 real tensor shapes sliced zero-copy from `Qwen3.8-27B-UD-Q8_K_XL.gguf` using actual trunk counts (`128× ffn_gate/up`, `64× ffn_down`, `48× attn_qkv`, `48× attn_gate`, `64× ssm_out/attn_output`, `96× ssm_alpha/beta`; total `24.625 GB`).

| Candidate | Mapping | 27B `B=1` Est. GPU (ms/tok) | 27B `B=1` Eff. BW (GB/s) | 27B `B=16` `ffn_gate` (µs) | Byte-eq vs `b1` | Whole-Model Gate | Disposition |
|---|---|---:|---:|---:|---|---|---|
| `b1` (`q8_0_projection_fused2`) | 1 thr/row, scalar `uchar`, `tx=64` | 198.09 | 124.3 | 4,318.8 | ref | PASS (incumbent) | **Retained incumbent** (`FORTHBRAIN_METAL_KERNEL=b1`) |
| `b4` (`q8_0_projection_fused2_b4`) | 1 thr/row, 4-tok reg tile, `tx=64` | — | — | (slower in R003.D.2) | 100% | PASS (R003.D.2) | **Diagnostic only** (not reuse-qualified) |
| `f2_vec` (`fused2_vec`) | 1 thr/row, `half`/`short`, `tx=64` | 138.34 | 178.0 | 4,210.1 | 100% (`306/306` sweep) | Not promoted | **Ablation** (shows vector loads alone give `+43%` BW; coalescing drives the rest) |
| `f2_t8_r1` (`fused2_t8_r1`) | 8 thr/row, 0 loop shuffles, `tx=256` | 95.13 | 258.9 | 4,257.3 | 100% | Not promoted | **Superseded** by `f2_s32_r1` (`B=1`) and `f2_t8_r4` (`B=16`) |
| **`f2_t8_r4` (`fused2_t8_r4`)** | 8 thr / 4 rows, 0 loop shuffles, `tx=64` | 123.84 | 198.8 | **3,934.6** | **100%** (proj + whole-model) | **PASS (`232/232` exact)** | **ACCEPTED as `opt` for `B >= 2`** |
| **`f2_s32_r1` (`fused2_s32_r1`)** | 32 thr/row, 8-blk/iter, `tx=128` | **85.59** | **287.7** | 4,613.4 | **100%** (proj + whole-model) | **PASS (`232/232` exact)** | **ACCEPTED as `opt` for `B = 1`** |
| `f2_s32_r2` (`fused2_s32_r2`) | 32 thr / 2 rows, 8-blk/iter, `tx=64/256` | 85.97–86.31 | 285.3–286.4 | 4,390.0 | 100% | Not promoted | **Superseded** (`f2_s32_r1` beats it on 6/7 0.8B tensors; hybrid `r2`/`r1` differs by only `0.8%` on 27B) |
| `f2_s32_r4` (`fused2_s32_r4`) | 32 thr / 4 rows, 8-blk/iter, `tx=256` | 95.86 | 256.9 | 4,272.4 | 100% | Not promoted | **Rejected** (register pressure lowers `B=1` occupancy) |
| `simd_fast_r4` (`simd_exp`) | 32 thr / 4 rows, free-order `simd_sum` | 74.75 | 329.4 | 3,793.4 | FAIL (`23/37` proj) | **FAIL** (0.8B `0.3437 / 0.2995`; 27B `0.5972 / 0.4342`) | **REJECTED — UNQUALIFIED** (research contrast only, never default) |

## Key Engineering Lessons

1. **Ablation proved coalescing > vectorization:** Moving from scalar `uchar` (`b1`, `124.3 GB/s`) to 2-byte aligned `half`/`short` (`f2_vec`, `178.0 GB/s`) captured `+53.7 GB/s`; switching to 32-thread coalesced 272-byte reads (`f2_s32_r1`, `287.7 GB/s`) added another **`+109.7 GB/s`**.
2. **Exact `fused2` hits `87%–92%` of the free-order SIMD ceiling:** Our qualified `f2_s32_r1` achieves `287.7 GB/s` weighted (`314.4 GB/s` on `ffn_gate`, `311.9 GB/s` on `ffn_down`) versus `simd_fast_r4`'s `329.4 GB/s`, with **zero numerical drift**.
3. **Greedy token agreement is NOT a correctness gate:** `simd_fast_r4` matched greedy 8-token output on both 0.8B and 27B while failing **both** the `0.25` absolute and `0.05` scaled-relative complete-logit gates (`max_abs = 0.5972`, `max_srel = 0.4342` on 27B).
