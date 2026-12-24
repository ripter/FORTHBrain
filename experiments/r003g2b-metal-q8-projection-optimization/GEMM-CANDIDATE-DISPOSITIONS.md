# R003.G.2B — Batched Prefill GEMM Candidate Dispositions

Evidence: `evidence/gemm-candidates-pass1.json/.log`,
`evidence/gemm-confirm-sweep.json/.log`,
`evidence/gemm-confirm-b32.log` (raw multi-candidate log before the structured
summary script fix), `evidence/gemm-confirm-b32-p2x.json/.log`,
`evidence/gemm-geometry.json/.log`,
`evidence/gemm-08b-b32.json/.log`,
`evidence/final-isolated-bench.json` and raw candidate kernels in
`metal/r003g2b-q8-kernels.metal`.

All rows compare the **current production dispatch** (B=1 s32_r1, B=2–3
`t8_r2_b8`, B≥4 `t8_r4_b4`) with identical real GGUF weights, Q8_0
activations, geometry, and bitwise output equality (`diff=0`). Shared-host
contention was mitigated with interleaved multi-candidate grouped rounds
(`run_gemm_confirm.py`) and alternating A/B paired rounds (`run_final_isolated.py`).

## 1. Measurement findings

### Batch sweep (`gemm-confirm-sweep.json`, 27B representative shapes)

Relative speedup of existing `t8_r4_b8` (4 rows × 8 tokens) vs production
baseline at each batch (`<1` = slower), same-session interleaved paired
medians (shapes `attn_qkv`, `ssm_alpha`, `ssm_out`, `ffn_up`, `ffn_down`):

| Batch B | `t8_r4_b8` | `t8_r4_b8_p2x` | Notes |
|---:|---:|---:|---|
| 4 | 0.596× | 0.602× | partial tiles waste 4 of 8 token lanes; r4_b4 retains |
| 7 | 0.589× | 0.592× | partial last tile of 8; r4_b4 retains |
| 8 | 0.758× | 0.776× | fewer y threadgroups / reg pressure |
| 16 | 0.949× | 0.959× | neutral–slower; r4_b4 retains |
| 19 | 0.967× | 0.970× | partial last tile; r4_b4 retains |
| 32 | **1.022×** | **1.025×** | 27B large-M shapes win; includes tiny `ssm_alpha` 0.60× penalty |

B=32 per-shape paired results (`gemm-confirm-b32-p2x.json`, 5 interleaved
rounds): `attn_qkv` 1.015× (`p2x` 1.017×), `ssm_out` 0.981× (1.007× on
re-run; mixed/noise), `ffn_up` 1.028–1.037×, `ffn_down` 1.052–1.065×,
`attn_output` 0.983–1.007×. `ssm_alpha` (M=48, K=5120) is **0.598–0.611×**
slower because fewer threadgroups underfill the 40-core GPU.

### 0.8B B=32 check (`gemm-08b-b32.json`)

`t8_r4_b8`/`p2x` are slower on all 0.8B shapes (K=1024–3584):
qkv 0.89–0.92×, ffn_up 0.84–0.88×, ffn_down 0.71–0.73×, full_q 0.87–0.89×,
full_k 0.59–0.62×, attn_output 0.68–0.71×. The shorter K loop and smaller
M provide less weight-reuse payoff, and halving grid_y reduces occupancy.
Therefore the production policy gates `r4_b8` by `B==32 && M>=1024 && K>=4096`
(all 0.8B Q8 shapes have K≤3584 and are excluded; 27B large shapes all
satisfy the gate; 27B `ssm_alpha/beta` M=48 excluded).

### Geometry (`gemm-geometry.json`)

Threadgroup sizes 32/64/128 for `r4_b4` at B=32 were within ±1.1%
(shared-host noise); `tx=64` retained. `r4_b8_p2x` tx32 vs tx64 neutral.
Nothing justified a geometry change.

### Final isolated production comparison (`final-isolated-bench.json`)

At B=32 fast state, incumbent `r4_b4` → optimized `r4_b8` (where gated):
- 27B `attn_qkv`: 1306.7 → 1231.5 µs (**+6.3%**)
- 27B `ffn_up`: 2188.5 → 2052.2 µs (**+6.6%**)
- 27B `ffn_down`: 2294.9 → 2194.3 µs (**+4.7%**)
- 27B `ssm_out`: 816.3 → 783.8 µs (**+4.0%**)
- 27B `ssm_alpha`: 109.6 → 109.8 µs (~0%, stays r4_b4)
- 0.8B B=32 shapes: 0.997–1.001× (unchanged r4_b4 policy)
- B=2/4/7/8/16/19 27B: 0.995–1.010× (unchanged kernels; confirms no
  regression from policy).

## 2. Candidate dispositions

| Candidate | Mapping / change | Evidence | Disposition |
|---|---|---|---|
| **Existing `q8_0_projection_fused2_t8_r4_b8`** | 4 rows × 8 tokens, 32 FP32 accumulators/thread, 4×W/8×X reuse; already 100% byte-identical in R003.F.2 qualification (1,253 rows) and present in base production shader | B=32 27B large shapes +4–6.6% (patchy across shapes/runs but consistent on dominant ffn/qkv); 0.8B and tiny M regress | **ACCEPTED for restricted production domain** `B==32, M>=1024, K>=4096` under selector `q8opt`; incumbent `r4_b4` retained/fallback elsewhere |
| `t8_r4_b4_x` (hoist short4 activation conversion once/token) | Same 4×4 tile, reuse short4 x across 4 rows | `gemm-candidates-pass1.json`: per-shape 0.95–1.02×; `gemm-confirm` not consistent; neutral within noise | **REJECTED** — no defensible gain |
| `t8_r4_b4_p2x` (`packed_short2` quant loads + short4 x) | Halve 16-bit load instructions in 4×4 tile | `gemm-confirm-b32-p2x.json`: 1.007× vs base (same as r4_b8 noise); 0.8B unchanged; in `gemm-confirm-sweep` B32 1.007× (`r4_b4_p2x`), other B neutral | **REJECTED** — no consistent improvement; complexity not justified |
| `t8_r4_b8_p2x` | 4×8 tile + packed loads + hoisted x | Compared same-session vs `r4_b8`: weighted 1.011× vs 1.027× in `gemm-confirm-b32-p2x.json`, 1.025× vs 1.022× in sweep; within noise | **REJECTED** — no reliable gain over existing qualified `r4_b8`; extra new kernel qualification avoided |
| `t8_r4_b8` outside B=32/large domain (B=2..19, M=48, 0.8B) | Apply 4×8 tile broadly | 0.596–0.967× on partial/smaller batches, 0.6× M=48, 0.72–0.92× 0.8B | **REJECTED** for those domains; domain-gated above |
| `t8_r2_b8` / `t8_r4_b4` incumbent | Existing B=2–3 and B=4–31 paths | B=2/3 and B<32 measurements confirm they remain fastest; 0.8B B32 stays r4_b4 | **RETAINED** |
| `simdgroup_matrix` FP32 MMA (`sgmm_f32_exp`) | Hardware matrix units | R003.F.2 qualification failed strict complete-logit gates (`0.347/0.312` on 0.8B, `0.508/0.442` on 27B; projection adversarial `max_abs=5.37e8`) | **REJECTED — UNQUALIFIED** (not retried; no exact int8 matrix path available in Metal MSL) |

## 3. Limiting factor conclusion

At B=32 the 27B Q8 GEMM is compute/instruction-bound at ~1.6–2.0 TFLOP/s
logical, with 32 tokens reusing weights from registers; weight DRAM bandwidth
is not the limit (logical single-pass weight GB/s is only ~27–33 GB/s).
Increasing the register tile to 4×8 raises FMA/load arithmetic intensity from
2.00 to 2.67 and gives ~4–6.6% on dominant 27B shapes, but larger tiles
(4×16, 8×4) spill registers and smaller K/M or 0.8B shapes lose occupancy.
No SIMD-group matrix instruction can preserve the strict integer-dot +
binary32 fused2 order, so the strict path remains register-tiled SIMT.

## 4. Scope note

The new prefill result is an explicit shape/batch-specific dispatch of an
already-qualified existing kernel, not a new arithmetic path. It is bounded to
B=32 large 27B projections; all other B and 0.8B paths are unchanged and
`opt` remains selectable as reference/fallback.
