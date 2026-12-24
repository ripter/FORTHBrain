# R003.G.2C — Strict BF16 Candidate Qualification

Raw evidence: `evidence/kernel-qualification.json` (+ `.log`),
`tools/run_kernel_qualification.py`, `tools/bf16_harness.py`. Reduced durable
form: `tests/test_metal_bf16_projection_r003g2c.py::test_kernel_qualification_reduced`
(`--tiny`, 56 fixtures, ~60 s).

## 1. What was qualified

Kernel entries `bf16_a7_strict_dd_cert_s8_v4` (production signature with the
device counter buffer), `bf16_a8_strict_dd_cert_s8_v4_b2` (2-token tile, not
selected) and `bf16_a9_strict_tsq_cert_s8_v4` (L2-only, not selected), each
compared with

1. the production native CPU incumbent (`r002_bf16_f2_pw_ldnp` for B=1,
   `gemm_bf16_f32_forth_neon` for B>1),
2. the production Metal incumbent (`bf16_a6_strict_dd_cert_s8` for B<16,
   `_b4` for B≥16),
3. the independent Python/NumPy binary64 reference (finite inputs, sizes with
   `B ≤ 8` and `M·K ≤ 1024·5120`).

## 2. Results (full run)

| check | result |
|---|---|
| fixtures | 511 (24 production-shape, 279 K-tail, 275 small-shape, 128 exhaustive K=1, 34 cancellation, 24 tree-order, 20 rounding-boundary, 6 signed-zero, 3 subnormal, 2 extreme-finite, 3 non-finite, 1 stride/offset, 2 lane-order, 6 high-dynamic-range, 6 odd-row/tail-rule) |
| a7 outputs compared with CPU | 2,719,253 |
| a7 finite bit differences vs CPU | **0** |
| a7 bit differences vs CPU including NaN payloads | **0** |
| a7 bit differences vs Python reference | **0** |
| a7 vs Metal incumbent bit differences | **0** |
| a8b2 / a9 vs a7 bit differences | **0 / 0** |
| non-finite words compared (44 fixtures) | 104,197 — 0 class differences |
| guard/canary violations (tail canary + ldy gaps) | **0** |
| repeat-execution mismatches | **0** |
| device counters vs per-row diagnostic levels | **0 mismatches** |
| negative controls detected | **6 / 6** |
| wall time | 1029.6 s |

Every dispatch used real 27B weights (zero-copy file mapping) for the
production shapes, nontrivial weight/input offsets, `ldy > M` output strides
with poisoned gaps and tail canaries for the offset fixtures, and B = 1, 2, 7,
8, 16, 19, 31, 32 (partial batches included).

## 3. Measured cascade levels (device counters, deterministic activations)

Rows that entered L2 / reached L3 on the production shapes (synthetic
`N(0,0.5)` activations; real-activation rates are in
`BF16-EXECUTION-INVENTORY.md` §5 and `PERFORMANCE-ANALYSIS.md`):

| shape | B | L1 rows | L2 rows | L3 rows |
|---|---:|---:|---:|---:|
| Q 12288×5120 | 1 | 12,253 | 35 | 0 |
| Q | 2 | 24,517 | 59 | 0 |
| Q | 8 | 98,048 | 254 | 2 |
| Q | 16 | 196,082 | 522 | 4 |
| Q | 32 | 392,193 | 1,010 | 13 |
| K 1024×5120 | 1 | 1,020 | 4 | 0 |
| K | 32 | 32,675 | 92 | 1 |
| V 1024×5120 | 1 | 1,023 | 1 | 0 |
| V | 32 | 32,699 | 69 | 0 |

The remaining counters in the run total are dominated by the exhaustive K=1
and non-finite fixtures, where almost every row takes L3 by design (guards).

## 4. Negative controls (all detected)

| control | mutation | detected in |
|---|---|---|
| `nc1_fp32_accumulate` | conventional FP32 accumulation instead of the strict levels | 88/487 fixtures |
| `nc2_unsound_certification` | certification margin removed (fast path always accepted) | 22/487 (tree-order, cancellation, lane-order) |
| `nc3_lost_subnormals` | FTZ/subnormal domain guard removed, tiny results certified | 37/487 (subnormal, exhaustive K=1) |
| `nc4_wrong_rounding_order` | exact level accumulates each lane in descending k | 3/487 (lane-order, reduction-order, non-finite) |
| `nc5_signed_zero` | zero results forced to −0.0 | 59/487 |
| `nc6_out_of_bounds_write` | one element written past `M` | 487/487 (gap canaries) |

`nc2`/`nc3`/`nc4` show that the suite contains fixtures that really
distinguish the certified cascade from unsound, FTZ-blind or order-violating
variants; the small detection counts of `nc4` reflect how rarely the lane order
changes a rounded binary32 result, not a weak suite.

## 5. Defect found by this campaign (fixed, regression retained)

The first candidate applied the K remainder (`k ∈ [K & ~31, K)`) on every lane
of a row, so rows with `K % 32 ≠ 0` returned up to 8× the true sum and were
nevertheless L1-certified. The `k_tail` fixtures (279 in the full run, 8 in
the reduced run) detected it; the remainder now runs on lane 0 only, after the
tree. The production shape `K = 5120` was unaffected, which is exactly why the
tail fixtures are part of the durable regression set.

## 6. Limits of this qualification

Kernel-level only. It does not cover the engine's dispatch wiring; that is the
whole-model campaign (`PRODUCTION-INTEGRATION.md`, `evidence/whole-model/`),
which found and fixed a graph=2/3 encoder-binding defect that kernel-level
qualification cannot see. For `K > 65,536` the kernel takes L3 by guard; no
performance claim is made for that domain. No claim is made about behaviour on
signalling-NaN operand combinations beyond the tested patterns (all such rows
are flagged to L3).
