# R003.G.2C — Strict Batched BF16 Prefill (GEMM) Candidates

Target: Q/K/V batched prefill (B = 2…32, partial batches included) under the
incumbent contract. Raw data: `evidence/isolated/final-isolated-b1-b7.json`,
`evidence/isolated/final-isolated-b8-b32.json` (final kernel, paired A/B
rounds), `evidence/isolated-b8-b32.json` (development sweep that also contains
`a8b2`).

## 1. Baseline behaviour

Production incumbent dispatch: `a6` for B<16 (and for M ≥ 65536 at any B),
`a6b4` for B ≥ 16 and M < 65536. Prefill is compute/issue-bound rather than
DRAM-bound: at B=32 the incumbent `a6b4` on Q reaches ≈ 325 GFLOP/s logical
while its single-pass logical weight bandwidth is only ≈ 10 GB/s (weights are
reused across tokens). For K/V (M=1024) the incumbent's own `a6` is 1.2–1.4×
faster than the `a6b4` that production selects at B ≥ 16.

## 2. Selected candidate — A7 (one token per row-lane, same kernel as decode)

| B | Q inc → a7 µs (speedup) | K inc → a7 µs (speedup) | V inc → a7 µs (speedup) |
|---:|---:|---:|---:|
| 2 | 1272.3 → 821.6 (**1.55×**) | 537.8 → 103.1 (**5.22×**) | 542.5 → 102.1 (**5.31×**) |
| 4 | 2094.3 → 1083.4 (**1.93×**) | 561.4 → 135.6 (**4.14×**) | 588.5 → 138.3 (**4.26×**) |
| 7 | 3333.5 → 1673.9 (**1.99×**) | 663.3 → 186.4 (**3.56×**) | 662.4 → 189.6 (**3.50×**) |
| 8 | 3696.3 → 1884.9 (**1.96×**) | 690.7 → 211.5 (**3.27×**) | 697.2 → 212.6 (**3.28×**) |
| 16 | 6526.4 → 3890.9 (**1.68×**) | 1250.2 → 686.8 (**1.82×**) | 1333.1 → 354.8 (**3.76×**) |
| 19 | 7752.2 → 4645.1 (**1.67×**) | 1341.6 → 723.7 (**1.85×**) | 1528.6 → 415.8 (**3.68×**) |
| 32 | 12381.1 → 7431.7 (**1.67×**) | 1856.3 → 877.0 (**2.12×**) | 1728.2 → 666.3 (**2.59×**) |

(Incumbent = `a6` for B<16, `a6b4` for B ≥ 16, i.e. what production dispatches;
every cell has 0 bit differences vs the CPU reference and vs the Metal
incumbent.) Logical GFLOP/s rises from 325 to 542 (Q, B=32). At B=32 the
candidate re-reads the weights once per token (≈ 4.0 GB per call, ≈ 540 GB/s
logical × 32 tokens ⇒ ≈ 0.4 ms/token of DRAM-limited floor), so Q at B=32 is
already close to the memory floor of a one-token-per-lane design; K/V, whose
weights fit in cache, gain the most.

Device-measured cascade levels on these fixtures (deterministic activations):
Q B=32 1,010 of 393,216 rows enter L2 and 11 reach L3; K/V B=32 76–85 enter L2
and 1 reaches L3. Real activations give 0.6–2.4 % L2 entries and
0.006–0.015 % L3 rows across all batch sizes (whole-model drivers); the L3
stragglers overlap with the rest of the dispatch at B ≥ 8 and are therefore
invisible in the batched timings.

## 3. Candidate A8b2 — 2 tokens per weight load — rejected for selection

`bf16_a8_strict_dd_cert_s8_v4_b2` runs two tokens per row-lane (weight vector
loaded once per two tokens, two independent certified accumulators). Paired
development sweep, same session, µs:

| B | Q a7 / a8b2 | K a7 / a8b2 | V a7 / a8b2 |
|---:|---:|---:|---:|
| 8 | 2048 / 2119 | 294 / 296 | 285 / 290 |
| 16 | 4392 / 4457 | 971 / 997 | 412 / 443 |
| 19 | 5147 / 5217 | 955 / 966 | 481 / 496 |
| 32 | 8221 / 9315 | 1079 / 1142 | 744 / 800 |

`a8b2` was never faster than one-token-per-lane `a7` (the extra accumulator set
costs more than the halved weight traffic saves at these shapes) in any paired
round; in a later session it was faster once (7.66 vs 8.30 ms at Q B=32), which
is within the session-to-session spread. It remains in the kernel file and in
the qualification suite (0 differences vs a7 on all fixtures) as a measured,
fully strict, non-selected candidate. A 4-token tile was not built: the a8b2
result and the register budget (per-token certified accumulators plus
triple-single L2 reserve) make a larger tile unattractive without a
transposed activation layout.

## 4. Candidates considered and not pursued

* **Hardware `simdgroup_matrix` (FP32 or BF16)**: 8–10× faster in R003.F.3B
  but numerically different; no exact or certifiable formulation of the
  binary64 even/odd tree exists in matrix instructions, so it would require a
  contract change. Not pursued.
* **Uncertified double-single tree (`b1_dd_tree_b4`)**: ≈ 2.5× faster than the
  incumbent at B=16–32, but not strict; excluded by the assignment's numerical
  contract.
* **Certifying L2 intermediates across tokens**: the L2 accumulation is
  per-token independent by construction (separate `sum_abs`, separate triple);
  no cross-token reuse is mathematically valid.
* **B > 32 batches**: outside the qualified batch range; not attempted.
* **Output projection**: unchanged (see GEMV doc §3).

## 5. Scope and eligibility

The production selector applies a7 to every `M < 65536` projection for B ≥ 2
(and to K/V at B=1); partial final batches (B=2,4,7,19,31 tested) are ordinary
dispatches. No shape-specific geometry is used; the same kernel serves decode
and prefill with the incumbent grid.
