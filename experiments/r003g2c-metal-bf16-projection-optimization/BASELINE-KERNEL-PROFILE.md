# R003.G.2C — Baseline Profile of the Production Strict BF16 Projection

Incumbent = production Metal kernels `bf16_a6_strict_dd_cert_s8` (B<16 or
M ≥ 65536) and `bf16_a6_strict_dd_cert_s8_b4` (B ≥ 16, M < 65536), measured on
real 27B GGUF tensors with identical deterministic activations
(`evidence/isolated/final-isolated-*.json`, final kernel revision, paired A/B
rounds, host snapshot in the same files). Earlier development measurements are
`evidence/isolated-b1-b7.json`, `evidence/isolated-b8-b32.json`.

## 1. Incumbent decode (B=1)

| shape | incumbent µs | logical GB/s | sync client command µs |
|---|---:|---:|---:|
| Q 12288×5120 | 836.6 | 150.4 | 1106 |
| K 1024×5120 | 532.7 | 19.7 | 778 |
| V 1024×5120 | 535.4 | 19.6 | 802 |

Per decode token (16 full-attention layers) the incumbent consumes
`2.35 GB` of logical weight bytes in `30.48 ms` of kernel time
(Q `13.39 ms`, K `8.52 ms`, V `8.57 ms`). The same kernels measured in five
sessions of this assignment spanned `826–1105 µs` (Q) and `530–830 µs` (K/V);
the absolute spread is shared-host state, the ratios within a session are not.

Reference points: R003.G.2B Q8 decode 312–328 GB/s logical, R003.G.1
streaming read 368.3 GB/s (contextual, not a projection ceiling), the FP32
research kernel `c1` on Q at B=1 344 GB/s (unqualified).

## 2. Incumbent batched prefill

| B | Q: a6/a6b4 µs | K: a6/a6b4 µs | V: a6/a6b4 µs |
|---:|---:|---:|---:|
| 8 | 3696.3 | 690.7 | 697.2 |
| 16 | 6526.4 | 1004.5 / 1250.2 | 956.3 / 1333.1 |
| 19 | 7752.2 | 1103.8 / 1341.6 | 1115.2 / 1528.6 |
| 32 | 12381.1 | 1521.4 / 1856.3 | 1553.6 / 1728.2 |

The production dispatch uses `a6b4` for **all** `M < 65536` shapes at B ≥ 16,
although for K/V (M=1024) the single-token `a6` is 1.2–1.4× faster than
`a6b4`; that is an incumbent-side inefficiency, not a property of strict
arithmetic. Prefill is compute-bound (`a6b4` Q at B=32 ≈ 325 GFLOP/s logical,
logical single-pass weight bandwidth only 10 GB/s because weights are reused
across tokens).

## 3. Where the incumbent time goes

1. **Exact-integer fallback rows dominate small-M and contribute heavily to
   Q.** The incumbent certificate rejects 0.59–0.80 % of real rows (archived
   R003.F.3B measurement) and sends each rejected row through the integer
   binary64 emulation on its eight lanes. That path is a serial 640-iteration
   chain on a single SIMD group, so an isolated fallback row costs hundreds of
   microseconds: a 64-row K window containing one fallback row measured 445 µs
   versus 43 µs for the same window without one (in-session exploratory
   measurement, reproduced across several windows; ±0.6–0.7 ms per isolated
   fallback row at Q scale). With 6–100 fallback rows per real projection call,
   this is the dominant term for K/V and a large term for Q.
2. **The certificate is conservative by ~2^5–2^8.** Its margin
   (`2^-45·sum_abs`) is set by the double-single rounding error
   (`3·2^-48·sum_abs`), although the quantity that actually needs protection
   against the CPU reference is the binary64 tree rounding error
   (`2^-53·sum_abs`). A row fails with probability `≈ 2·ε_b/ulp(result)`, which
   is why the rejection rate is percentages and not parts per million.
3. **Throughput on Q.** The certified fast path needs ≈ 27 scalar float/integer
   operations per MAC (TwoProd, two TwoSums, magnitude accumulation, per-element
   exponent guards with branches); at B=1 that is ≈ 150 GB/s logical, i.e.
   compute/issue-bound rather than DRAM-bound (the FP32 research kernel reaches
   344 GB/s on the same shape). Per-thread `float4` vectorization does **not**
   reduce the instruction count on a 32-lane-wide GPU: the candidate's L1 costs
   the same ≈ 26 lane-operations per MAC.
4. **K/V at B=1 are latency-limited.** 8,192 threads (64 threadgroups) each run
   a 640-iteration serial chain across a 10.5 MB tensor, giving ~20 GB/s even
   though the tensor fits in cache (`c1` 610 GB/s on the same shape).
5. **Not DRAM bandwidth at prefill, not dispatch overhead.** Client-visible
   dispatch overhead per projection (200–400 µs for small shapes) is hidden by
   graph=4's single command buffer; isolated sync `command_ms` is reported
   separately in the JSON and is never used for kernel conclusions.

## 4. Device-measured fallback structure (candidate cascade, same weights)

`evidence/kernel-qualification.json`, deterministic activations: Q B=1
25–35 of 12,288 rows enter the triple-single level and 0–1 reach the exact
level; K/V B=1 1–4 rows enter L2 and 0 reach L3. On real 27B activations
(whole-model drivers, device counters): 0.6–2.4 % of rows enter L2 and
0.006–0.015 % reach L3.

## 5. Submission / synchronization overhead (whole engine)

graph=4 keeps exactly one blocking wait per forward and zero KV
upload/download in every run of this assignment (`sync_waits` equal to the
forward count in `evidence/whole-engine-bench.json` and the server demo);
graph=2 sync BF16 projections add one wait per projection and are unchanged by
R003.G.2C.

## 6. Host conditions

Apple M3 Max 128 GiB, macOS 27.x; owner `llama-server` (Qwen4-35B-A3B) active
throughout and never touched; GPU utilization snapshots show the benchmarked
process at 95 % device utilization with 0–3 % from others in the isolated
sessions. Absolute times are therefore state-dependent; all claims in this
assignment are paired within a process.
