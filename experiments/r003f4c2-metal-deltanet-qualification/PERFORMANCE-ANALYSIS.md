# R003.F.4C.2 — Bounded Performance Analysis

**Status: order-of-magnitude component measurements only.** This is not a
production performance claim and does not repeat the R003.F.4B/llama.cpp
campaigns. Timings below were taken with the Metal API validation layer
**enabled** (`MTL_DEBUG_LAYER=1`) and therefore must not be read as release
numbers.

## 1. What was measured

Single-encode microbenchmark from the R003.F.4C.1 harness (20 warm iterations,
begin → encode → commit → blocking wait, one `ssm_delta_f32_exact` dispatch per
iteration, 27B shape `n_v=48, n_k=16, s_k=128, B=1`, GPU state preset to zero):

| Kernel | Wall time per step (µs) | Conditions |
|---|---|---|
| Recovered R003.F.4C.1 kernel (baseline) | **677.8** | same session, same harness, debug layer on |
| Corrected R003.F.4C.2 kernel | **609.2** | same session, same harness, debug layer on |

`evidence/baseline-recovered-kernel-r4c1-suite.log` and
`evidence/r4c1-suite-corrected-kernel.log`. The correction adds a handful of
float operations per guard and removes the zero-operand fast-path case. On
ordinary fixtures it also *increases* the number of guard rejections (the
counterexample rows now fall back and are computed exactly). The measured
difference is within the run-to-run variation of this microbenchmark and must
not be reported as a speed-up.

## 2. What was **not** measured

* **CPU incumbent per-step time.** The harnesses do not time the native CPU
  operator. The comparison figure used by prior assignments comes from the
  R003.F.4B handoff (48-layer CPU DeltaNet island ≈ 154–161 ms per 16 decode
  steps, i.e. ≈ 9.6–10 ms/step); that is *prior evidence*, not a measurement
  of this assignment.
* **GPU-only execution time vs command submission/synchronisation overhead.**
  The bridge fills a timing buffer per command buffer, but the runs archived
  here print wall-clock per client round-trip only, so submission and
  synchronisation overhead are *included* and cannot be separated.
* Non-debug (release-configuration) timings.
* Prefill batches (`B = 32`) and 0.8B-shape kernel benchmarks.
* Any whole-model measurement, and the `65 → 17` blocking-waits-per-27B-token
  target: that remains a **topology-derived forecast**, not a measurement.

## 3. Fast-path acceptance and fallback rates

Kernel-internal counters are not instrumented; these are **model-derived**
statistics from `tools/delta_model.py`, which reproduces the device's guard
decisions bit-for-bit on every fixture it was compared against:

| Fixture | delta fast / exact | out fast / exact | Comment |
|---|---|---|---|
| ordinary random data | 100 % fast | 100 % fast | production-like magnitudes |
| archived FTZ counterexample | 0 % / 100 % exact | 100 % fast | corrected guard refuses the row |
| hazard-family magnitudes (`2⁻⁵¹` operands) | 0 % / 100 % exact | 100 % fast | small magnitudes ⇒ fallback |
| decay outside the guard (`exp(−70)`) | mixed | mixed | exact decay/delta fallbacks |

For ordinary data the corrected kernel keeps the fast path; fallbacks are
concentrated in small-magnitude, zero-containing or extreme-decay rows.

## 4. Memory and scratch requirements (exact, from the dimensions)

| Quantity | 27B (`n_v=48, n_k=16, s_k=128`) | 0.8B (`n_v=16, n_k=16, s_k=128`) |
|---|---|---|
| Persistent DeltaNet state, per layer per context | `786 432` f32 = **3.0 MiB** | `262 144` f32 = **1.0 MiB** |
| Persistent Conv1D history (kernel 4, conv_dim 10240 / 6144) | `3 × 10240` f32 ≈ **0.12 MiB** | `3 × 6144` f32 ≈ **0.07 MiB** |
| Per-dispatch `qk` scratch | `2 · n_k · s_k · B` f32 = 4 KiB·B | 4 KiB·B |
| Per-dispatch `v` slice scratch | `v_stride · B` f32 ≈ 40 KiB·B | 24 KiB·B |
| Per-dispatch output scratch | `n_v · s_k · B` f32 = 24 KiB·B | 8 KiB·B |
| Threadgroup scratch (fast-path `tg_row`) | 4 × 128 × 4 B = 2 KiB per threadgroup | same |

Whole-model persistent state for the 48 linear layers of a 27B conversation is
therefore ≈ 48 × (3.0 + 0.12) MiB ≈ **150 MiB per context**, all GPU-resident.
That is a *computed* figure from the dimensions, not a measurement of
allocation.

## 5. Conditional assessment

* If the production dispatcher can keep each layer's `ssm_delta_f32_exact`
  dispatch inside an already-open command buffer (no additional blocking wait
  per layer), the component cost is the single-encode measurement above plus
  GPU execution; the removed per-layer CPU island is the dominant win and has
  **not** been measured end to end.
* If GPU execution time, once measured separately from submission overhead,
  turns out to be smaller than that overhead, the integration should batch
  several layers per command buffer (the graph=3 topology) rather than
  optimise the kernel further.
* The corrected guard does not change the acceptance rate on ordinary data, so
  it does not move the performance target in either direction.

## 6. Reproduction

```
build the assignment-local bridge and merged shader:
  python3 experiments/r003f4c2-metal-deltanet-qualification/tools/assemble_kernels.py --check
MTL_DEBUG_LAYER=1 FORTHBRAIN_LIBDIR=build/tmp/r003f4c2/lib \
  ~/local/gforth-1.0.2/bin/gforth-fast \
  experiments/r003f4c2-metal-deltanet-qualification/forth/qualify-delta-r4c1-regression.fs
python3 experiments/r003f4c2-metal-deltanet-qualification/tools/campaign.py \
  --json experiments/r003f4c2-metal-deltanet-qualification/evidence/delta-campaign.json
```
