# R003.G.2D — Benchmark Methodology

Hardware/host: Apple M3 Max, 40-core GPU, 128 GB unified memory, macOS arm64;
shared host with owner-operated `llama-server` preserved untouched (host
conditions snapshots and raw logs record contention; absolute times fluctuate
and ratios are paired same-process where possible).

## 1. Baseline before-and-after baseline

The archived R003.G.2C production shader (`experiments/r003g2c.../metal/kernels.metal`)
is read-only and was measured fresh for the baseline profile
(`tools/baseline_profile.py`, `evidence/baseline-isolated.json`) and is
available as raw R003.G.2C whole-engine evidence for the "before" table. The
production integration adds a corrected exact reference (`inc`) using
bit-exact libm exp/log ports; the fresh whole-engine benchmark measures both
`g4_recinc` (corrected exact reference) and `g4_recopt` (optimized), plus
compares against the archived R003.G.2C `g4_a7` baseline.

## 2. Isolated kernel measurements

`tools/run_isolated_bench.py` compiles the production merged shader and uses
identical input buffers from captured real 27B/0.8B activations for both
variants. Each row runs 3 paired alternating A/B synchronous dispatches;
metrics are GPU `GPUStart/GPUEnd` time and client-visible wait time; medians
and all raw samples are in `evidence/isolated.json`. Geometry, dispatch count,
device fallback counters and exact bit agreement are recorded per row.
Baseline component probes (`evidence/baseline-isolated.json`) measure the
archived exact kernel and diagnostic kernels for exp(x), softplus, g multiply,
decay exp and sigmoid exp on the same shapes (median of 9 synchronous reps).

## 3. Whole-engine measurements

Driver: `forth/bench-driver-rec.fs` (derived from archived R003.G.2C driver by
`tools/make_drivers.py`); fixed selectors `q8opt`, `vsum optimized`,
`BF16 a7`; variable `B4D_REC_KERNEL` (`inc` | `opt`). Model
`Qwen3.8-27B-UD-Q8_K_XL.gguf` (31,457,991,680 B, SHA-256 verified in
`evidence/model-identity.log`); 48 new tokens (47 committed decode steps),
batch 32, context 4096, workers 10, greedy, state reuse off, warmup 1.
Prompts: w3_short (55 tokens), card185 (166), long512 (547), token IDs from
`experiments/r003e-metal-qwen27b/evidence/workloads.json`.

* Primary: fresh process per run, 3 rotated repetitions; raw logs under
  `evidence/whole-engine/`, structured JSON `evidence/whole-engine-bench.json`.
* Paired: one process per workload, adjacent alternating `inc`/`opt`
  repetitions (`forth/bench-paired-driver-rec.fs`, 5 reps, 12 new tokens),
  providing same-process ratios robust to host drift
  (`evidence/paired-whole-engine.json`). A bounded 0.8B comparison uses the
  same primary driver (`--mode 08b`, 55-token prompt, 24 new tokens, 3 rotated
  reps) in `evidence/whole-engine-bench-08b.json`.

Recorded fields: prefill/decode tokens/s, TTFT, E2E seconds, GPU-active time,
sync waits, effective selectors, request element/fallback/guard/cert counters,
KV upload/download bytes, mapped/copied bytes, token IDs; raw logs kept.
PIDs are tracked via `tools/bench-pids.py`; no owner process is touched.

## 4. Conditional projection and updated modeled profile

The archived R003.G.2B/G.2C category model (KPROF dispatch counts × isolated
kernel medians) is recalculated with our measured isolated gate/decay and
sigmoid times for the affected `recurrent_gating` row only; all other
categories retain their archived modeled values. The projection is explicitly
conditional/modeled, not a measured whole-engine number. Formula reported in
`PERFORMANCE-ANALYSIS.md`:
`1 / ((1 - s) + s / r)` where `s` is the affected modeled share and `r` is
the measured isolated acceleration of that share.

## 5. Cross-engine context

R003.G.1 historical llama.cpp Metal numbers (55/166/547/1352 tokens) are cited
only as labelled historical context; no fresh llama.cpp run was performed and
no contended current measurement is compared against a favorable historical
one without qualification.
