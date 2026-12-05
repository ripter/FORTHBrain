# Native Worker Stability Assessment — R002.S

**Scope:** Mandatory prerequisite characterization of the pre-existing
nondeterministic native worker instability first reported in 009I.4R.3
(experiments/009i4r3-pool-safety/), bounded to ~15 minutes of investigation.

## 1. Reported instability (from 009I.4R.3, section 9)

> Pre-existing pool instability with the wider native module set: loading the
> f16/bf16 native modules before/around the parallel pool can trigger
> nondeterministic SIGILL (illegal instruction) or, rarely, wrong values in a
> worker-parallel dispatch. Reproduces with the pre-fix code; not introduced by
> the 009I.4R.3 correction; worker-containment regressions run in the minimal
> module configuration where behaviour is stable.

## 2. Module configurations identified

| Configuration | Modules loaded | Where exercised | Historical status |
|---|---|---|---|
| **Minimal pool** | `src/model-native.fs` (pool-state.fs + q8_0/q4_1 native GEMV) | `tests/pool-*-009i4r3.fs` | Stable (20/20 clean runs) |
| **Wide (production)** | forthbrain.fs → qwen35 architecture → apple-arm64 backend: `f16-native.fs`, `bf16-native.fs`, `kv-cache-native.fs` (→ model-native.fs), `ssm-native.fs`, `gemm-native.fs`, `pool-state.fs` | Normal CLI/model inference; `tests/test_performance_009i4a.test_04` | **Instability reported** when f16/bf16 native modules load around the parallel pool |

The production configuration (used by the normal Qwen3.8-27B and Qwen3.5-0.8B
CLI paths) is the **wide** configuration. Loading order in `backends/apple-arm64/backend.fs`:
model-native.fs (requires pool-state.fs) is loaded via `requires=src/model-native.fs`,
then `f16-native.fs`, `bf16-native.fs`, `kv-cache-native.fs`, `ssm-native.fs`,
`gemm-native.fs` are `included`.

## 3. Bounded stability verification performed (R002.S)

All probes run as isolated subprocesses with hard timeouts; any SIGILL crashes
the probe process (nonzero exit) rather than hanging the suite.

### 3.1 Minimal configuration (pool regressions)
`python3 -m unittest -v tests.test_pool_safety_009i4r3` — **6/6 pass**, 0.369 s.
(exception containment, worker-side throw recovery, partition compat,
chat-history-bytes, SmolLM2 model-level, Qwen3.5 worker reuse).

### 3.2 Wide configuration — 27B production stack, 10 workers vs 1 worker bit-identity
`tests.test_performance_009i4a.TestPerformance009I4A.test_04_target_27b_scratch_and_1w_vs_10w_bit_identity`
run **3×**: all pass (`009I4A_27B_BIT_EXACT_OK`), ~1.6 s each. This loads the full
wide module set via `fb-open-experimental-27b` and compares 10-worker vs 1-worker
hidden state and logits byte-for-byte.

### 3.3 Wide configuration — repeated full-stack generation identity (small model)
`build/r002s-stability-probe.fs` (archived in `tools/`): loads the production
stack (forthbrain.fs + chat-session → qwen35 → apple-arm64 backend), opens
Qwen3.5-0.8B once, then captures greedy token streams at 8 workers (×4
repetitions) and cross-checks 8 vs 12 vs 16 vs 1 workers for byte-identical
token sequences (8 tokens each, 13-token prefill, batch 8).

Run **5×** in this spike, plus the archived run: **all R002S_STABILITY_OK**,
sequences identical across all worker counts and repetitions
(`evidence/stability-probe.log`):
```
pass nw=8  seq:9419 0 2500 628 353 1438 488 3242   (×4)
nw=12 identical
nw=16 identical
nw=1 identical
R002S_STABILITY_OK
```

### 3.4 Fresh complete-model measurements under the production configuration
- Qwen3.8-27B, 10 workers, batch 8: decode **3.63–3.70 tok/s** (6 measured
  passes across two tool runs), prefill 13 tokens ≈ 1.36 s
  (`evidence/27b-decode.log`, `evidence/27b-decode-archived.log`).
- Qwen3.5-0.8B, 8 workers, batch 8: decode **68.7–69.9 tok/s**,
  prefill 13 tokens ≈ 90 ms (`evidence/08b-decode.log`).
Both match the historical baselines (3.65–3.69 and 68.5–72.5), i.e. no
per-measurement degradation.

## 4. Findings

1. **No SIGILL or wrong-value event was observed** in the wide (production)
   configuration during bounded repeated testing in this spike: 5× full-stack
   small-model probe (each exercising 7 worker-parallel dispatches at 4 worker
   counts), 3× 27B 10w-vs-1w bit-identity runs, plus the 27B/0.8B decode runs.
2. **The instability is nondeterministic and configuration-dependent.** A
   bounded pass does **not** prove it cannot occur; the reported trigger is
   f16/bf16 native modules loading around the parallel pool in the wide set.
3. **The production 27B configuration is the wide configuration** and therefore
   carries the residual risk. Observed evidence is consistent (no failures in
   bounded testing), but the historical warning stands.
4. **Numerical identity holds** across worker counts (1/8/10/12/16) whenever a
   run completes — consistent with the pool partition contract (byte-identical
   outputs across aligned partitions; see 009I.4R.3 section 5).

## 5. Benchmarking configuration established (recommended for R002.S measurements)

- Module set: full production stack (wide), because that is the configuration
  whose performance we are characterizing; alternative (minimal) configuration
  would not reflect real decode/prefill.
- Worker counts: **10 for Qwen3.8-27B, 8 for Qwen3.5-0.8B** (009I.4A optimum).
- Batch size 8; incremental state reuse on (default).
- Subprocess isolation with `timeout`; every measurement process verifies its
  own exit status; any SIGILL/abort is treated as a failed measurement, **never
  discarded** to make a configuration look stable.
- Numerical identity gates: 27B 10w-vs-1w byte-identity (existing regression)
  and the R002.S full-stack sequence-identity probe.

## 6. Limitation statement

A successful bounded test does not prove the nondeterministic failure cannot
occur. R002.S performance measurements are therefore reported with the caveat
that the wide configuration retains a small, previously documented residual
instability risk; every timed run additionally carries its own exit-status and
identity checks. No evidence of instability was observed during this spike.

## 7. Reproduction

```sh
export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
export TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1

# minimal pool regressions
python3 -m unittest -v tests.test_pool_safety_009i4r3

# wide-config 27B bit identity (3x)
python3 -m unittest -v \
  tests.test_performance_009i4a.TestPerformance009I4A.test_04_target_27b_scratch_and_1w_vs_10w_bit_identity

# wide-config full-stack identity probe (5x recommended)
gforth-fast build/r002s-stability-probe.fs
```

Archived probe source: `experiments/r002s-m3-max-optimization-spike/tools/stability-probe.fs`
(requires `build/` copies of the native dylibs; run from the repository root).
Raw captures: `evidence/stability-probe.log`.
