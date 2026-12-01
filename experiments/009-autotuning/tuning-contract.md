# Autotuning Contract and Correctness Policy (Experiment 009)

## Bounded search

The tuner evaluates 21 candidates, staged by family rather than a Cartesian
product:

1. Four Q4_0 x Q8_0 GEMV kernels: scalar, rowloop, fused2, fused4.
2. Four Q8_0 x Q8_0 GEMV kernels: scalar, rowloop, fused2, fused4.
3. Four Q4_1 x Q8_1 GEMV kernels: scalar, rowloop, fused2, fused4.
4. Four cached-attention kernels: portable, dotnative, NEON per-head stages,
   shared GQA-3 NEON.
5. Five worker counts: 1, 2, 4, 8, 12 with the existing 5000-cycle spin setting.

Quantizers remain the existing verified native defaults; they are not separately
tuned in this experiment.

## Correctness gate (established before timing)

Every candidate is run once on identical prepared buffers and compared with the
established portable scalar reference for its family:

- GEMV acceptance: `max_abs_error <= max(1e-4, max_abs(reference) * 1e-5)`.
- Cached-attention acceptance: `max_abs_error <= max(1e-5, max_abs(reference) * 2e-5)`.
- Non-finite outputs are never accepted.
- Candidates are validated outside all timed regions.

Different valid implementations may use different floating-point reduction
orders; bit-identity is not required. The deliberately incorrect test candidate
(`bad-fast-zero`, isolated to the test files) writes zero outputs, benchmarks
faster than valid kernels, fails the gate, and is never selected.

## Representative workloads

Prepared from the actual reference Brain and a real forward pass:

- Q4_0: `blk.0.attn_q.weight` (576 x 576) and `blk.0.ffn_gate.weight` (1536 x 576).
- Q8_0: `token_embd.weight` vocabulary projection (49,152 x 576).
- Q4_1: `blk.0.ffn_down.weight` (576 x 1536).
- Cached attention at contexts 8, 64, 256, 512, and 1023, with the Brain's
  Q/K/V dimensions (9 query heads, 3 KV heads, head dimension 64).
- Worker stage: Q4_0 gate projection plus Q8_0 vocabulary projection.

GEMV activations are real captured activations from the reference forward pass,
quantized with the existing activation quantizers. Attention buffers are
deterministic synthetic FP32 tensors at the Brain's actual dimensions (documented
separately from the real-activation GEMV path).

## Timing and selection

- Warm-up invocation per candidate before measurement.
- 9 measurement rounds by default; candidate order alternates forward/reverse
  across rounds to reduce order bias.
- Selection uses the median, never a single fast sample.
- If two medians are within 2%, the candidate with the lower established-default
  preference rank wins (fused4 for Q4_0, fused2 for Q8_0/Q4_1, neon-stages for
  attention, fewer workers for the pool).
- Q4_0 selection combines the two representative shapes; Q8_0 uses the
  vocabulary projection; Q4_1 uses ffn_down; attention combines all five contexts.
- Worker counts are validated on pool output before timing and selected on the
  combined Q4_0/Q8_0 representative workload.

## Application

`at-apply-selected` / `at-profile-apply` call the existing quiescent-boundary
check, destroy any active pool, bind the selected candidates through the existing
DEFER boundaries, rebuild the worker pool only when `workers > 1`, and invalidate
an active KV cache. User-defined `op-transformer-block`, `op-transformer-block-cached`,
and intervention hooks are not overwritten. `at-config-restore` restores the
previous operation XTs and pool state.

## Versioned non-executable profile

Format `forthbrain-autotune-v1`, one `key=value` per line:

```
profile_format, profile_version, hardware_id, brain_id, brain_sha256,
q4_gemv, q8_gemv, q41_gemv, attn_cached, workers, spin,
quant_q8_0, quant_q8_1, validation_status, tuning_us,
tuning_reps, tuning_contexts, tuning_shapes
```

The loader rejects unsupported format/version, hardware mismatch, Brain identity
or checksum mismatch, unknown candidate or quantizer names, worker counts outside
`{1,2,4,8,12}` or above hardware cores, non-`pass` validation status, and
candidates that fail the current correctness gate. Addresses, execution tokens,
and native pointers are never persisted.

## Measurement limits

- One host (Apple M3 Max), one Brain, one process, one controller.
- No GPU, no training, no new kernels, no cross-architecture claim.
- Timings are wall-clock microseconds (`utime`), not hardware counters.
- The independent evaluation uses a token sequence distinct from the tuning
  token sequence; it is not a general workload suite.
