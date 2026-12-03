# Investigation log — 009I.2A.1

## 1. Baseline

- Read `AGENTS.md`.  No Claude/Anthropic model or delegated subagent was used.
- Verified HEAD `b1479ffe8118c893b46aa727dc8f2e41e947fc62` and a clean working
  tree.
- Re-read 009I.1 (`numerical-acceptance-plan.md`), 009I.2A
  (`REPORT.md`, `numerical-gate-disposition.md`, `investigation-log.md`,
  `next-experiment.md`), 009D/009H BF16 contracts, and the 009I.2A raw captures
  under `build/009i2a/cap9`.
- Re-read the pinned source at
  `/Users/<user>/dev/llama.cpp` (revision
  `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`).

## 2. Reproduction of the divergence

Using the captured `attn_norm-3` row and the real BF16
`blk.3.attn_q.weight`:

- float64 dot with the F32 activation: `1.683e-3` first 64 rows,
  `8.114e-3` all rows at token 0;
- float64 dot with BF16-rounded activation: `2.38e-7` all rows;
- bit-identical to the pinned `Qcur_full-3` capture with exact sequential
  double accumulation.

This reproduced the reported observations and confirmed the cause was the
activation conversion, not weight decode.

## 3. Source tracing

The exact path is documented in `reference-execution-analysis.md`.  Key
findings:

- `GGML_TYPE_BF16` uses `vec_dot_type = GGML_TYPE_BF16` and
  `from_float = ggml_cpu_fp32_to_bf16`;
- with `n_batch=1`, the F32 activation row is converted once into the work
  buffer, then `ggml_vec_dot_bf16` runs;
- on ARM64 the dot falls back to the scalar tail, multiplying in binary32 and
  accumulating in binary64;
- llamafile sgemm is disabled by the `+i8mm` build define and does not handle
  F32×BF16 on ARM anyway; the tiled/repack path does not support BF16;
- workers only partition rows.

## 4. Implementation

- Added `bf16-act-vector-round`, `bf16-prepare-f32`, `bf16-prepare-bf16`,
  `Defer op-bf16-prepare`, `bf16-act-preserve`, `bf16-act-reference`, and
  `bf16-act-reference?` in `src/bf16.fs`.
- `q35-gemv` prepares the activation once per BF16 matrix call, then calls the
  existing `op-matvec-bf16`.
- Added mode-B scratch accounting and lazy allocation to `q35` and `q35r`;
  mode A allocation is unchanged (`485440` full / `650240` recurrent).
- Added `action-of op-bf16-prepare` to `q35-sig`, `q35r-sig`, and `q35m-sig`.
- Added opt-in `FB_BF16_ACT` selection to the existing block/state drivers;
  default remains preserve.

Initial implementation attempt: a wrapper around `op-matvec-bf16` that
converted x internally.  Rejected because it would either recurse or bypass a
user replacement of `op-matvec-bf16`.  The deferred `op-bf16-prepare` design
keeps the weight kernel independently selectable and user-replaceable, and
converts once per matrix call rather than per row.

## 5. Independent tools and tests

- Added `tools/ggml_bf16_activation_check.c`, linked only against the pinned
  GGML libraries.  It exercises `ggml_fp32_to_bf16_row`, the real
  `ggml_mul_mat` CPU graph, and `ggml_vec_dot_bf16`.
- Added `tests/qwen27b-bf16-probe-009i2a1.fs` (single projection, optional
  native/worker selection, prepared-vector dump, timing loop).
- Added `tests/bf16-activation-009i2a1.fs` (edge/actual conversion and
  `op-bf16-prepare` mode checks).
- Added `tests/qwen27b-bf16-state-009i2a1.fs` (mode invalidation, reset/replay,
  restore, hook calls and interventions).
- Added `tests/test_qwen27b_bf16_activation_009i2a1.py` (12 focused tests).
- Extended `tests/qwen27b-block-009i2a.fs` with opt-in `FB_BF16_ACT` and
  `FB_NATIVE_BF16`; the historical default and `FB_NATIVE` semantics are
  unchanged.

## 6. Validation results

- Conversion: 532 edge patterns and the real 5,120-element activation are
  bit-identical between portable Forth, pinned GGML, and independent Python.
- Direct projections: mode B is bit-identical to pinned `ggml_mul_mat` and to
  the captured `Qcur_full-3`, `Kcur-3`, `Vcur-3` for all eight scored tokens.
  Mode A differs by `8.11e-3`, `4.98e-3`, `3.26e-3` at token 0.
- Additional workload: mode B is bit-identical on 4,096 real `output.weight`
  rows; mode A differs by `9.93e-3`.
- Native: fused2 (1 worker) and the 4/8-worker pool produce bit-identical
  outputs to portable and to pinned GGML.
- Stage C: mode A reproduces the 009I.2A failure; mode B passes every fixed
  bound.  `qg`, `gate`, and `v` are bit-identical to the capture; Q/K after
  RoPE are within `9.54e-7`; block output is `2.153e-4`.
- Stage D: layers 31 and 63 pass all fixed stage-C/D bounds (`1.626e-4`,
  `1.129e-3` block max abs).  Layers 30/62 are unchanged from 009I.2A because
  their weights are Q8_0; the unscaled absolute block misses (`7.594e-3`,
  `1.026e-2`) are preserved.
- State: mode switch invalidates, reset/replay is bit-identical, restoring
  preserve reproduces the original, hooks still fire and still change output.

## 7. Failed or corrected attempts (preserved)

- The first state driver draft had the `move` arguments reversed in `st-save`
  and a wrong `compare` stack order in `st-bytes=`.  It produced meaningless
  equal buffers; both were corrected and the full driver then passed.
- A `FB_WORKERS` block-timing attempt loaded the backend package before the
  native BF16 module.  The package re-required `src/bf16.fs` through a different
  path, redefining the prepare words and making the compiled mode check stale;
  scratch accounting then stayed at the mode-A size.  Preloading
  `src/bf16-native.fs` fixed the mode check.  The block driver keeps only
  `FB_NATIVE_BF16`; worker-pool timing is measured in the dedicated projection
  probe, where the pool is initialized correctly.
- The first Python conversion test compared F32 arrays containing NaNs with
  `np.array_equal`, which treats NaN as unequal.  It also compared expanded F32
  values against raw BF16 bits.  The test now compares raw BF16 bits and F32
  bytes separately.
- An early ad-hoc shell loop used zsh's non-splitting of an unquoted variable
  for `FB_NATIVE=1 FB_WORKERS=8`, so the worker count did not reach the probe.
  The recorded worker results use explicit environment assignments.

## 8. Integrity and scope

- Pre-existing experiment archives (711 files, including 009I.2A) are
  byte-identical to the start commit; combined digest
  `7c0b028af95c50d51062ffd91884b60ff1454c955924f9e556fc8b374e79ef73`.
- No complete 27B trunk, public registration, generation, MTP, vision, GPU,
  training, or new assembly optimization was added.
- F03 remains unresolved and is not reinterpreted.
