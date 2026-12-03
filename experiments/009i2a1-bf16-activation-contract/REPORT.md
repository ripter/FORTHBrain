# Experiment 009I.2A.1 — BF16 activation-contract compatibility

- **Starting commit:** `b1479ffe8118c893b46aa727dc8f2e41e947fc62`
- **Implementation/final commit:** the commit containing this archive
  (reported in the final message)
- **Model assistant used:** DeepSeek Flash Latest (`openrouter`,
  `~deepseek/deepseek-flash-latest`); no Claude or Anthropic model was used
- **Target:** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`,
  31,457,991,680 B, SHA-256
  `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`
- **Reference:** llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`,
  pinned CPU build, one token per decode, one thread, `n_batch=1`, F32 K/V,
  flash attention disabled
- **Development duration:** approximately 80 minutes
- **Scope:** actual target layers `0,3,30,31,62,63`; no complete 64-layer
  trunk, no public 27B registration, no MTP, no generation, no GPU.

**Result: the reported BF16 activation-contract difference is reproduced and
explained from the pinned source. A new explicit reference-compatible mode
(`bf16-act-reference`) rounds the F32 activation to BF16 once per matrix call
and reuses the existing BF16 weight GEMV. On the actual 27B layer-3 workload it
makes the Q/gate, K and V projections bit-identical to pinned GGML and the
captured reference. Stage C now passes every fixed Q/K, attention and block
bound; the historical mode-A failure is preserved unchanged. Representative
full-attention layers 31 and 63 also pass the original stage-D local bounds.
The representative recurrent layers 30 and 62 are unchanged because their
weights are Q8_0; their unscaled absolute block misses remain the concrete
stage-D blocker. The public 27B guard stays enabled and F03 remains
unresolved.**

---

## 1. Repository and target identity

The working tree was clean at the expected start commit.  The focused suite
recomputes the full target SHA-256 and size and matches them exactly.  The
pinned reference source is at the declared revision.  Historical experiment
archives are byte-identical to the start commit (711 files, zero mismatches;
combined digest
`7c0b028af95c50d51062ffd91884b60ff1454c955924f9e556fc8b374e79ef73`).

| Field | Value |
|---|---|
| Architecture | `qwen35`, GGUF v3 |
| Trunk / MTP | 64 / 1 (`blk.64`, 15 NextN tensors) |
| Full attention | layers `3,7,...,63` (16) |
| Recurrent | 48 trunk layers |
| Hidden / FFN | 5,120 / 17,408 |
| Query / KV heads / head dim | 24 / 4 / 256 |
| RoPE | 64 dims, sections `[11,11,10,0]`, base 1e7 |
| Recurrent | `s_k=128`, `n_k=16`, `n_v=48`, conv `10,240`, kernel 4 |
| BF16 tensors used here | full-attention `attn_q`, `attn_k`, `attn_v`; `output.weight` |
| Q8_0 tensors | recurrent projections and all FFN/output projections |

No MTP tensor is executed or allocated.

## 2. Established execution contract

The pinned path is documented in
[reference-execution-analysis.md](reference-execution-analysis.md):

- `GGML_TYPE_BF16` sets `vec_dot_type = GGML_TYPE_BF16` and
  `from_float = ggml_cpu_fp32_to_bf16`.
- With `n_batch=1`, `ggml_mul_mat` converts the F32 activation row to BF16
  **once** into the work buffer, then calls `ggml_vec_dot_bf16`.
- On ARM64 the dot uses the scalar tail: binary32 products, binary64
  accumulation, binary32 store.
- Rounding is round-to-nearest-even; signed zero and infinities are preserved,
  NaN is forced quiet, BF16 subnormals are not flushed by this path.
- Llamafile sgemm is disabled by the `+i8mm` build define and does not handle
  F32×BF16 on ARM anyway; the tiled/repack path does not support BF16.  Worker
  count only partitions rows.

The two FORTHBrain contracts are described in
[bf16-activation-contract.md](bf16-activation-contract.md):

| Mode | Activation | Weight | Accumulation |
|---|---|---|---|
| A `bf16-act-preserve` (default, historical) | F32 | BF16 | existing binary64 GEMV |
| B `bf16-act-reference` (new) | rounded once to BF16, expanded to F32 | BF16 | same existing GEMV |

Mode B is selected through the deferred `op-bf16-prepare`; the weight kernel
`op-matvec-bf16` is unchanged and can still be portable, native, pooled or
user-replaced.

## 3. Implementation

- `src/bf16.fs`: added `bf16-act-vector-round`, `bf16-prepare-f32`,
  `bf16-prepare-bf16`, `op-bf16-prepare`, `bf16-act-preserve`,
  `bf16-act-reference`, `bf16-act-reference?`.
- `src/qwen35-block.fs`: BF16 `q35-gemv` prepares the activation once, then
  calls the existing kernel.  Added mode-B scratch accounting/lazy allocation
  and `op-bf16-prepare` to the block validity signature.
- `src/qwen35-recurrent.fs`: same for recurrent blocks, with scratch sized for
  the recurrent dimensions.
- `src/qwen35-model.fs`: vocabulary projection and model signature include the
  new selector and prepared-activation scratch.
- Mode A allocates no new scratch and preserves the historical 009I.2A
  allocation figures (`485440` full, `650240` recurrent).  Mode B adds one
  prepared-activation vector (`555072` / `719872` at capacity 8).
- Tests/tools: `tests/qwen27b-bf16-probe-009i2a1.fs`,
  `tests/bf16-activation-009i2a1.fs`,
  `tests/qwen27b-bf16-state-009i2a1.fs`,
  `tests/test_qwen27b_bf16_activation_009i2a1.py`, and
  `tools/ggml_bf16_activation_check.c`.
- Existing drivers gained opt-in `FB_BF16_ACT` (default preserve);
  `qwen27b-block-009i2a.fs` also gained `FB_NATIVE_BF16`.

No GGML/llama.cpp code is linked into FORTHBrain.  No new assembly kernel,
autotuning campaign, loader, GPU path or model registration was added.

## 4. Independent numerical validation

### Conversion

532 edge patterns (both zeros, both infinities, quiet/signaling NaNs, BF16
subnormals, smallest normal, maximum-finite boundary, random patterns) and the
real 5,120-element `attn_norm-3` vector:

- portable Forth vs pinned `ggml_fp32_to_bf16_row`: **bit-identical, 0
  mismatches**;
- pinned GGML vs independent Python RNE: **bit-identical, 0 mismatches**;
- F32 expansion vs GGML expansion: **byte-identical**.

### Actual query/gate, key and value projections

Mode B (`bf16-act-reference`) vs pinned `ggml_mul_mat` and the captured
reference, all eight scored tokens:

| Tensor | Tokens | vs pinned GGML | vs capture | Mode A token-0 max abs |
|---|---:|---|---|---:|
| `blk.3.attn_q.weight` | 8 | bit-identical | bit-identical | `8.114e-3` |
| `blk.3.attn_k.weight` | 8 | bit-identical | bit-identical | `4.978e-3` |
| `blk.3.attn_v.weight` | 8 | bit-identical | bit-identical | `3.263e-3` |

The reported `1.683e-3` first-64-row F32-activation difference and the
`2.38e-7` BF16-rounded-activation difference are reproduced.  The exact
sequential double dot with the rounded activation is bit-identical to the
capture, demonstrating that accumulation was tested rather than assumed.

### Additional real BF16 workload

`output.weight` first 4,096 rows × 5,120: mode B is **bit-identical** to pinned
GGML; mode A differs by `9.929e-3` max abs.

### Native and workers

`attn_q` `[12288 × 5120]`:

| Implementation | Workers | Output vs portable/GGML |
|---|---:|---|
| `gemv-bf16-f32` portable | 1 | reference |
| `gemv-bf16-f32-forth-fused2` | 1 | bit-identical |
| `pool-gemv-bf16` | 4 | bit-identical |
| `pool-gemv-bf16` | 8 | bit-identical |

The full layer-3 block with native BF16 fused2 is also bit-identical to the
portable mode-B block, including Q/K/V, attention output and block output.

## 5. Stage C — actual layer 3 full attention

The exact 009I.2A workload (tokens, positions, actual `l_out-2` predecessor
rows, real BF16 weights) was repeated.  Mode A reproduces the historical
failure.  Mode B passes every fixed bound.

Mode B:

| Quantity | Max abs | Relative | Cosine | Result |
|---|---:|---:|---:|---|
| `attn_norm` | 7.63e-6 | 8.48e-8 | 1.0 | pass |
| `Qcur_full` (Q/gate) | **0** | **0** | 1.0 | pass, bit-identical |
| `gate_reshaped` | **0** | **0** | 1.0 | pass, bit-identical |
| Q after RoPE | 9.54e-7 | 9.16e-8 | 1.0 | **pass** |
| K after RoPE | 9.54e-7 | 8.54e-8 | 1.0 | **pass** |
| V | **0** | **0** | 1.0 | pass, bit-identical |
| `attn_pregate` | 2.62e-6 | 5.36e-7 | 1.0 | **pass** |
| `attn_gated` | 6.85e-7 | 3.35e-7 | 1.0 | pass |
| `attn_output` | 4.77e-6 | 3.33e-7 | 1.0 | pass |
| `attn_residual` | 7.63e-6 | 1.49e-7 | 1.0 | pass |
| `attn_post_norm` | 4.77e-7 | 1.14e-7 | 1.0 | pass |
| `ffn_up` | 1.89e-4 | 7.39e-5 | 0.999999995 | pass |
| `ffn_gate` | 1.89e-4 | 7.60e-5 | 0.999999996 | pass |
| `ffn_swiglu` | 9.19e-5 | 1.56e-5 | 0.999999998 | pass |
| **Block output** | **2.153e-4** | **4.17e-6** | **0.999999999** | **pass** |

Per-head Q/K normalization is independently checked: applying Python RMSNorm
with the real `attn_q_norm`/`attn_k_norm` weights to the bit-identical
Q/gate and K projections reproduces the captured `Qcur_normed`/`Kcur_normed`
buffers within `1.35e-6` max abs for layers 3, 31 and 63.  The FORTH path's
post-RoPE agreement is bounded by the Q/K table above.

Mode A's first meaningful divergence remains `Qcur_full` (`2.086e-2`), with
Q/K after RoPE `1.145e-2`/`1.215e-2` and block output `4.619e-2`; the
historical failure is preserved verbatim in `stage-c-results.json`.

No stage-C bound was relaxed.  The fixed bounds were Q/K `1e-3` abs/rel and
cosine `0.99995`; attention `2e-3`; block `2e-3`/`1e-3`/`0.9999`.

## 6. Stage D — representative middle and late layers

Evaluated only after stage C passed, against the original local bounds.

| Layer | Kind | Block max abs | Relative | Cosine | Outcome |
|---:|---|---:|---:|---:|---|
| 31 | full attention | 1.626e-4 | 7.94e-7 | 1.0 | **pass** |
| 63 | full attention | 1.129e-3 | 3.64e-6 | 1.0 | **pass** |
| 30 | recurrent (Q8_0) | 7.594e-3 | 3.70e-5 | 0.999999853 | fixed absolute fails 3.80× |
| 62 | recurrent (Q8_0) | 1.026e-2 | 5.98e-5 | 0.999999983 | fixed absolute fails 5.13× |

For layers 31 and 63, every intermediate stage also passes the `2e-3`/`1e-3`/
`0.9999` local bounds; `qg`, `gate` and `v` are bit-identical to the capture.

Layers 30 and 62 are bit-identical between mode A and mode B (their weights are
Q8_0 and do not exercise the BF16 activation contract).  Their unscaled
absolute misses are preserved, not hidden.  The first layer-30 stage over
`2e-3` is `linear_attn_out`/`attn_residual` (`2.267e-3`); the FFN then grows
the error.  Layer 62 first exceeds the bound in `ffn_swiglu` (`1.210e-2`).
The 009I.1 plan has no stage-D dynamic-range clause, so the layer-0 rule
(ratio `6.0785`, authorized only for stage B) is **not** extended
retrospectively.

Layer 0 was re-run under mode B and is unchanged from 009I.2A: block output
`9.384e-4`, state `1.159e-3`, conv history `1.296e-3`; it still passes under the
predeclared stage-B dynamic-range rule, and the strict unscaled misses for
conv history and `ffn_gate` remain recorded.

## 7. State, interventions and lifecycle

`state-validity-results.json` records:

- mode change invalidates `q35`, `q35r` and `q35m` state through the operation
  signature;
- an invalid state rejects the next block step;
- reset after the switch is valid and replay is bit-identical;
- switching back to preserve reproduces the original output bit-for-bit;
- FFN and attention-gate hooks still fire in mode B, counting hooks do not
  change output, and an intervention still changes output; removing the
  intervention restores the reference output;
- existing recurrent and KV lifecycle drivers pass all named checks in mode B
  (`RS_FAILS=0`, `KV_FAILS=0`, `KS_FAILS=0`);
- all committed K/V cache slots remain byte-identical to the block's post-RoPE
  K/V buffers in mode B (8 tokens × 3 full-attention layers).

## 8. Measured performance

Focused observations on one machine; not complete-model throughput.

`attn_q` projection `[12288 × 5120]`, average of repeated calls:

| Mode | Implementation | Workers | Average |
|---|---|---:|---:|
| A | `gemv-bf16-f32` | 1 | 173.8 ms |
| B | `gemv-bf16-f32` | 1 | 175.5 ms |
| B | `gemv-bf16-f32-forth-fused2` | 1 | 7.15 ms |
| B | `pool-gemv-bf16` | 4 | 1.78 ms |
| B | `pool-gemv-bf16` | 8 | 1.11 ms |

Layer-3 block sections (8 tokens, process-level model mmap excluded from the
section timers):

| Run | Projections | FFN | Attention | RoPE |
|---|---:|---:|---:|---:|
| A portable | 2.040 s | 3.583 s | 1.317 ms | 84 µs |
| B portable | 2.135 s | 3.466 s | 1.305 ms | 82 µs |
| B native BF16 fused2 | 0.479 s | 3.468 s | 1.267 ms | 80 µs |

Mode B adds one K-element portable activation round per GEMV; it does not
change the selected weight kernel.  The projection section improves by about
4.2× with native fused2, while the Q8_0 FFN dominates the portable block.

## 9. Regression and archive integrity

| Suite | Tests | Outcome |
|---|---|---|
| New 009I.2A.1 focused suite | 12 | pass (285.084 s) |
| Existing BF16/full-attention/recurrent/native suites | 38 | pass (149.347 s) |
| 009I.1 compatibility suite | 9 | pass (7.187 s) |
| 009I.2A historical block suite | 8 | pass (263.900 s) |
| Broad unittest discovery | **204** | **pass (1,353.112 s)** |
| Pre-existing experiment archives | 711 files | byte-identical, zero mismatches |

The historical baseline was `192/192`; the twelve new tests bring discovery to
`204/204`.  No historical tolerance was relaxed.  The archive-integrity digest
is `7c0b028af95c50d51062ffd91884b60ff1454c955924f9e556fc8b374e79ef73`.

## 10. Remaining blocker and limits

1. **Stage-D recurrent absolute bound.** Layers 30 and 62 (Q8_0 weights) still
   exceed the fixed `2e-3` absolute block/output bound.  Relative and cosine
   criteria pass.  This is not caused by the BF16 activation contract and is
   unchanged from 009I.2A.  No stage-D dynamic-range clause exists.
2. No complete 27B trunk execution, vocabulary parity after the trunk,
   incremental full-model replay, generation, MTP, vision, GPU, training or
   public registration.
3. F03 remains unresolved and is not reinterpreted by this experiment.
4. Performance numbers are bounded single-block/projection observations.

## 11. Deliverables

| File | Contents |
|---|---|
| `REPORT.md` | This report |
| `environment.json` | Platform, target, reference, workload, scope |
| `bf16-activation-contract.md` | The two selectable contracts, rounding, state, allocation |
| `reference-execution-analysis.md` | Pinned GGML source path and reproduction |
| `conversion-correctness-results.json` | Edge/actual conversion evidence |
| `projection-comparison-results.json` | Q/K/V and additional BF16 workloads |
| `stage-c-results.json` | Layer-3 mode A and mode B, bound by bound |
| `stage-d-results.json` | Layers 31/63 pass; 30/62 preserved misses; layer 0 recheck |
| `state-validity-results.json` | Invalidation, replay, restore, hooks, lifecycle |
| `performance-results.json` | Projection and block timings, active implementations |
| `regression-results.json` | Focused, broad and archive-integrity outcomes |
| `archive-integrity.json` | Historical archive byte check |
| `investigation-log.md` | Chronology and corrected attempts |
| `next-experiment.md` | Scoped remaining recurrent blocker |
| `tools/ggml_bf16_activation_check.c` | Independent pinned-GGML harness |
| `tools/collect_results.py` | Result archive collection |
| `tools/archive_integrity.py` | Historical archive verifier |

## 12. Reproduction

```sh
# focused new suite (captures reference, builds the pinned harness, runs
# conversion/projection/native/stage-C/stage-D/state checks)
python3 -m unittest -v tests.test_qwen27b_bf16_activation_009i2a1

# result archives
python3 experiments/009i2a1-bf16-activation-contract/tools/collect_results.py

# historical archive integrity
python3 experiments/009i2a1-bf16-activation-contract/tools/archive_integrity.py

# broad regression
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

Raw captures, weight slices, the compiled harness and per-run buffers remain
under ignored `build/009i2a1/`.  No model weights or generated binaries are
committed.

## 13. Completion statement

The BF16 activation contract is now explicit and selectable.  The historical
precision-preserving path remains the default and its 009I.2A stage-C failure
is preserved.  The new reference-compatible path reproduces pinned GGML
bit-for-bit on the actual 27B Q/K/V projections, resolves stage C, and passes
the representative full-attention stage-D layers 31 and 63.  The remaining
concrete blocker is the fixed absolute stage-D bound on the Q8_0 recurrent
layers 30 and 62, which is unrelated to this BF16 change and is recorded
without widening the gate.  The public 27B guard remains enabled, F03 remains
unresolved, and no complete-model, MTP, generation, GPU, training or public
support claim is made.
