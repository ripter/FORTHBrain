# Experiment 009I.2A — actual Qwen3.8-27B transformer-block execution

- **Starting commit:** `2cd8a95129cc1572ef70e5cd183f3d3d285c8c9e`
- **Implementation commits:** the commit(s) adding this archive and the focused
  test/driver
- **Final commit:** the commit containing this report (reported in the final
  message)
- **Model assistant used:** DeepSeek Flash Latest (`openrouter`,
  `~deepseek/deepseek-flash-latest`); no Claude or Anthropic model was used
- **Target:** `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`,
  31,457,991,680 B, SHA-256
  `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`
- **Reference:** llama.cpp `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3`,
  existing `build/llama-capture-qwen35`, CPU one thread, F32 KV, no flash
  attention
- **Development duration:** approximately 60 minutes
- **Scope:** actual target layers `0,3,30,31,62,63` only. No complete 64-layer
  trunk, no public 27B registration, no MTP, no generation.

**Result: layer 0 executes correctly against the real 27B weights and passes
the stage-B local gates under the plan's authorized dynamic-range re-derivation.
Layer 3 full attention fails the mandatory stage-C Q/K-after-RoPE and block
absolute bounds. A concrete numerical blocker is identified: the pinned GGML
BF16 matmul converts F32 activations to BF16, while the validated FORTHBrain
BF16 contract keeps F32 activations and accumulates in binary64. Expansion to
the representative-layer acceptance gate is stopped; layers 30/31/62/63 are
archived as diagnostics only. The public 27B guard remains enabled and F03
remains unresolved.**

---

## 1. Repository and target identity

The working tree was clean at the expected starting commit before this
experiment. The focused suite recomputed the full target SHA-256 and size and
matched them exactly. The 0.8B regression Brain was also present with its
established SHA-256.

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
| Embedding / output | Q8_0 `[5120,248320]` / untied BF16 `[5120,248320]` |

No MTP tensor is executed or allocated.

## 2. Independent reference workload

Nine teacher-forced tokens:

```text
760 3841 13477 37550 33075 888 279 15217 5388
```

Positions `0..8`; the first eight are scored. The ninth exposes the **final
committed convolution history** through the pre-step `conv_states` capture. The
pinned runner used `LLAMA_CAP_STEP=1`, one token per decode, CPU one thread,
`n_ctx=512`, `n_batch=1`, `type_k=type_v=F32`, flash attention disabled.

References are the actual per-token `cb_eval` captures for:

- recurrent layers `0,30,62`;
- full-attention layers `3,31,63`;
- actual predecessor activations `model.input_embed`, `l_out-2`,
  `l_out-29`, `l_out-30`, `l_out-61`, `l_out-62`.

No token embedding is substituted at a later layer. Details and capture
fingerprints are in
[target-reference-capture-contract.md](target-reference-capture-contract.md).

## 3. Implementation

- Added `tests/qwen27b-block-009i2a.fs`, a bounded driver that opens the target
  through the opt-in 27B path and executes one selected block over the actual
  predecessor rows. It uses `q35-block-token` for full attention and
  `q35r-block-token` for recurrent layers, dumps all required local stages,
  and supports an explicit native override.
- Added `tests/qwen27b-kv-slot-009i2a.fs`, an exact K/V cache-slot byte probe.
- Added `tests/test_qwen27b_block_execution_009i2a.py`, which captures the
  reference, runs portable and native blocks, scores every stage against the
  predeclared 009I.1 gates, checks state/history/KV lifecycle and allocations,
  and preserves the stage-C failure.
- Added `tools/collect_results.py` (measured JSON archives) and
  `tools/archive_integrity.py` (pre-existing experiment byte check).

No new numerical kernel, optimized kernel, GPU path or model loader was added.
The existing capture tool needed no change.

## 4. Stage B — actual layer 0 recurrent block

Executed with actual Q8_0 `token_embd` rows and actual 27B weights.

| Quantity | Max abs | Relative | Cosine | Result |
|---|---:|---:|---:|---|
| Block output | 9.3842e-4 | 4.68e-5 | 0.99999995 | **pass** |
| Recurrent state | 1.1592e-3 | 5.23e-5 | 0.9999999969 | **pass** |
| Conv history | 1.2960e-3 | 2.21e-5 | 0.9999999985 | strict abs fails 1.30× |
| `attn_norm` | 3.8147e-6 | 7.59e-8 | 1.0 | pass |
| `linear_attn_qkv_mixed` | 1.2960e-3 | 2.21e-5 | 1.0 | pass |
| `z` | 1.0390e-3 | 4.34e-5 | 0.999999999 | pass |
| `beta_sigmoid` | 6.8963e-5 | 6.91e-5 | 1.0 | pass |
| `alpha` | 1.0688e-3 | 6.46e-5 | 0.999999999 | pass |
| `gate` | 1.0347e-4 | 1.35e-5 | 1.0 | pass |
| `conv_output_silu` | 3.5286e-4 | 1.10e-5 | 1.0 | pass |
| `q_conv_predelta` | 1.2118e-4 | 1.22e-4 | 0.999999999 | pass |
| `k_conv_predelta` | 7.1645e-5 | 7.74e-5 | 0.999999999 | pass |
| `v_conv_predelta` | 2.8038e-4 | 8.71e-6 | 1.0 | pass |
| `attn_output` | 4.1843e-5 | 1.71e-5 | 1.0 | pass |
| `final_output` | 5.2180e-5 | 2.08e-5 | 1.0 | pass |
| `linear_attn_out` | 5.4359e-4 | 3.34e-5 | 0.999999996 | pass |
| `attn_residual` | 5.4359e-4 | 3.33e-5 | 0.999999996 | pass |
| `attn_post_norm` | 5.7596e-4 | 2.69e-4 | 0.999999849 | pass |
| `ffn_up` | 2.1630e-3 | 5.20e-4 | 0.999997902 | strict abs fails 1.08× |
| `ffn_gate` | 2.3150e-3 | 1.07e-3 | 0.999998041 | strict abs/relative fail |
| `ffn_swiglu` | 1.2153e-3 | 3.59e-4 | 0.999999118 | pass |
| `ffn_out` | 1.3073e-3 | 2.29e-4 | 0.999998650 | pass |

Target layer-0 block RMS is `0.2886585`; 0.8B layer-0 reference RMS is
`0.04748874`, a ratio of `6.0785` (>2×). The plan explicitly authorizes
re-deriving the stage-B absolute bound from the observed dynamic range. With
the predeclared `×6.0785` rule all stage-B quantities pass. The strict unscaled
misses are recorded above and were not hidden by changing the gate.

## 5. Stage C — actual layer 3 full-attention block

Executed from actual `l_out-2` rows.

| Quantity | Max abs | Relative | Cosine | Result |
|---|---:|---:|---:|---|
| `attn_norm` | 7.6294e-6 | 8.48e-8 | 1.0 | pass |
| `Qcur_full` (BF16 QG projection) | 2.0857e-2 | 1.37e-3 | 0.999999744 | first meaningful divergence |
| `gate_reshaped` | 1.2353e-2 | 1.27e-3 | 0.999999770 | — |
| Q after RoPE | **1.1453e-2** | **1.10e-3** | 0.999999138 | **FAIL** |
| K after RoPE | **1.2153e-2** | **1.09e-3** | 0.999999020 | **FAIL** |
| V | 5.6262e-3 | 1.07e-3 | 0.999999084 | — |
| `attn_pregate` | **1.1133e-2** | 2.27e-3 | 0.999998715 | **FAIL** |
| `attn_gated` | 4.0325e-3 | 1.97e-3 | 0.999997534 | — |
| `attn_output` | 5.0212e-2 | 3.51e-3 | 0.999997722 | — |
| `attn_residual` | 5.0213e-2 | 9.78e-4 | 0.999999721 | — |
| `attn_post_norm` | 3.8109e-3 | 9.11e-4 | 0.999999063 | — |
| `ffn_up` | 7.2537e-3 | 2.83e-3 | 0.999990801 | — |
| `ffn_gate` | 7.0680e-3 | 2.84e-3 | 0.999991732 | — |
| `ffn_swiglu` | 2.4113e-2 | 4.10e-3 | 0.999993329 | — |
| **Block output** | **4.6188e-2** | 8.95e-4 | 0.999999620 | **FAIL absolute 23.1×; relative/cosine pass** |

There is no stage-C dynamic-range clause. The Q/K-after-RoPE gate is mandatory
and fails. The block output is relative-close but absolute-far.

### First divergence and concrete blocker

A controlled independent Python probe starts from the captured `attn_norm-3`
row and the real BF16 `blk.3.attn_q.weight`:

| Probe | Max abs vs pinned `Qcur_full-3` |
|---|---:|
| float64 dot with F32 activation (current FORTHBrain BF16 contract) | 1.68e-3 (first 64 rows) |
| float64 dot with activation rounded to BF16 (pinned GGML contract) | **2.38e-7** |

The FORTHBrain QG buffer matches the F32-activation float64 dot to `1.31e-7`
and differs from the pinned capture by `8.11e-3` at token 0 (up to `2.09e-2`
over the sequence). The cause is therefore demonstrated, not assumed: GGML's
BF16 matmul uses `vec_dot_type = GGML_TYPE_BF16` and rounds the F32 activation
to BF16; the validated FORTHBrain BF16 GEMV keeps F32 activations and
accumulates in binary64. Q8_0-weight layer 0 has no such difference. This is
the unresolved blocker.

## 6. Representative middle and late layers (diagnostic only)

| Layer | Kind | Block max abs | Relative | Cosine | Status |
|---:|---|---:|---:|---:|---|
| 30 | recurrent | 7.5939e-3 | 3.70e-5 | 0.999999853 | abs fails 3.80× |
| 31 | full attention | 1.8066e-2 | 8.82e-5 | 0.999999184 | abs fails 9.03× |
| 62 | recurrent | 1.0258e-2 | 5.98e-5 | 0.999999983 | abs fails 5.13× |
| 63 | full attention | 3.3621e-1 | 1.085e-3 | 0.999996941 | abs fails 168×; relative 1.09× |

Recurrent state/history at layers 30/62 remains very close (state
`8.63e-5`/`1.07e-6`; conv history `1.42e-3`/`7.63e-6` max abs, cosine
`≥0.999999995`). These layers are **not** accepted under gate D because stage C
failed first.

## 7. Portable versus native

Recurrent layers `0,30,62`:

- block outputs bit-identical;
- recurrent state and convolution history bit-identical;
- every recurrent intermediate bit-identical.

Full-attention layers `3,31,63`:

- Q, K and V post-RoPE buffers are bit-identical;
- cached attention output is numerically bounded, not bit-identical
  (max abs `1.11e-2`, `2.04e-1`, `6.06e-2` at layers 3/31/63; cosines
  `≥0.9999987`);
- block outputs are within `3.13e-3` absolute and cosine `≥0.9999991`.

Native DeltaNet reduced the measured 8-token DeltaNet section from `77.0 ms` to
`3.0 ms`. Native cached attention reduced `1.278 ms` to `0.103 ms`. Projections
and FFN dominate; native full-block wall time was not faster due to FFN noise.

## 8. Hybrid state, KV and lifecycle

- Recurrent lifecycle layers `0,30,62`: all 24 named checks pass — zero state,
  prefill commitment, reset/replay bit identity, capacity 5 (accept 5/reject 6),
  rollback, invalidation, duplicate/gapped positions, operation/hook changes,
  direct state modification.
- Full-attention lifecycle layers `3,31,63`: all 17 named checks pass — prefill,
  cache validity, reset/replay, capacity, rollback, equal/gapped positions,
  operation/hook invalidation.
- Exact KV slot bytes: for layers `3,31,63` and all eight tokens, every
  committed K and V slot is byte-identical to the block's post-RoPE K/V buffer
  (`24` K slots + `24` V slots, zero failures).
- Final committed recurrent convolution history is checked against the extra
  ninth reference token.

## 9. Allocation verification

Actual dimensions and measurements:

| Quantity | Measured |
|---|---:|
| `d_ff` | 17,408 |
| `conv_dim` | 10,240 |
| Q8 scratch | 18,496 B |
| recurrent scratch | 650,240 B |
| recurrent state (48 layers) | 156,893,184 B |
| conv history (48 layers) | 5,898,240 B |
| DeltaNet state (48 layers) | 150,994,944 B |
| full-attention scratch (cap 8) | 485,440 B |
| KV payload (cap 8) | 1,048,672 B |
| KV per position | 131,072 B |

All tested blocks operated within the checked allocations, used the shared Q8
scratch and per-layer state slices, and released cleanly with `VALID=1` and
`FINAL_DEPTH=0`. No out-of-bounds access was intentionally performed.

## 10. Measured performance

Eight scored tokens, CPU one worker; process wall time includes model mmap and
startup, so this is **not** token throughput.

| Run | Wall (s) | Block section total (s) |
|---|---:|---:|
| recurrent 0 portable | 5.38 | 5.19 |
| recurrent 0 native | 5.12 | 5.07 |
| recurrent 30 portable | 5.23 | — |
| recurrent 62 portable | 5.32 | — |
| full attention 3 portable | 5.53 | 5.39 |
| full attention 3 native | 5.50 | 5.59 |
| full attention 31 portable | 5.64 | — |
| full attention 63 portable | 5.66 | — |

Representative sections for full layer 3: projections `2.02 s`, FFN `3.37 s`,
attention `1.278 ms` (portable) / `0.103 ms` (native), RoPE `80 µs`, KV write
`13 µs`. These are bounded block observations, not extrapolations to complete
model throughput.

## 11. Regression and archive integrity

| Suite | Tests | Outcome |
|---|---:|---|
| New 009I.2A focused suite | 8 | pass (265.957 s) |
| Existing recurrent/full-attention/SSM/009I.1 suites | 40 | pass (131.627 s) |
| Broad discovery | **192** | **pass (1,064.673 s)** |
| Pre-existing experiment archives | 694 files | **byte-identical, zero mismatches** |

The baseline was `184/184`; the eight new tests bring it to `192/192`. No
historical tolerance was relaxed. The combined archive digest is
`8df63a0bf6083ce44c2bfb7384a72584d8fa6a6b02f2e1705144a6d92c4105d5`.

## 12. Remaining blockers and limits

1. **BF16 activation-contract blocker.** Pinned GGML's BF16 matmul rounds F32
   activations to BF16; FORTHBrain's validated BF16 GEMV does not. This is
   observable in actual layer 3 and later full-attention blocks and fails the
   mandatory stage-C Q/K bound.
2. **Stage C not accepted.** No claim of full-attention numerical parity at
   target dimensions.
3. **Gate D not accepted.** Representative layers are diagnostics only.
4. **No complete 27B trunk execution**, vocabulary/logit parity after the trunk,
   incremental model replay, generation, MTP, vision, GPU, public registration
   or 262,144-context validation.
5. **F03 remains unresolved** and is not reinterpreted by this experiment.
6. Performance numbers are bounded single-block observations on one machine and
   do not establish complete-model throughput.

## 13. Deliverables

| File | Contents |
|---|---|
| `REPORT.md` | This report |
| `environment.json` | Identity, platform, workload, scope |
| `target-reference-capture-contract.md` | Exact capture contract and fingerprints |
| `recurrent-block-results.json` | Layer 0 stage-B measurements and classifications |
| `full-attention-block-results.json` | Layer 3 stage-C measurements and blocker |
| `representative-layer-results.json` | Diagnostic 30/31/62/63 measurements |
| `native-portable-comparison-results.json` | Bit-exact recurrent and bounded attention agreement |
| `hybrid-state-results.json` | State, history and KV slot evidence |
| `allocation-validation-results.json` | Actual dimensions/allocations |
| `performance-observations.json` | Measured block costs |
| `numerical-gate-disposition.md` | Bound-by-bound acceptance disposition |
| `regression-results.json` | Focused, broad and archive-integrity outcomes |
| `investigation-log.md` | Chronology, failed attempts, corrections |
| `next-experiment.md` | Scoped follow-up decision |
| `tools/collect_results.py` | Result archive collection |
| `tools/archive_integrity.py` | Pre-existing archive byte check |

Focused test and tools live in the repository:
`tests/test_qwen27b_block_execution_009i2a.py`,
`tests/qwen27b-block-009i2a.fs`, `tests/qwen27b-kv-slot-009i2a.fs`.

## 14. Reproduction

```sh
# focused actual-block suite (captures reference, runs portable/native, scores gates)
python3 -m unittest -v tests.test_qwen27b_block_execution_009i2a

# result archives
python3 experiments/009i2a-qwen27b-block-execution/tools/collect_results.py

# historical archive integrity
python3 experiments/009i2a-qwen27b-block-execution/tools/archive_integrity.py

# broad regression
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

Large captures and block outputs remain under ignored `build/009i2a/`. No
model weights or generated binaries are committed.

## 15. Completion statement

Actual target layer 0 executes correctly with real 27B weights within its
stage-B local criteria under the plan's authorized dynamic-range rule. Actual
target layer 3 exposes a concrete, independently demonstrated BF16
activation-contract divergence and fails the mandatory stage-C gate. The
experiment stops there. Representative layers were measured but are not claimed
as accepted. The public 27B guard remains enabled, the historical 0.8B
tolerances and archives are unchanged, F03 remains unresolved, and no complete
27B model, MTP, generation, GPU, training or public support claim is made.
