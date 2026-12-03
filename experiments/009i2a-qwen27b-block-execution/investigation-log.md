# Investigation log — 009I.2A

## 1. Repository and baseline

- Read `AGENTS.md`; no Claude/Anthropic model or delegated agent was used.
- Verified HEAD `2cd8a95129cc1572ef70e5cd183f3d3d285c8c9e` and a clean working
  tree before modification.
- Re-read the 009I.1 numerical-acceptance plan, target profile, compatibility
  contract, recurrent mapping validation, allocation evidence and
  next-experiment milestone.
- Target size and SHA-256 were re-checked by the focused suite against
  `31,457,991,680` bytes and
  `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377`.

## 2. First bounded capture and layer-0 probe

- Used the existing pinned `build/llama-capture-qwen35` in `LLAMA_CAP_STEP=1`
  mode; no capture-tool change was required.
- First probe: three tokens `[760,3841,13477]`, layer 0 only. The Forth driver
  ran in 1.97 s and matched the pinned `l_out-0` to `9.38e-4` max abs,
  `4.68e-5` relative, cosine `0.99999995`.
- This established that the Q8_0 embedding, Q8_0 recurrent projections,
  convolution, DeltaNet and SwiGLU FFN paths work at actual 27B dimensions
  before the larger capture.

## 3. Final reference workload

Captured nine tokens `[760,3841,13477,37550,33075,888,279,15217,5388]` at
positions `0..8`, layers `0,3,30,31,62,63`, CPU one thread, F32 K/V, flash
attention disabled. The ninth token is only a history probe.

Raw capture size was 194 MB in ignored `build/009i2a/cap9`; the capture completed
with `DECODE_RC=0 CAPTURED_TOTAL=1755` in about 25 s.

## 4. Forth block driver

Added `tests/qwen27b-block-009i2a.fs`:

- opens the target through the opt-in `q35m` profile path;
- selects `q35-alloc` for full-attention layers and `q35r-alloc` for recurrent
  layers;
- accepts actual predecessor buffers, explicit `FB_POS0`, optional per-token
  dumps and `FB_NATIVE`;
- dumps the recurrent intermediates, per-layer state/history slices, full
  attention Q/gate/norm/RoPE/attention/FFN stages and block output;
- asserts `VALID=1`, `FINAL_DEPTH=0` and releases state.

Portable runs of the six selected layers took 5.23–5.66 s each for eight tokens.
Native runs took 5.12–5.67 s.

## 5. Stage B result

Layer 0 passed the block-output, state, conv-relative, cosine and all
dynamic-range-scaled absolute gates. Two strict unscaled results were recorded
rather than hidden:

- conv history `1.2960e-3` > `1e-3`;
- `ffn_gate` `2.3150e-3` / `1.07e-3` > `2e-3` / `1e-3`.

The target/0.8B activation RMS ratio is `6.0785`, so the plan's explicit
stage-B dynamic-range clause applies. Under the predeclared re-derivation
(`×6.0785` absolute) layer 0 passes. No bound was altered after the fact.

## 6. Stage C result and first divergence

Layer 3 was executed from actual `l_out-2`. The block output was close in
relative terms (`8.95e-4`, cosine `0.99999962`) but failed the fixed absolute
bound (`4.62e-2` vs `2e-3`). The mandatory Q/K-after-RoPE gate also failed
(`1.15e-2` / `1.22e-2` vs `1e-3`), as did the attention pre-gate
(`1.11e-2` vs `2e-3`).

Investigation of the earliest meaningful divergence:

1. `attn_norm-3` matches to `7.6e-6`; the block input is not the problem.
2. The joint Q/gate projection `Qcur_full-3` differs by `2.09e-2` max over the
   sequence, already before Q/K normalization or RoPE.
3. Independent Python probe using the real BF16 `blk.3.attn_q.weight`:
   - float64 dot with the captured F32 activation gives `1.68e-3` max vs the
     pinned QG capture;
   - rounding the activation to BF16 first gives `2.38e-7` max vs pinned;
   - the FORTH QG buffer agrees with the F32-activation float64 dot to
     `1.31e-7`, and differs from pinned by `8.11e-3` at token 0.
4. Therefore the reference uses GGML's BF16 activation conversion
   (`vec_dot_type=GGML_TYPE_BF16`), while the validated FORTHBrain BF16
   contract keeps F32 activation and accumulates in binary64. This is a
   specific operation-contract difference, not an unsupported “quantization”
   attribution. It is the concrete blocker.

No bound was relaxed. Stage D/E were not accepted.

## 7. Representative layers (diagnostic)

Layers 30, 31, 62 and 63 were executed from actual predecessor activations to
measure error growth after the first boundary. Relative errors remained
`3.7e-5..1.09e-3` and cosines `0.9999969..0.99999998`, but absolute block
errors grew from `7.59e-3` (layer 30) to `3.36e-1` (layer 63). These are
archived as diagnostics only because the stage-C gate failed.

## 8. Native versus portable

- Recurrent layers 0, 30, 62: block outputs, recurrent state and convolution
  history are **bit-identical** between portable and native on identical
  buffers; all recurrent intermediates are bit-identical.
- Full-attention layers 3, 31, 63: Q, K and V post-RoPE buffers are
  bit-identical; the cached-attention output differs numerically
  (`1.1e-2`, `2.0e-1`, `6.1e-2` max abs at layers 3/31/63) but remains within
  cosine `0.9999`.
- Native DeltaNet reduced the measured 8-token DeltaNet section from `77.0 ms`
  to `3.0 ms`; native cached attention reduced `1.278 ms` to `0.103 ms`.

## 9. State and allocation lifecycle

- Existing recurrent lifecycle driver passed all 24 named checks on layers
  0, 30 and 62: zero state, prefill commitment, reset/replay bit identity,
  capacity 5 (accept 5, reject 6), rollback, invalidation, duplicate/gapped
  positions, operation/hook changes, direct state modification.
- Existing KV lifecycle driver passed all 17 named checks on layers 3, 31 and
  63: prefill, cache validity, reset/replay, capacity, rollback,
  equal/gapped positions, operation/hook invalidation.
- Actual allocations matched 009I.1: `d_ff=17408`, `conv_dim=10240`,
  recurrent scratch `650,240 B`, recurrent state `156,893,184 B`, full-attention
  scratch `485,440 B` at capacity 8, KV `1,048,672 B` at capacity 8, Q8
  scratch `18,496 B`. All allocations released with `FINAL_DEPTH=0`.

## 10. Failed or abandoned attempts (preserved)

- An early attempt to dump the entire full-attention K/V cache through
  `q35-kv-k-ptr`/`q35-kv-v-ptr` segfaulted after the first token in three
  variants. The cache pointer itself was verified valid in an isolated probe
  (`DIM=1024`, non-null K/V pointers). The experiment does **not** rely on a
  cache-dump path: K/V slot bytes are checked against the block's post-RoPE
  buffers and through the existing lifecycle/replay probes. No intentional
  out-of-bounds access was performed.
- The first native run under the suite failed because `XDG_CACHE_HOME` pointed
  at an empty experiment-local cache; rebuilding there could not find the
  pinned native SSM library. Reusing the established
  `build/gforth-cache-009` fixed it.
- Initial metric collection used `Kcur-<layer>` instead of
  `Kcur-<layer>_post`, which made K look catastrophically wrong. The pinned
  capture deliberately exposes both pre- and post-rope K; the corrected
  comparison uses `_post`, and the earlier mistake is not used as evidence.

## 11. Scope and integrity

- No complete 64-layer trunk, MTP, vision, GPU, API server, Brainware,
  training, public 27B registration or new optimized kernel was added.
- Large captures and compiled artifacts stay under ignored `build/`.
- Pre-existing experiment archives are byte-identical to the starting commit
  (`694` files checked, zero mismatches); see `archive-integrity.json`.
- F03 remains unresolved and is not reinterpreted.
