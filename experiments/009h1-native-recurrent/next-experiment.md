# Next Experiment — 009I: Qwen3.8-27B Hybrid Execution with Native SSM

## Goal

Execute the validated Qwen3.8-27B text trunk on Apple M3 Max CPU using the modular
Q8_0/BF16/native-SSM backends, and validate the real `3:1` Gated DeltaNet head
mapping against a bounded pinned `llama.cpp` capture.

## Scope

1. Repair `q35r-b-q8-len` scratch sizing (`max(d_model, conv_dim, d_ff)`) and add
   the 27B `Q8_0` token-embedding row lookup and `65 - 1 = 64` trunk-layer slice.
2. Run bounded `blk.0` and complete-trunk 27B execution with the native
   `ssm.delta.f32` / `ssm.conv.f32` candidates from 009H.1; compare state,
   convolution history, per-layer outputs and greedy tokens to pinned `fe14cad5`.
3. Verify the real `n_v=48, n_k=16` grouped mapping (not only the 009H.1 synthetic
   `48x16x128` case) on captured or bounded actual 27B data.
4. Measure whether the single-threaded SSM kernel becomes the 27B bottleneck
   (`48` linear layers x `48` heads x `128x128`); if so, evaluate a head-partitioned
   worker-pool variant while preserving the exact numerical contract and state
   ownership.
5. Expose the selectable GGML-matched RMSNorm path in the CLI and repeat the
   full 19-position forensic trace for both rounding modes.

## Out of Scope

MTP/speculative decoding (`blk.64`), vision, tool execution, GPU/Metal, Brainware,
training, API server, broad autotuning, and new architectures.

## Acceptance

- Unchanged 009G.2 bounds on bounded 27B blocks and the complete trunk.
- Bit-identical prefill vs sequential step, reset/replay, and 1w vs 4w where the
  same numerical implementations are selected.
- All historical experiment archives byte-identical; full unittest discovery green.
