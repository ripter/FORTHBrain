# Next Experiment — Experiment 009I: Qwen3.8-27B Hybrid Execution and CLI Integration

## Goal

Enable validated text-trunk inference and interactive CLI generation on the target `Qwen3.8-27B-UD-Q8_K_XL.gguf` Brain (`64` hybrid trunk layers, `d_model = 5120`, `d_ff = 17408`, `Q8_0` token embedding, untied `BF16` vocabulary projection, `3:1` Gated DeltaNet head expansion, and exact `qwen38-27b` chat serializer) on Apple M3 Max CPU, reusing the modular `Q8_0` and `BF16` native backends established in Experiment 009H.

## Scope

1. Repair `q35r-b-q8-len` scratch sizing in `src/qwen35-recurrent.fs` (`max(d_model, conv_dim, d_ff)`).
2. Verify `3:1` Gated DeltaNet key-to-value head indexing (`n_v = 48, n_k = 16`: grouped vs strided) against pinned `llama.cpp` `fe14cad5` source and a bounded `blk.0` capture.
3. Add `Q8_0` embedding row lookup (`dequant-q8_0-row`) and `qwen35.nextn_predict_layers` trunk-layer slicing (`65 - 1 = 64` trunk blocks; ignore `blk.64` MTP) in `src/qwen35` modules.
4. Optional reusable `ssm.deltanet.f32` native ARM64 NEON candidate in `backends/apple-arm64/` to eliminate the `~512 ms/tok` scalar Forth recurrent state bottleneck on 27B (`2,304` `[128x128]` heads/token).
5. Validate bounded 27B block and complete-trunk execution + greedy generation against pinned `llama.cpp`, register `qwen38-27b` in `architectures/catalog.txt`, and demonstrate interactive CLI usage without regressing `SmolLM2` or `Qwen3.5-0.8B`.

## Out of Scope

MTP speculative decoding (`blk.64`), vision (`Qwen3.8-27B-mmproj-BF16.gguf`), tool-call execution, GPU/Metal, Brainware, and API servers.
