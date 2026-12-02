# Independent Reference Methodology

Three independent references are used. None of them is linked into FORTHBrain.

## R1 — pinned llama.cpp execution capture (execution-matched)

`reference/llama-capture-qwen35.c` (built as `build/llama-capture-qwen35` against the
unmodified pinned `libllama`/`libggml`) uses the public `cb_eval` callback to dump
F32 tensors of the requested qwen35 blocks: `attn_norm`, `Qcur_full`,
`Qcur_normed`, `Qcur`, `Kcur_normed`, `Kcur` (post-RoPE), `Vcur`, `gate_reshaped`,
`attn_pregate`, `gate_sigmoid`, `attn_gated`, `attn_output`, `attn_residual`,
`attn_post_norm`, `ffn_up`, `ffn_gate`, `ffn_swiglu`, `ffn_out`, `l_out`, plus the
hidden state entering the block (`l_out-<il-1>`).

Configuration is deliberately conservative and identical to FORTHBrain's execution
modes: CPU only, one thread, no flash attention, `type_k = type_v = F32`,
`n_batch = n_ubatch = n_tokens`. The GGUF is never modified.

`LLAMA_CAP_POSITIONS=...` supplies explicit absolute positions for gapped-position
validation.

## R2 — pinned GGML execution-matched Q8_0 GEMV

`reference/ggml-q8-gemv.c` (built as `build/libggml_q8_gemv_driver.dylib`) creates a
real GGML graph `ggml_mul_mat(Q8_0 weight, F32 activation)` and computes it with
`ggml_graph_compute`, single-threaded. This isolates the exact quantization and
integer-dot semantics GGML applies inside llama.cpp. It agrees with the captured
`Vcur` to 4.8e-7 and with the pure-integer model to 1.7e-7.

## R3 — pure-Python GGUF inspection and arithmetic

`tests/gguf_ref.py` parses the GGUF independently of the Forth parser for metadata,
tensor shapes/types/offsets and the model inventory. Python/numpy is also used for
layout verification (Q/gate interleave, per-head RMSNorm, RoPE, causal GQA).

## Tolerances (fixed before evaluation)

| Comparison | Absolute | Relative to reference max |
|---|---|---|
| Block output | 2e-3 | 1e-3 |
| Intermediates | 1e-2 | 5e-3 |
| RoPE Q/K | 1e-2 | 1e-4 |

Rationale, not post-hoc tuning:

- Q8_0 weights quantize the *activation* to 8-bit blocks. A ~1e-6 upstream difference
  in an RMSNorm can flip one `round(x/d)` at a block boundary; that single-quantum
  change propagates to ~1e-3 in a projection. This is inherent to the reference's own
  quantization, not a FORTHBrain error.
- The f16-only layer (23) is a control: it agrees to 9.5e-7, showing that the
  pipeline, layouts and RoPE are exact and that the larger differences on Q8_0
  layers are quantization-boundary effects.
- No comparison uses a looser bound for any individual case.

## Reproduction

```sh
clang -O2 -arch arm64 -Ibuild/pinned-ggml-source/include \
      -Ibuild/pinned-ggml-source/ggml/include reference/llama-capture-qwen35.c \
      -Lbuild/pinned-llama-build/bin -lllama -lggml -lggml-base \
      -Wl,-rpath,"$PWD/build/pinned-llama-build/bin" -o build/llama-capture-qwen35
clang -O2 -arch arm64 -dynamiclib -Ibuild/pinned-ggml-source/ggml/include \
      reference/ggml-q8-gemv.c -Lbuild/pinned-llama-build/bin -lggml-cpu -lggml-base \
      -Wl,-rpath,"$PWD/build/pinned-llama-build/bin" -o build/libggml_q8_gemv_driver.dylib
clang -O2 -arch arm64 -Ibuild/pinned-ggml-source/ggml/include reference/f16q8-check.c \
      -Lbuild/pinned-llama-build/bin -lggml-base \
      -Wl,-rpath,"$PWD/build/pinned-llama-build/bin" -o build/f16q8-check
python3 -m unittest -v tests.test_qwen_full_attention_009e
```
