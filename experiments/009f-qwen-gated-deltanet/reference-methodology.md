# Independent Reference Methodology

## R1 — pinned llama.cpp per-token capture (execution-matched)

`reference/llama-capture-qwen35.c` was extended with `LLAMA_CAP_STEP=1`: the same
pinned `libllama` decodes the 23 tokens one at a time in one context and writes each
step's tensors to `<out>/t<k>/`. For a recurrent layer this exposes
`attn_norm`, `linear_attn_qkv_mixed`, `z`, `beta`, `beta_sigmoid`, `alpha`,
`a_softplus`, `gate`, `conv_states`, `conv_input`, `conv_output_raw`,
`conv_output_silu`, `q_conv`, `k_conv`, `v_conv`, `q_conv_predelta`,
`k_conv_predelta`, `v_conv_predelta`, `attn_output`, `new_state`, `final_output`,
`linear_attn_out`, `attn_residual`, `attn_post_norm`, `ffn_*`, `l_out`, and the
hidden state entering the layer.

A batch-mode capture (23 tokens in one graph) shows that the pinned batch and
per-token paths are **bit-identical** for this model (output and final state), so
step captures are a valid reference for a sequential implementation.

## R2 — independent Python implementation (`tests/qwen35_recurrent_ref.py`)

Two variants, independently written from the contract:

- **execution-matched**: dequantized weights with the activation quantized to Q8_0
  blocks before each Q8_0 matvec, float64 arithmetic.
- **mathematical**: dequantized weights, no activation quantization, float64.

The execution-matched variant agrees with the capture at 5e-4 absolute (≈1e-3 of the
signal) over 23 tokens, dominated by activation-quantization boundary flips. The
mathematical variant is retained as a distinct higher-precision reference and is
*not* expected to be bit-identical.

Neither is used by FORTHBrain.

## Tolerances (fixed before measuring the Forth implementation)

| Comparison | Absolute | Relative to reference max |
|---|---|---|
| Block output | 2e-3 | 1e-3 |
| Recurrent state | 5e-3 | 1e-3 |
| Convolution history | 1e-3 | 1e-3 |
| Q8_0 intermediates | 1e-2 | 5e-3 |
| F32 elementwise (norm, beta, alpha, gate) | 1e-4 | 1e-5 |

Rationale: 8-bit activation quantization is part of the reference's own execution.
A ~1e-7 difference in an RMSNorm can flip one `round(x/d)` at a block boundary; the
recurrent state then integrates those flips. The tighter elementwise bounds apply to
tensors that never pass through a quantized matvec.

## Measured (Forth vs R1)

| Layer | block output abs | relative | state abs | conv history abs |
|---|---|---|---|---|
| 0 | 1.6e-4 | 2.6e-4 | 6.0e-7 | 2.9e-6 |
| 1 | 1.2e-7 | 1.3e-7 | 3.6e-7 | 4.8e-6 |
| 2 | 1.8e-7 | 1.3e-7 | 4.8e-7 | 3.8e-6 |
| 4 | 1.8e-7 | 1.9e-7 | 4.8e-6 | 1.5e-5 |
| 17 | 6.0e-6 | 2.2e-6 | 8.3e-7 | 5.7e-6 |
| 22 | 9.0e-6 | 1.6e-6 | 7.2e-7 | 5.7e-6 |

Layer 0 is the largest because its FFN gate/up/down mix Q8_0 and F16 and its qkv
projection is Q8_0; the later layers are nearly exact.

## Reproduction

```sh
clang -O2 -arch arm64 -Ibuild/pinned-ggml-source/include \
      -Ibuild/pinned-ggml-source/ggml/include reference/llama-capture-qwen35.c \
      -Lbuild/pinned-llama-build/bin -lllama -lggml -lggml-base \
      -Wl,-rpath,"$PWD/build/pinned-llama-build/bin" -o build/llama-capture-qwen35
python3 -m unittest -v tests.test_qwen_recurrent_009f
```
