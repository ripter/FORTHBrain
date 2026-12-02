# Text-Only Rotary Position Contract (qwen35)

## Metadata

```text
qwen35.rope.dimension_count  = 64
qwen35.rope.freq_base        = 1e7
qwen35.rope.dimension_sections = [11, 11, 10, 0]
```

llama.cpp selects `GGML_ROPE_TYPE_IMROPE` for `LLM_ARCH_QWEN35` (interleaved
M-RoPE, NEOX ordering). For a text-only prompt every M-RoPE axis carries the same
position, so the interleaving collapses to standard NEOX RoPE over the first 64
dimensions:

```text
theta_i = pos * freq_base^(-2i/64)          i = 0..31
v[i]        = v[i]*cos(theta_i) - v[i+32]*sin(theta_i)
v[i+32]     = v[i]*sin(theta_i) + v[i+32]*cos(theta_i)
```

Dimensions 64..255 of each head are untouched. The rotation is applied to Q of all
8 heads and K of both KV heads, before the K/V cache write.

## Verified

- Position 0 (identity rotation) matches the pinned capture exactly.
- Uniform offsets 0..22 and 100..122 match the pinned capture; the per-token
  intermediates `Qcur`/`Kcur` at offset 100 agree to 1.7e-6.
- Gapped absolute positions `0,1,2,5,9,20,21,40,100..114` agree to 1.2e-5 on Q and
  7.1e-6 on K, and the complete block output agrees to 3.2e-4.
- Dimensions ≥ 64 are bit-identical to the pre-RoPE values (no write).
- Head ordering is the GGML head-major layout: `[head][dimension]` contiguous.

## Text-only assumption

Because attention depends on relative positions, a uniform shift of all positions
leaves a full block's output unchanged; the validation therefore also compares the
rotated Q/K intermediates, not only the block output. Vision position ids (separate
t/y/x axes) are out of scope and not implemented. The 27B target uses the same
section layout and frequency base; that is verified from its metadata (Experiment
009C) but not executed here.
