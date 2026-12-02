# Reference 0.8B vs Target 27B qwen35

Both are Unsloth `UD-Q8_K_XL` conversions of Qwen3.5 `qwen35` models. The smaller
Brain exists to validate the block contract and the portable numerics; it is **not**
a substitute for executing the 27B.

| Property | Qwen3.5-0.8B (executed) | Qwen3.8-27B (metadata only) |
|---|---|---|
| file | `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` | `Qwen3.8-27B-UD-Q8_K_XL.gguf` |
| bytes | 1,186,443,520 | 31,457,991,680 |
| sha256 | `167183ae…662805` | `af36ecb6…d990377` |
| trunk blocks | 24 | 64 |
| MTP/NextN block | none | block 64 |
| full-attention layers | 3,7,11,15,19,23 (6) | 3,7,…,63 (16) + MTP 64 |
| linear-attention layers | 18 | 48 |
| d_model | 1024 | 5120 |
| d_ff | 3584 | 17408 |
| heads / KV heads | 8 / 2 | 24 / 4 |
| head_dim | 256 | 256 |
| rope dims / base | 64 / 1e7 | 64 / 1e7 |
| rope sections | [11,11,10,0] | [11,11,10,0] |
| RMS eps | 1e-6 | 1e-6 |
| SSM conv / state / groups / rank / inner | 4 / 128 / 16 / 16 / 2048 | 4 / 128 / 16 / 48 / 6144 |
| attn_q / attn_k | F16 or Q8_0 (mixed) | BF16 |
| attn_v | Q8_0 | BF16 |
| attn_output | Q8_0 | Q8_0 |
| ffn_* | F16 or Q8_0 (mixed) | Q8_0 |
| output.weight | absent (tied F16 embeddings) | BF16 [5120,248320] |
| tokenizer | `qwen35`, 248320 tokens | `qwen35`, 248320 tokens |
| chat template | different (smaller) | target template in 009C/009D |

## What the 0.8B exercises

- the complete conventional full-attention block: Q+gate interleave, per-head Q/K
  RMSNorm, text-only NEOpE, causal GQA 8/2, sigmoid attention gate, dense SwiGLU FFN,
  both F16 and Q8_0 weight paths, Q8_0 activation quantization;
- qwen35 metadata validation, hybrid layer schedule, tokenizer family and the
  `qwen35` architecture identifier;
- the persistent full-attention KV state and the arch contract surface.

## What it does not exercise

- the 27B's BF16 full-attention weights (`src/bf16.fs` covers BF16 GEMV from 009D,
  but the block was not run on a BF16 projection here);
- the shared `d_model=5120` / `d_ff=17408` shapes and 24/4 head mapping;
- the MTP/NextN block, the 27B chat template, `output.weight`, and any recurrent
  layer;
- context lengths beyond 23 positions.

Tensor types in the two files are **not** identical, exactly as the assignment
warned: the 0.8B mixes F16 and Q8_0 for Q/K/FFN (and ties embeddings), while the 27B
uses BF16 for Q/K/V and Q8_0 for the rest.
