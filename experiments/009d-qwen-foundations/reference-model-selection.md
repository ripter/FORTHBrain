# Intermediate Qwen Reference Model Selection

## Recommendation

Proposed intermediate Brain (not downloaded):

```text
repository: unsloth/Qwen3.5-0.8B-GGUF
revision:   6ab461498e2023f6e3c1baea90a8f0fe38ab64d0
file:       Qwen3.5-0.8B-UD-Q8_K_XL.gguf
size:       1,186,443,520 bytes
sha256:     167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805
license:    Apache-2.0
architecture: qwen35
```

Source metadata: the Hugging Face model API declares `gguf.architecture=qwen35` and
Apache-2.0. The Unsloth repository is the same conversion family as the target
27B Unsloth model. The target file is a dynamic Q8_K_XL mix; the proposed 0.8B
UD-Q8_K_XL is the closest available quantization family for exercising the same
Q8_0/BF16/F32 mix. A plain Q8_0 file (811,843,840 bytes, sha256
`0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c`) is a
fallback if the dynamic file's actual tensor inventory is less useful.

No download was performed. Authorization is required before downloading the
1.19 GB file. Do not download the mmproj/vision projectors for this text work.

## Why it is useful

The published Qwen3.5-0.8B geometry is qwen35 hybrid, not a conventional dense
Qwen: 24 layers, `full_attention_interval=4` (6 KV/full-attention layers), 2 KV
heads, head dimension 256. It therefore exercises:

- qwen35 metadata and tensor naming;
- both full-attention and gated delta-net linear-attention layers;
- the qwen35 tokenizer family;
- hybrid persistent state;
- the same Qwen architecture package that will be extended for 27B.

This is materially better than a conventional Qwen2/Qwen2.5 intermediate model,
which would validate no qwen35-specific tensor or state behavior.

## Caveats

- The 0.8B model publishes a different chat template from the 27B target; template
  selection must remain per-GGUF, not per-architecture.
- The 0.8B model is listed as image-text-to-text; the text path is the relevant
  path. Vision remains out of scope.
- Exact tensor types and tensor inventory of the proposed file must be inspected
  locally after authorized download. Do not assume UD-Q8_K_XL contents from the
  target model.
