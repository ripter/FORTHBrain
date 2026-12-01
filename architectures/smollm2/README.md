# SmolLM2 / Llama architecture package

The first supported architecture package. It adapts the existing verified dense
Llama transformer, KV cache, and activation probe to the Experiment 009C
architecture contract. It does not duplicate numerical kernels or rewrite the
transformer.

Registered through `architectures/catalog.txt` for GGUF
`general.architecture=llama` with `tokenizer.ggml.pre=smollm`.
