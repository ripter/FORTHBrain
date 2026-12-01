# Architecture Dependency Map (Experiment 009C)

## Before 009C

```text
forthbrain.fs
  -> src/generate-cached.fs
       -> src/generate.fs
            -> src/model-forward.fs
                 -> src/transformer-block.fs -> brain/quantize/nn-ops
                 -> src/model-portable.fs / model-native.fs
       -> src/kv-cache.fs
            -> src/model-forward.fs (Llama-specific)
  -> src/act-probe.fs -> src/kv-cache.fs (Llama-specific)
  -> src/backends.fs
```

All model-specific files were loaded when the public engine loaded, regardless
of the GGUF architecture.

## After 009C

```text
forthbrain.fs
  -> src/architectures.fs       registry + architecture contract (no model math)
  -> src/act-contract.fs        no-op activation cleanup stubs
  -> src/generate-cached.fs
       -> src/generation-common.fs
       -> src/architectures.fs
       -> src/tokenizer.fs      current SmolLM2 reference tokenizer (see limits)
       -> src/sampler.fs
       -> src/generate.fs       uncached generation via architecture contract
  -> src/backends.fs

architectures/smollm2/arch.fs   loaded only when arch-select sees llama
  -> src/model-forward.fs
  -> src/kv-cache.fs
  -> src/act-probe.fs
       -> src/act-contract.fs
```

The generic cached/uncached generation paths now call architecture contract words
(`arch-alloc`, `arch-prefill`, `arch-step`, `arch-forward-last`,
`arch-context-*`). They do not call `model-*`, `kv-*`, or `tb-*` directly.

## Generic versus architecture-specific

| Generic | SmolLM2/Llama package |
|---|---|
| GGUF parsing and mapped tensor access (`brain.fs`, `gguf.fs`) | Llama metadata names and tensor inventory (`model-forward.fs`) |
| Generation loop, stop/EOG handling, streaming, sampling | Dense pre-norm transformer block (`transformer-block.fs`) |
| Tokenizer/chat transport (currently SmolLM2 reference) | KV-cache layout and GQA cached attention (`kv-cache.fs`) |
| Architecture registry, selection, contract dispatch | SwiGLU activation probe (`act-probe.fs`) |
| Numerical operation contracts and backend registry | Llama Q/K/V/O and FFN tensor binding |
| `max-tokens`, stop reason, callbacks | Architecture-specific execution state |

## Selective loading evidence

- Before selection, `s" model-alloc"` is absent and `s" fixture-arch-loaded"` is
  absent.
- After opening SmolLM2 and selecting its package, `model-alloc` is present while
  the fixture package remains unexecuted.
- Opening the real `qwen35` model rejects selection before `model-alloc` appears
  and leaves `arch-selected?` false.

## Remaining coupling

- `src/tokenizer.fs` still contains the SmolLM2 GPT-2/smollm tokenizer and the
  SmolLM2 chat formatter. It is loaded by the engine for the reference model.
- `src/generate.fs` and `src/generate-cached.fs` still expose SmolLM2-named
  convenience wrappers (`generate-chat*`), which use the current tokenizer's
  verified SmolLM2 template. These are compatibility conveniences, not
  architecture dispatch.
- `src/act-probe.fs` remains SmolLM2-specific and is loaded by the SmolLM2
  package, not by the generic engine.
