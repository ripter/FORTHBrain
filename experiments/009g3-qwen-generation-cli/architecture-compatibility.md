# Architecture Compatibility — Experiment 009G.3

## Catalog registration

`architectures/catalog.txt` now contains exactly one Qwen entry:

```text
qwen35-0.8b|qwen35|architectures/qwen35/arch.fs|qwen35-arch-loaded|qwen35|qwen35-0.8b|hybrid,gated-deltanet,kv-cache,swiglu,activation
```

Selection is still metadata-driven: `arch-select` matches
`general.architecture` (`qwen35`) and the tokenizer pre-tokenizer (`qwen35`).
Registration is configuration-scoped, not a claim of general Qwen35 support.

## Supported and unsupported configurations

The package guard in `architectures/qwen35/arch.fs` requires:

```text
block_count 24, embedding_length 1024, feed_forward_length 3584,
head_count 8, head_count_kv 2, full_attention_interval 4
```

and `q35m-init` additionally validates the tensors, vocabulary, SSM metadata, and
tokenizer. Qwen3.8-27B (64 trunk + MTP metadata, Q8_0 embedding, BF16 untied
output) fails closed before allocation with:

```text
qwen35: unsupported configuration; only the validated Qwen3.5-0.8B text trunk
(24 layers, width 1024, vocab 248320) is registered
```

A failed package validation also clears `arch-selected?`, so an unsupported model
cannot leave itself selected. The 27B file was opened read-only for this check and
never executed.

## Selective loading (observed)

`tests/selective-load-009g3.fs` opens each Brain through `forthbrain.fs` and checks
which implementation words exist in the process:

| Probe | SmolLM2 | Qwen3.5-0.8B |
|---|---|---|
| `arch-selected-id` | `smollm2` | `qwen35-0.8b` |
| `q35m-step` (Qwen model code) | absent | present |
| `model-alloc` (Llama model code) | present | absent |
| `qwen35-arch-loaded` | absent | present |
| `smollm2-arch-loaded` | present | absent |
| `tok-encode-raw-span-qwen35` | absent | present |
| `chat-qwen08b-build` (not selected yet) | absent | absent |

`src/tokenizer.fs` always defines the SmolLM2 pre-tokenizer; the Qwen
pre-tokenizer is loaded only when `tokenizer.ggml.pre=qwen35`. The Qwen chat
serializer is loaded only when its exact template matches.

A packaging defect was found and fixed while wiring the registered path:
`src/qwen35-block.fs` required `brain.fs` unconditionally. Because the package is
loaded through an absolute source path, Gforth saw a second copy of `brain.fs` and
re-initialized the Brain variables after `brain-open`, breaking the first registered
load. The require is now conditional on `[defined] brain-open?`, matching the
existing pattern in `tokenizer.fs` and `kv-cache.fs`. SmolLM2 package loading is
unaffected.

## One architecture per process

The selected architecture package's Forth definitions cannot be unloaded. The
previous `arch-load-index` silently compared the new package id against a buffer it
had already overwritten, so requesting a different architecture kept the old
definitions and failed later with a misleading model error. The check now compares
before overwriting and fails explicitly:

```text
arch: one architecture per process; restart to load a different Brain
```

Sequential unload/reload of the **same** Brain works (verified for SmolLM2 and for
Qwen in separate processes). Switching between SmolLM2 and Qwen in one process is
deliberately unsupported; `gforth cli.fs` reports the diagnostic and leaves no
Brain loaded. No executable-code unloading or multi-model concurrency was added.

## Execution backend

Qwen3.5-0.8B has no native backend binding in this experiment. `fb-execution-kind`
is `0` (portable/CPU) and `/native` reports that no compatible native backend is
available. SmolLM2 continues to auto-select its native NEON libraries when present.
The Qwen numerical operations remain the verified portable Forth implementations
from 009E/009F/009G.2.

## CLI boundary

The CLI contains no architecture-specific computation. It uses
`fb-open`/`fb-generate-tokens`/`fb-context-*`, the generic chat-session interface,
and capability-gated `chat-setting!` for thinking mode. Qwen names appear only as
model-path aliases and help text.
