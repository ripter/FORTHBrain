# Adding a FORTHBrain Model Architecture

Experiment 009C introduced a minimal architecture boundary. The public engine
loads no neural model implementation until an open GGUF has been identified and a
compatible architecture package has been selected.

## 1. Package catalog

Create a package directory under `architectures/<package>/` and add one line to
`architectures/catalog.txt`:

```text
package_id|architecture|source|marker|tokenizer_pre|chat_template|capabilities
myarch|my_gguf_arch|architectures/myarch/arch.fs|myarch-loaded|my_pre|my_template|kv-cache
```

Discovery reads metadata only. The source file is not executed until
`arch-select` or an explicit `arch-load-package` call.

## 2. Bind the contract

The architecture source must implement the required words documented in
`experiments/009c-model-architectures/architecture-contract.md` and bind them to
the deferred engine words:

```forth
' myarch-validate       is arch-validate
' myarch-alloc          is arch-alloc
' myarch-free           is arch-free
' myarch-vocab          is arch-model-vocab
' myarch-context        is arch-model-context
' myarch-layers         is arch-model-layers
' myarch-width          is arch-model-width
' myarch-scratch        is arch-model-scratch-bytes
' myarch-context-used   is arch-context-used
' myarch-context-cap    is arch-context-capacity
' myarch-context-history is arch-context-history
' myarch-context-bytes  is arch-context-bytes
' myarch-cache-valid?   is arch-cache-valid?
' myarch-reset          is arch-reset
' myarch-rebuild        is arch-rebuild
' myarch-prefill        is arch-prefill
' myarch-forward-last   is arch-forward-last
' myarch-step           is arch-step
' myarch-ops            is arch-ops-info
' myarch-ops-summary    is arch-ops-summary
' myarch-exec-kind      is arch-execution-kind
```

`arch-alloc` owns all architecture scratch and persistent execution state.
`arch-free` releases it. `arch-rebuild` must reconstruct persistent state from
committed history, or reject when the architecture cannot do so.

## 3. Validate before execution

`arch-validate` should verify the exact GGUF architecture, required metadata, and
tensor inventory. Matching `general.architecture=llama`, for example, is not
sufficient to claim support for every Llama-family model.

## 4. Tokenizers and chat templates

Tokenization and chat formatting are separate capabilities. The current
`src/tokenizer.fs` remains the SmolLM2 reference implementation; a new
architecture must not silently reuse it with different metadata. See
`experiments/009c-model-architectures/tokenizer-template-boundaries.md`.

## 5. Numerical backends

Architectures consume the existing numerical operation contracts (`matvec-q4-q8`,
`op-matvec-q8_0`, `op-quant-*`, `op-rmsnorm`, `op-rope`, `op-attn*`, etc.).
Architecture packages should not add hardware-specific kernels directly. New
tensor formats (for example BF16) belong in numerical backend work.

BF16 foundations are in `src/bf16.fs`:
`bf16>f32`, `f>bf16`, `bf16-row>f32`, `dot-bf16-f32`, and `gemv-bf16-f32`.
See `experiments/009d-qwen-foundations/bf16-contract.md`.

### qwen35 (partial)

`architectures/qwen35/arch.fs` implements the Experiment 009C `arch-*` contract for
the conventional full-attention blocks (`src/qwen35-block.fs`, Experiment 009E) and
the gated delta-net recurrent blocks (`src/qwen35-recurrent.fs`, Experiment 009F),
including their persistent FP32 KV and convolution/recurrent state. It is not listed
in `architectures/catalog.txt`: complete hybrid generation needs the full
embedding-to-logits loop and tokenizer/template selection (Experiment 009G), so
`arch-select` still rejects qwen35 and `arch-prefill`/`arch-step` throw. Both block
types are exercised directly and through the bound contract by their experiment
tests; `qwen35-arch-alloc-hybrid` allocates both state regions.

## 5a. Tokenizers and chat templates

Tokenizer selection is metadata-driven. `src/tokenizer.fs` keeps the shared BPE
machinery and SmolLM2 pre-tokenizer; `src/tokenizer-qwen35.fs` is loaded only when
`tokenizer.ggml.pre=qwen35`. `src/qwen-chat.fs` is a reusable text-only Qwen chat
serializer. The application/CLI does not own model-specific template logic.

## 5b. Chat sessions and serializers (Experiment 009G.1)

`src/chat-session.fs` is a model-independent conversation capability: structured
turns, a system prompt, generation settings, capability queries, and serializer
selection. It has no CLI, tokenizer, or neural-execution dependency.

Serializers are separate packages under `chat/`, listed in `chat/catalog.txt`
(data only). Selection takes the exact `tokenizer.chat_template` bytes, requires
an exact byte match with `chat/templates/<id>.txt`, and only then loads that
serializer source. A 32-bit FNV-1a value is an accelerator, never the identity
test. See `experiments/009g1-chat-sessions/chat-session-contract.md`.

The CLI reads `fb-chat-template`, asks `src/chat-session.fs` to select a
serializer, and contains no ChatML/Qwen formatting logic. `src/qwen-chat.fs`
remains the validated Qwen3.8-27B serializer; `chat/qwen38-27b.fs` adapts session
state to it. `chat/qwen35-0.8b.fs` implements the smaller 0.8B template
(`enable_thinking` only). `chat/smollm2.fs` preserves the verified ChatML
behaviour and built-in default system message.

## 6. Test

Minimum focused coverage:

- catalog discovery without executing package source;
- compatible selection from GGUF metadata;
- unsupported/incompatible architecture rejection before allocation;
- architecture allocation, reset/rebuild, prefill, and step dispatch;
- no unrelated architecture marker loaded;
- existing SmolLM2, portable/native, CLI, embedding, activation, and autotune
  regressions.

The fixture in `architectures/fixture/` demonstrates registration and dispatch; it
is not a supported model.
