# Investigation Log — Experiment 009C

## Baseline

- Clean tree at `4b44c67be17a88db3c4a0fe27fc74774398afa8a`.
- Preserved the post-009B CLI improvements (`/bye`, Forth settings, color execution
  line, newline fix).
- Recorded 383 archive files and manifest
  `3488431777b67855ba4f5efafaaa902a5a6d3c033183f59864fb2c799673f324`.
- Read `AGENTS.md`, `docs/vision.md`, `docs/backends.md`, and the 009B public-engine
  and conversation contracts.

## Audit findings

- `forthbrain.fs` loaded `generate-cached` -> `generate` -> `model-forward` and
  `act-probe` -> `kv-cache` unconditionally. All model-specific code was loaded
  before architecture selection.
- `transformer-block.fs` hardcoded `general.architecture=llama`, Llama metadata
  keys, and `blk.<n>.*` tensor names.
- `model-forward.fs` hardcoded Llama metadata, tensor names/types, tied Q8_0 output,
  and Llama embedding.
- `kv-cache.fs` assumed a conventional per-layer KV cache and 30 Llama layers.
- `act-probe.fs` assumed SwiGLU and Llama cached block hooks.
- `tokenizer.fs` contained GPT-2 BPE, SmolLM2 pre-tokenization, and the SmolLM2
  chat template. `tools/cli/smollm2-chat.fs` contained only conversation history.
- The local Qwen file is `qwen35`, not `llama`; it is a hybrid full-attention +
  gated-delta-net model with a separate MTP block and separate vision mmproj.

## Implementation decisions

- Added a declarative catalog and a small architecture contract rather than a
  general object/graph framework.
- Kept existing Llama files as the SmolLM2 package implementation; did not duplicate
  the transformer or KV cache.
- Made cached and uncached generation call architecture contract words.
- Moved activation cleanup stubs into `src/act-contract.fs`; SmolLM2 loads the real
  activation probe.
- Added a non-production fixture to prove registration, dispatch, and selective
  loading.
- Rejected unsupported architectures at selection time and did not create allocation
  state.
- Added `arch-execution-kind` so the CLI no longer reaches into `op-attn-cached`.

## Problems resolved

- Catalog metadata pointers initially aliased the source buffer; separated source
  and field storage.
- `get-dir`/path concatenation initially moved bytes in the wrong stack order;
  corrected source paths and made package loading use an absolute path.
- Path-spelling differences caused Gforth to reload core files and reset
  `brain-is-open`; added marker guards to core requires and a depth cleanup around
  package loading.
- Stack underflow in CLI catch handling (`2drop` after a zero catch result) was
  exposed once the architecture cleanup left the stack balanced; fixed the blank
  line path.
- `arch-alloc` initially passed the wrong stack value to `kv-alloc`; now uses a local
  `n` for both model and context allocation.
- Queued `q4_0-q8_0.fs` could be loaded twice through different paths; protected it
  with a definition guard.
- Preserved the pre-existing CLI behavior and chat formatting; no correctness
  tolerance was relaxed.

## Qwen inspection

- Opened the 29 GB GGUF read-only with `src/brain.fs`; parsed 51 KV records and 866
  tensors in a few tens of milliseconds.
- Captured full tensor inventory and representative shapes in
  `evidence/qwen-inspect.out`.
- Inspected the separate 888 MB `clip` mmproj and recorded vision dimensions.
- Computed SHA256 for both files.
- Confirmed the pinned llama.cpp revision supports `qwen35` in source; no execution
  was attempted.
- Wrote `qwen-model-inventory.json` and a staged roadmap. No model download.

## Baseline failures

`tests.test_kv_cache.test_02` and `test_03` fail identically at the starting commit;
a clean worktree at `4b44c67` reproduced the same `seq8_real` cached/uncached
difference and lifecycle-depth failure. They are recorded as pre-existing, not
silently included in the passing regression count.
