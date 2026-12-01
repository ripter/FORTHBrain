# Experiment 009C — Modular Brain Architectures

**Starting commit:** `4b44c67be17a88db3c4a0fe27fc74774398afa8a`  
**Scope:** minimal, independently loadable model-architecture boundary; SmolLM2 as
the first package; architecture registration fixture; actual Qwen3.8-27B metadata
inspection and implementation roadmap. No Qwen execution.

The user's post-009B CLI improvements (`/bye`, color-coded execution mode, readable
and mutable sampling settings, newline handling, and Forth REPL fixes) are
preserved.

**Result: complete for the architecture-boundary milestone.** The public engine no
longer loads Llama model code merely because it is the reference model. Architecture
discovery is declarative, selection is driven by GGUF metadata, SmolLM2 remains fully
functional, and the real local `qwen35` model is rejected before allocation or
execution.

## What changed

### Public engine / generation

- `forthbrain.fs` now loads `src/architectures.fs` and the
  architecture-neutral generation path.
- `src/generate-cached.fs` and `src/generate.fs` dispatch through
  `arch-alloc`, `arch-prefill`, `arch-step`, `arch-forward-last`, and
  `arch-context-*` instead of calling Llama-specific `model-*`/`kv-*` words.
- `fb-open` selects an architecture from `general.architecture` before allocation.
- `fb-info` obtains operation/identity information through the architecture
  package.
- Direct callers of `cgen-alloc` receive automatic architecture selection when no
  package is active, preserving existing test/harness behavior.
- No terminal, CLI, or application code entered the public engine.

### Architecture registry

`src/architectures.fs` provides:

- declarative `architectures/catalog.txt` discovery;
- `arch-select`, `arch-load-package`, `arch-selected-id`, `arch-info`;
- the required architecture contract and safe unselected defaults;
- package-source loading only after selection/explicit load;
- no package execution during discovery.

Catalog entries:

```text
smollm2 | llama | architectures/smollm2/arch.fs | smollm-smollm2 | smollm2
fixture | fixture | architectures/fixture/arch.fs | fixture | none
```

`architectures/smollm2/arch.fs` adapts the existing verified Llama implementation
(`src/model-forward.fs`, `src/kv-cache.fs`, `src/act-probe.fs`). It does not
duplicate the transformer or numerical kernels.

### Tokenizer / activation boundaries

- Added `src/act-contract.fs` with safe no-op `act-restore`/`act-obs-free`; SmolLM2
  supplies the real activation implementation from its package.
- Added `src/generation-common.fs` for architecture-neutral constants and token
  hooks.
- Added a reusable `tok-piece` tokenizer accessor.
- The current tokenizer remains SmolLM2-specific; its boundary and Qwen requirements
  are documented in `tokenizer-template-boundaries.md`.

### Compatibility guards

Requires were guarded against reloading already-initialized core modules through a
different path spelling. This prevents resets of `brain-is-open` and duplicate
definition warnings when an architecture package is loaded after the engine.

## Architecture selection evidence

- SmolLM2 GGUF (`general.architecture=llama`, tokenizer pre `smollm`) selects
  `smollm2`; `fb-model-vocab` is 49152 and `fb-execution-kind=2` (native/NEON).
- Before selection, `model-alloc` and the fixture marker are absent.
- After SmolLM2 selection, `model-alloc` is present and the fixture remains absent.
- The fixture can be explicitly loaded, binds the contract, and dispatches
  `arch-model-vocab=3`, `arch-context-capacity=16`, `arch-step` increments history.
- A patched `qwen2` architecture is rejected and leaves no loaded engine.
- The actual 29 GB `qwen35` model is discovered and rejected with
  `QWEN_SELECTED=0`; `model-alloc` is absent and nothing is allocated or executed.

See `architecture-discovery-results.json` and `evidence/arch-*.log`.

## Qwen3.8-27B inspection

Read-only inspection only; no execution or download.

- Architecture `qwen35`; 65 tensor blocks (64 text trunk + 1 MTP/NextN).
- 48 gated delta-net linear-attention blocks and 17 full-attention blocks.
- 5120 hidden width, 17408 FFN, 24 query heads, 4 KV heads, head dim 256,
  context 262144.
- SSM: conv kernel 4, state size 128, group count 16, time-step rank 48,
  inner size 6144.
- Tensor types: 453 Q8_0 (26.29 GB), 53 BF16 (5.14 GB), 360 F32 (10.69 MB).
- Tokenizer: GPT-2 BPE with `qwen35` pre-tokenizer, 248,320 tokens, 247,587 merges.
- Separate `clip` mmproj: 27 vision blocks, `qwen3vl_merger`; not part of text path.
- Full inventory: `qwen-model-inventory.json`.
- Pinned llama.cpp `fe14cad5...` recognizes `qwen35`; it was not used to execute the
  model.

Qwen roadmap: `qwen-implementation-roadmap.md`. It recommends a small qwen35-family
intermediate model for validation, not another download now.

## Tests and correctness

- Focused 009C tests: **6/6 passed**.
- Focused 009B tests: **16/16 passed**.
- Combined relevant regression run: **61/61 passed** in 149.441 s
  (`evidence/regression-tests.log`), including:
  - SmolLM2 native/portable load and generation;
  - cached and uncached generation, two-turn CLI history, chat-template exactness;
  - embedding without CLI;
  - portable isolated tree without Apple libraries;
  - activation observation/restoration;
  - backend modularity/autotuning;
  - architecture fixture/selective loading/Qwen rejection;
  - Qwen-free numerical regressions.
- All **383** previous archive files unchanged at the starting commit
  (manifest `3488431777b67855ba4f5efafaaa902a5a6d3c033183f59864fb2c799673f324`).

Two full `tests.test_kv_cache` cases (`test_02`, `test_03`) fail identically at the
starting commit and were not caused by 009C. They are recorded in
`correctness-results.json`; no tolerance was relaxed.

## Performance

Representative native SmolLM2 timings:

| Measurement | Before 009C | After 009C |
|---|---:|---:|
| Engine `fb-open` | 6.233 ms | 15.617 ms |
| Tokenize | 15 µs | 12 µs |
| Generate 4 tokens | 34.215 ms | 34.311 ms |
| Prefill | 22.055 ms | 21.968 ms |
| Decode forward | 11.393 ms | 11.468 ms |
| TTFT | 22.242 ms | 22.184 ms |
| CLI startup + EOF | 43.6 ms | 69.9 ms |
| CLI load + quit | 71.3 ms | 114.9 ms |
| CLI one turn | 336.8 ms | 336.6 ms |
| CLI two turns | 745.2 ms | 693.0 ms |

The startup/load increase is the cost of loading the architecture package and model
implementation during first open rather than at process start. Generation latency is
unchanged within noise. No optimization was attempted.

## Limitations

- Qwen inference, BF16 kernels, qwen35 tokenizer, Qwen chat template, gated
  delta-net state, MRoPE, MTP execution, and vision are not implemented.
- The tokenizer remains SmolLM2-specific and is loaded by the engine; the boundary
  and required split are documented but not implemented.
- `src/act-probe.fs` remains SmolLM2-specific and is loaded only by its package.
- The architecture registry supports one selected package and trusted local package
  source; no sandboxing or unloading of already-loaded code is provided.
- Two full `tests.test_kv_cache` cases fail at baseline; see above.
- No push or publication.

**Model used:** `openrouter/deepseek/deepseek-v4.1-flash-1017`. No Anthropic models.
