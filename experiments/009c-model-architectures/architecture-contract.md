# Model Architecture Contract (Experiment 009C)

Entry point: `src/architectures.fs`.

The contract is intentionally small. It describes neural execution state and
metadata validation, not a graph compiler or object system. Numerical backends
remain separate and replaceable through the existing deferred operation words.

## Discovery and selection

`architectures/catalog.txt` is declarative data:

```text
package_id|architecture|source|marker|tokenizer_pre|chat_template|capabilities
```

Discovery (`arch-catalog-load`, `arch-catalog-count`, `arch-package-*`) never
executes package source. `arch-select` reads `general.architecture` and
`tokenizer.ggml.pre` from the open Brain, chooses a catalog entry, loads its
source, and calls `arch-validate`. `arch-load-package` performs explicit loading
for tests and tools.

- `arch-selected? ( -- flag )`
- `arch-selected-id ( -- c-addr u )`
- `arch-info ( -- )`
- `arch-load-package ( id-a id-u -- flag )`

`s" none"` is reported before selection.

## Required architecture words

| Word | Stack | Contract |
|---|---|---|
| `arch-validate` | `( -- )` | Inspect the open GGUF metadata and tensor inventory. Throw on incompatible metadata or missing/mistyped tensors. No model allocation. |
| `arch-alloc` | `( max-seq -- )` | Allocate model scratch and persistent execution state. `max-seq` is the requested context capacity. |
| `arch-free` | `( -- )` | Release architecture-owned model and state resources. Safe when already free. |
| `arch-model-vocab` | `( -- n )` | Vocabulary size. |
| `arch-model-context` | `( -- n )` | Native context length. |
| `arch-model-layers` | `( -- n )` | Transformer/decoder block count visible to activation tooling. |
| `arch-model-width` | `( -- n )` | Hidden width. |
| `arch-model-scratch-bytes` | `( -- n )` | Architecture-owned model scratch bytes, excluding persistent context state. |
| `arch-context-used` | `( -- n )` | Committed context length. |
| `arch-context-capacity` | `( -- n )` | Allocated context capacity. |
| `arch-context-history` | `( -- addr len )` | Committed token-ID history; may be empty when the architecture has no reconstructible token history. |
| `arch-context-bytes` | `( -- n )` | Persistent state allocation in bytes. |
| `arch-cache-valid?` | `( -- flag )` | State can be reused under the current numerical configuration. |
| `arch-reset` | `( -- )` | Clear committed state and cache/history. |
| `arch-rebuild` | `( logits -- )` | Reconstruct state from committed history under current operations, or throw if impossible. |
| `arch-prefill` | `( ids n logits -- )` | Commit a prompt and leave final-position logits in `logits` when non-zero. |
| `arch-forward-last` | `( ids logits pos0 seq -- )` | Uncached full-sequence forward, final-position logits. |
| `arch-step` | `( tok-id logits -- )` | Commit one token and produce next logits, or skip logits when zero. |
| `arch-ops-info` | `( -- )` | Print architecture/operation details. |
| `arch-ops-summary` | `( -- )` | Print a one-line operation summary for `fb-info`. |
| `arch-execution-kind` | `( -- n )` | `0` portable CPU, `1` native, `2` native/NEON, `3` fixture/test. |

`arch-alloc` must call `arch-validate`-equivalent checks before executing model
math. `fb-open` calls `arch-select` first; direct callers of `cgen-alloc` get an
automatic `arch-select` when none is active.

## Optional capabilities

- **Activation observation/intervention.** The public engine defines safe no-op
  `act-restore` and `act-obs-free` in `src/act-contract.fs`. An architecture package
  may replace them when its implementation supports instrumentation. SmolLM2 loads
  `src/act-probe.fs` from its package.
- **Tokenizer/chat template.** Not part of the numerical architecture contract.
  Catalog fields identify the intended tokenizer pre-tokenizer and template. A
  future tokenizer-package mechanism should load only the compatible tokenizer.
- **Recurrent/hybrid state.** Context words are intentionally state-kind neutral.
  A Qwen-style hybrid architecture may combine KV state with convolution/recurrent
  state internally. `arch-context-history` may be present for rebuild; if exact
  reconstruction is not possible, `arch-rebuild` must reject rather than silently
  use stale state.
- **MTP/auxiliary heads and vision.** Optional future capabilities. They must not
  make the baseline text path load their weights or code.

## Ownership and failure rules

- One selected architecture and one open Brain per process.
- `arch-alloc`/`arch-free` are single-controller operations.
- A failed `arch-alloc` leaves ownership with the engine; `fb-open` cleans up.
- Package source is trusted local code. Discovery metadata is untrusted data and
  must not be executed during compatibility checking.
- Architecture code must not require CLI, terminal, HTTP, or other application
  code.
