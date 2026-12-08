# 010A — Unified model loading: design and decisions

## 1. Goal

Turn FORTHBrain from an experiment-oriented CLI into a usable neural
computing application with one unified model-loading interface. The user
starts the CLI and uses

```
/load <model-path>
```

for every supported model, without knowing parameter counts, architecture
implementation details, or the experimental history. The same engine-level
interface is the future API server's loading path.

## 2. Where loading happened before

- `fb-open ( path max-seq -- )` — engine-level open: `brain-open`
  (mmap + GGUF parse) → `arch-select` (metadata-driven architecture
  selection) → backend apply → generation-state allocation.
- `fb-open-experimental-27b` — the same path with a selector that demanded
  the exact Qwen3.8-27B profile; this was the only way the 27B could load.
- `/load [NAME|PATH]` and `/load-experimental-27b PATH` in `tools/cli/cli.fs`;
  `cli-resolve-path` mapped the two named shortcuts (`smollm2`,
  `qwen35-0.8b`).

Architecture selection lived in `src/architectures.fs` (catalog + package
loading + one-package-per-process), and the per-configuration validation in
the packages (`architectures/qwen35/arch.fs`, `architectures/smollm2/arch.fs`).

## 3. What changed

### 3.1 Engine-level unified loading (`src/model-load.fs`, loaded by `forthbrain.fs`)

Public words (application independent — the CLI and the future API server
call the same words):

| Word | Effect |
|---|---|
| `fb-load-check ( path-a path-u -- )` | Pre-flight inspection. Throws on failure; **preserves an already-loaded model**. |
| `fb-load ( path-a path-u max-seq -- )` | `fb-load-check` followed by the load/swap. The previous Brain is released only after the pre-flight passes; failures during the swap leave a clean unloaded state. |
| `fb-support-class ( -- n )` / `fb-support-class$` | 1 supported / 2 experimental / 3 unsupported / 0 none. |
| `fb-model-config$` / `fb-model-name$` / `fb-model-architecture$` | Loaded-model identity. |
| `fb-model-params` / `fb-model-quant$` / `fb-model-bytes` | Parameter count (0 = absent from GGUF), tensor-type histogram, engine working-set estimate (state + scratch + batch scratch). |
| `fb-model-limitations$` | Documented limitations of the loaded configuration. |

The unified load pipeline (steps required by the assignment):

1. **Accept the path** — whitespace-stripping, `~`/`~/...` expansion via
   `HOME`, length guard (max 255, the Brain path buffer).
2. **Open and inspect the model metadata** — the candidate file is mapped
   read-only into its **own** region and parsed with the existing GGUF
   parser; the live Brain's GGUF state is saved and restored around the
   inspection, so a loaded model is never disturbed, even while the
   inspection runs.
3. **Identify the applicable architecture implementation** — from
   `general.architecture`, through the existing declarative catalog
   (`architectures/catalog.txt`); no filename/parameter-count heuristics.
4. **Validate configuration and required tensor formats** — the package's
   own pure metadata probe (`arch-config-id`, a new architecture-contract
   defer) resolves the validated configuration from the inspected
   metadata; the package validation fails closed on everything else.
5. **Determine the support classification** — a declarative engine table of
   validated configurations `(package-id, config-id) → class + limitations`.
   A validated configuration without a table entry is classified
   *experimental* (executable, not in the supported set). Anything that
   fails the package probe is *unsupported*.
6. **Initialize the model** — the existing package `arch-*` contract words,
   backend selection and `cgen-alloc`.
7. **Report success or failure** — exceptions carry usable diagnostics;
   the CLI prints them; the engine words expose the structured state.

**The one-package-per-process rule is preserved**: a pre-flight for a
different package while a package is loaded (or a model is active) is
refused with the existing "arch: one architecture per process; restart to
load a different Brain" diagnostic and the loaded model is preserved.

### 3.2 Graduation of the validated configurations

- `architectures/qwen35/arch.fs`: ordinary validation now accepts the two
  independently validated qwen35 configurations — the Qwen3.5-0.8B text
  trunk and the graduated Qwen3.8-27B text trunk (previously
  experimental-only). Everything else fails closed with a diagnostic that
  lists the supported configurations. The package's configuration probe
  (`qwen35-arch-config-id`) is a pure, null-safe metadata reader.
- `architectures/smollm2/arch.fs`: the configuration probe pins the exact
  validated SmolLM2-135M dimension set; other llama models no longer pass
  ordinary loading (they were never validated), failing closed with the
  supported-configuration diagnostic.
- `q35m-target-27b-profile?` and `qwen35-arch-supported?` remain the
  metadata-level profile predicates; nothing in the execution contract
  changed.
- `fb-open-experimental-27b` and `arch-select-experimental-27b` remain as
  deprecated engine-level aliases; the ordinary path now covers the 27B.

### 3.3 Support classification semantics

- **Supported** — the three validated configurations, listed in
  `src/model-load.fs`'s support table with their documented limitations.
- **Experimental** — a configuration that passes its package's validation
  but is not yet listed in the supported table (none today; the category
  exists so support status and numerical experimentation stay separate).
- **Unsupported** — everything refused: unknown architectures,
  unknown-GGUF structures, tokenizer mismatches, and unvalidated
  configurations of registered architectures.

A supported model may still use experimental numerical operations when
explicitly requested (`/profile reference`, `/strict`) — support status and
numerical experimentation are separate concepts.

### 3.4 CLI changes (`tools/cli/cli.fs`)

- `/load [NAME|PATH]` now routes through `fb-load-check` + `fb-load`. On a
  failed pre-flight the loaded model, its conversation and any
  activation-observation state are preserved. After the pre-flight passes,
  the session state is retired and the load completes; failures during the
  swap leave the engine cleanly unloaded.
- `/load-experimental-27b PATH` is a deprecated alias to the same mechanism
  (same `fb-load`), with a deprecation notice.
- Added named shortcut `qwen35-27b` (path via `FORTHBRAIN_QWEN38_27B` or the
  recorded default); the architecture is still identified from metadata.
- `/info` shows support class, configuration id, architecture, name,
  quantization summary and working set through the engine's information
  words.
- `/strict [N]` selects the qualified strict-parity kernels (see
  `execution-configuration.md`).

## 4. Failure behavior

| Failure | Pre-flight (model preserved) | Swap (clean unloaded) |
|---|---|---|
| missing/unreadable file | yes | — |
| empty file | yes | — |
| invalid GGUF (magic/version/truncated) | yes | — |
| unknown architecture | yes | — |
| tokenizer metadata mismatch | yes | — |
| unvalidated configuration | yes | — |
| cross-package request while loaded | yes | — |
| backend/init/allocation failure | — | yes, unloaded with diagnostic |

Insufficient resources surface as allocation failures at `arch-alloc` /
`cgen-alloc` (the pool and generation state are released in that path);
`qwen27b-alloc-failure-009i1.fs` covers the package-level behavior, and the
durable `model-load-010a.fs` covers the clean-unloaded contract via the
oversized `max-seq` rejection.

**Preservation order**: the candidate file is fully validated (path, GGUF
structure, architecture, tokenizer, configuration, classification) while the
loaded model remains mapped and intact; only then is the previous Brain
released. The known exception is documented: if the *replacement* itself
fails after the release (configuration re-validation or resource
allocation), the engine is left cleanly unloaded, and a valid `/load`
recovers.

## 5. Interaction with pre-existing behavior

- One architecture package per process: unchanged (cross-package load
  requires a restart; SmolLM2 ↔ Qwen switching in one process was already
  impossible).
- The `kv-cache.fs`/`kv-cache-native.fs` include ordering quirk: a process
  that includes the qwen35 package (which pulls in the Apple native
  backend) before the SmolLM2 package breaks kv-cache-native's include-time
  guard. This pre-existing ordering fragility is avoided by the loader when
  possible; the durable diagnostics suites keep the two package families in
  separate processes, matching the one-package-per-process rule. Documented
  in `tests/model-load-010a.fs` and `tests/model-load-qwen35-diag-010a.fs`.
- Ambient-stack hygiene: a cold libcc cache can leave garbage below the
  script data stack while ABI modules compile; the durable test scripts
  purge both stacks after `require` (cosmetic; the engine words are
  unaffected).
- The inspection scratch parse now zeroes the global GGUF table pointers
  before parsing: the parser leaves `g-t-tab` stale for zero-tensor files,
  which previously made the cleanup free already-freed memory after
  repeated inspections (~20+ cycles in one process → heap corruption).
  Fixed in `src/model-load.fs`; repeated pre-flight cycles are now stable
  (verified to 25 cycles with state invariants).

## 6. What did not change

- The numerical kernels, the contract architecture (`kernel-contract.fs`),
  the operation defer boundaries, the pool, the profiles
  (precision/reference), batching and incremental reuse machinery: none.
- Production execution defaults: untouched.
- No automatic tuning; no new numerical profiles; no new accumulation
  semantics; no HTTP/SSE/OpenAI endpoints; no luaLLM dependency.

## 7. Test coverage added (durable)

- `tests/test_model_load_010a.py` + `tests/model-load-010a.fs` +
  `tests/model-load-qwen35-diag-010a.fs` + `tests/gguf_synth.py` — path
  handling (absolute, relative, `~`, spaces), architecture detection,
  classification, failure diagnostics, failed-load recovery, replacement,
  cross-package refusal, one-process-per-package diagnostics.
- `tests/test_qwen_loading_010a.py` + `tests/qwen35-load-010a.fs` +
  `tests/qwen27b-load-010a.fs` — real-model unified loading: classification,
  model info, batched prefill (no fallback), committed decode steps
  (prefill-vs-decode logit difference), incremental reuse, unified-vs-legacy
  byte parity, 27B→0.8B replacement.
- `tests/test_cli_loading_010a.py` — user-facing `/load` workflow: names,
  paths with spaces, failure diagnostics, deprecated alias, `/strict`,
  `/info`, `/help`.
- `tests/test_bench_pids_010a.py` + `tools/bench-pids.py` — benchmark
  subprocess ownership lifecycle (see `process-lifecycle-validation.md`).
