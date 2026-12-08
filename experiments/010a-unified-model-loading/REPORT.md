# 010A — Unified model loading and supported-model graduation

**FORTHBrain — The programmable neural computer.**

Assignment 010A transitions FORTHBrain from an experiment-oriented CLI into a
usable neural computing application with a unified model-loading interface.
This is a product usability and engine-interface assignment; no hardware
optimization was performed.

**Result: `/load <model-path>` now loads every supported model — SmolLM2-135M,
Qwen3.5-0.8B and the graduated Qwen3.8-27B — without any parameter counts,
architecture identifiers or experiment names; the loading, inspection,
classification and information machinery lives in reusable engine-level
words that the future API server calls directly; failure diagnostics and
recovery are validated through the public interface; benchmark subprocess
lifecycle is deterministic; and the Step-2 documentation findings are
corrected additively.**

Final canonical HEAD: `b501da3730d981625757b57db41709982a3ad42d`. The
recovery drafts were accidentally staged by an intermediate `git add -A`;
the history was rewritten to remove them and the working-tree files were
restored from the surviving blobs, verified byte-identical to the recorded
SHA-256 values (`14538532…` / `4f91d6a6…`); no commit in the final history
contains them (see `archive-integrity.json`).

## 1. Repository state

| Item | Expected | Actual |
|---|---|---|
| Canonical HEAD at start | `5b1fc8960752167880c86c37d23ccff15cc4a590` | `5b1fc8960752167880c86c37d23ccff15cc4a590` |
| Working tree at start | two untracked recovery drafts only | `tests/qwen27b-exec-009i2b.fs`, `tests/qwen27b-generate-009i2b.fs` (byte-identical, untracked) |
| R002 research worktree | read-only at `0fc033800f7dcf74cbbf6a8e943dd3211779e384` | unchanged, clean (verified at start and completion) |

Model in use: DeepSeek V4 Flash Latest (`openrouter/~deepseek/deepseek-v4-flash-latest`).
Not a Claude or Anthropic model; eligible under AGENTS.md. No delegated
subagent and no local model advisor was used.

## 2. Step-2 documentation findings (Section 3)

The independent review 009I.5B.R found no numerical or production
integration defect. A small additive erratum
(`step2-documentation-errata.md`) addresses the five findings; both
historical archives are preserved byte-for-byte.

| Finding | Erratum disposition |
|---|---|
| **N-1** — 27B long32 "decode" captures exercised zero decode steps | Corrected: the six long32 captures are prefill-only (one shared SHA-256, first sampled token EOG before any `arch-step`); the valid w2 decode evidence is identified (8 committed tokens, 918,256 differing bytes); the exact vector comparison is explained (prefill vector vs post-decode vector of the same run — prefill vs decode, not candidate vs incumbent) |
| **P-1** — noise-sensitive `min > 1.0` rule | Qualified: per-round paired minima on the ~50 µs shape at low round counts are noise-dominated (independent c10 min 0.992 with zero byte differences); minima near 1.0 on short shapes must be read with the median and round count |
| **D-1** — integration manifest omitted the added files | Supplemented: the 7 added production/test files (src/arm64/bind-r002-strict.fs, src/arm64/emit-r002-strict-{bf16,f16}.fs, src/arm64/generate-r002-strict.fs, src/r002-strict-native.fs, tests/r002-strict-state-009i5b.fs, tests/test_009i5b_acceptance.py) with SHA-256s; the 3 modified files as recorded |
| **D-2** — dylib whole-file hashes not reproducibility handles | Distinguished: emitted `.s` / `__TEXT,__text` / instruction encodings are the identity; whole-file hashes vary with linker `LC_UUID` per link |
| **D-3** — missing working directory and prerequisites | Documented: repository-root working directory, environment (FORTHBRAIN_LIBDIR, XDG_CACHE_HOME, TERM, GFORTH_FAST), native build, model files, isolated caches |

No numerical kernel change and no additional performance campaign.

## 3. Unified model loading (Sections 4, 6, 7, 9, 10)

Design and decisions: `model-loading-design.md`.

- Engine-level interface in `src/model-load.fs` (loaded by `forthbrain.fs`):
  - `fb-load ( path-a path-u max-seq -- )` — the standard loading command's
    engine (`/load` calls it; the future API server will too);
  - `fb-load-check ( path-a path-u -- )` — pre-flight inspection that
    **preserves an already-loaded model** through every validation class;
  - model information words (`fb-model-config$`, `fb-model-name$`,
    `fb-model-architecture$`, `fb-model-params`, `fb-model-quant$`,
    `fb-model-bytes`, `fb-model-limitations$`) and support classification
    (`fb-support-class`, `fb-support-class$`) — produced once, used by the
    CLI and reusable by the server.
- Loading pipeline (all metadata-driven; no filename or parameter-count
  heuristics): path resolution (absolute, relative, `~`, spaces, length
  guard) → read-only scratch-mapped GGUF inspection with the live Brain
  untouched → architecture identification through
  `architectures/catalog.txt` → tokenizer compatibility → the package's own
  pure configuration probe (`arch-config-id`, a new architecture-contract
  defer) → classification against the declarative supported-configuration
  table → swap (previous model released only after the pre-flight passes)
  → backend apply → generation-state allocation.
- One-architecture-package-per-process is preserved, with the existing
  diagnostic; cross-package switching still requires a restart.
- **A real bug found and fixed**: the scratch inspection double-freed the
  GGUF tensor table for zero-tensor files (the parser leaves `g-t-tab`
  stale), corrupting the heap after repeated inspections; the loader now
  zeroes the table pointers before parsing (verified over 25 inspection
  cycles with state invariants).
- Failure behavior verified through the public interface: missing files,
  invalid GGUFs, unsupported architectures, unvalidated configurations,
  tokenizer mismatches, cross-package requests and swap failures all leave
  either the previous model (pre-flight) or a clean unloaded state (swap)
  with usable diagnostics.

## 4. Supported-model graduation (Section 5)

`supported-model-matrix.md`; classification by configuration, not by
architecture identifier.

- **SmolLM2-135M** (llama) — supported; sequential prefill only.
- **Qwen3.5-0.8B** (qwen35) — supported; reference profile portable-only;
  batched prefill validated to eff. batch 8 at 8 workers.
- **Qwen3.8-27B** (qwen35, **graduated**) — supported through ordinary
  `/load`; the experimental selector is no longer required for validated
  inference. Text-trunk-only, large footprint, ~1 tok/s native decode on the
  tested M3 Max, validated at 10 workers; bounded workloads recommended.
- Every other `qwen35`/`llama` configuration and unknown architectures are
  refused with diagnostics. Support status and numerical experimentation are
  separate: a supported model can still use `/profile reference` or
  `/strict` on request.

## 5. Legacy loading commands (Section 6)

- `/load-experimental-27b PATH` retained as a deprecated alias to the same
  mechanism (`fb-load`), with a deprecation notice; `fb-open-experimental-27b`
  and `arch-select-experimental-27b` remain as deprecated engine-level
  aliases (logits byte-identical to the ordinary path).
- CLI help and `/help` recommend `/load`; completion adds `qwen35-27b`.

## 6. Execution configuration (Section 8)

`execution-configuration.md`. Production defaults unchanged; `/strict [N]`
is the smallest ordinary-user exposure of the qualified strict-parity
BF16/FP16 kernels (`forthbrain-use-r002-strict` /
`forthbrain-parallel-r002-strict`, 009I.5B): explicit, reversible, native
only, re-applied after `/load` and re-applied at the new count by
`/workers` while active; `/ops` verifies the bindings. No automatic tuning,
no new numerical profiles or accumulation semantics. Advanced Forth access
and individual operation replacement remain available.

## 7. Real-model validation (Section 13)

`architecture-selection-validation.json`, `model-replacement-validation.json`,
`cli-validation-results.json`, `numerical-parity-results.json` — all three
models through `/load`/`fb-load`:

- architecture selection, loading, support classification, model information,
  actual generation, conversation behavior, unloading, reloading;
- 0.8B and 27B: actual production batched prefill (eff batch 8, no
  fallback), incremental conversation reuse, at least one actual committed
  decode step per capture pair (the 27B prefill-vs-decode logit vectors
  differ in 763,515 of 993,280 bytes — the 009I.5B long32 evidence defect
  would have failed this check), numerical parity with the existing
  validated loading paths (byte-identical complete logit vectors; the early
  bounded probe shows all three paths identical:
  `c63cca94...`), in-process 27B→0.8B replacement with state
  compatibility;
- the 27B loads with `/load` and without `/load-experimental-27b`;
- failure and recovery behavior through the public interface (durable
  suites);
- the engine loading interface works independently of the CLI (all engine
  suites call `fb-load` directly on `forthbrain.fs`).

## 8. Benchmark process lifecycle (Section 11)

`process-lifecycle-validation.md`; shared helper `tools/bench-pids.py`;
drivers record owned PIDs under `build/tmp/010a/pids/`, remove completed
records, clean up on timeout/interrupt, verify identity (pid + start time +
command line) before terminating anything, and never touch unrelated
processes (PID-reuse tested). `AGENTS.md` gains the assignment-completion
policy. Historical benchmark scripts are not rewritten. After all 010A
runs: pid directory empty, zero stray gforth processes (the 233
CPU-minute runaway class is addressed by design).

## 9. User-facing documentation (Section 12)

README updated: getting-started workflow (`/load` for the three supported
models), supported/experimental/unsupported matrix, architecture-vs-support
clarification, native/portable, `/strict`, known limitations (historical
intermittent worker mismatch and wider-module SIGILL documented as
unresolved), unload/reload instructions. `docs/architecture.md` engine
surface updated.

## 10. Regression (Section 14)

Focused suites run throughout implementation; the final broad discovery over
`tests/` (established Gforth 1.0.2 environment, native build, isolated libcc
cache, TERM=xterm-256color) reported in `regression-results.json`:

- discovered: 310 · executed: 310 · passed: 310
- failed: 0 · errored: 0 · skipped: 0 · exit code: 0
- raw log preserved at `build/tmp/010a/broad-regression-final.out`

Baseline was 286 passing; 010A adds 24 durable tests. The first broad run
(310 discovered, 3 failures) is preserved; all three failures were the
intentional graduation/test-expectation updates described in
`regression-results.json`, and no numerical or architectural acceptance
criterion was weakened.

## 11. Remaining limitations

- One architecture package per process (llama ↔ qwen35 switching requires a
  restart); replacement within a package works in-process.
- The historical intermittent worker-slice mismatch and the wider-module
  native SIGILL limitation were not reopened and remain documented as
  unresolved.
- The kv-cache/kv-cache-native include ordering requires the SmolLM2 package
  family to be included before the qwen35 family in a fresh process; the
  durable diagnostics suites keep the families in separate processes.
- `general.parameter_count` is absent from the recorded model files
  (reported as unknown).
- A cold libcc cache can leave ambient stack garbage at require time; the
  durable scripts purge both stacks (test hygiene, not engine behavior).
- No HTTP/OpenAI endpoints, no automatic tuning, no new kernels, no new
  architectures (Qwen4/vision excluded per scope).

## 12. Files

- `step2-documentation-errata.md` · `model-loading-design.md` ·
  `supported-model-matrix.md` · `execution-configuration.md` ·
  `api-server-readiness.md` · `process-lifecycle-validation.md` ·
  `REPORT.md`
- `architecture-selection-validation.json` · `cli-validation-results.json` ·
  `model-replacement-validation.json` · `numerical-parity-results.json` ·
  `regression-results.json` · `archive-integrity.json`
- `evidence/` — complete logit capture pairs (0.8B and 27B unified/legacy),
  CLI transcript, parity probe log, process-lifecycle demo record
- Engine: `src/model-load.fs` (+ `NA` contract additions in
  `src/architectures.fs`, package probes in `architectures/`), CLI changes
  in `tools/cli/cli.fs`, `tools/bench-pids.py`
- Durable tests: `tests/model-load-010a.fs`, `tests/model-load-qwen35-diag-010a.fs`,
  `tests/qwen35-load-010a.fs`, `tests/qwen27b-load-010a.fs`,
  `tests/gguf_synth.py`, `tests/test_model_load_010a.py`,
  `tests/test_qwen_loading_010a.py`, `tests/test_cli_loading_010a.py`,
  `tests/test_bench_pids_010a.py`

## 13. Getting-started (verified command sequence)

```sh
cd ~/dev/FORTHBrain
export FORTHBRAIN_LIBDIR="$PWD/build"
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
gforth-fast cli.fs
```

```text
fb> /load /path/to/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
fb> /workers 8
fb> /batch 8
fb> /max-tokens 8
fb> /temperature 0
fb> Hi
fb> /info
fb> /unload
fb> /load /path/to/Qwen3.8-27B-UD-Q8_K_XL.gguf
fb> /workers 10
fb> /max-tokens 16
fb> /thinking off
fb> Hi
fb> /quit
```

## 14. Duration and workspace

Active work from approximately 15:00 UTC to 21:00 UTC on 2026-12-07
(~6 hours including validation runs and the broad regression).
Temporary artifacts under `build/tmp/010a/` (gitignored): evidence promoted
into this archive; disposable probe scripts and logs identified in the
completion report.
