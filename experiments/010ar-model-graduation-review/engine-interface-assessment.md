# 010A.R — Engine interface assessment for a future standalone API server

Scope: assess whether a future standalone OpenAI-compatible chat server can be
built on the 010A engine words without driving the interactive CLI. **The server
was not implemented.** Cross-architecture hot switching is explicitly not
required for the initial server.

## 1. Can a server load a supported model without the interactive CLI?

**Yes.** `fb-load ( path-a path-u max-seq -- )` is defined in `forthbrain.fs`
and needs no CLI state. Every 010A engine suite already calls it directly on
`forthbrain.fs`, and this review's independent suites did the same
(`build/tmp/010ar/scripts/indep-a-010ar.fs`,
`probe-replace-010ar.fs`, `probe-strict-010ar.fs`,
`probe-workingset-010ar.fs`). `src/model-load.fs` contains no terminal, keyboard
or chat-template code; architecture selection lives only there and in the
architecture packages.

The CLI's own contribution to loading is limited to path-name shortcuts
(`cli-resolve-path`), progress rendering, session-state retirement
(`act-restore`, `act-obs-free`, `chat-clear`, `cli-assistant-reset`) and the
`/strict` convenience wrapper. A server can supply its own equivalents.

## 2. Can a server obtain model metadata and capability information?

**Yes, with one gap (F1).** All information is produced once by the engine and
is available as plain stack values:

| Word | Stack | Content |
|---|---|---|
| `fb-support-class` | `( -- n )` | 1 supported / 2 experimental / 3 unsupported / 0 none |
| `fb-support-class$` | `( -- a u )` | `supported` / `experimental` / `unsupported` / `none` |
| `fb-model-config$` | `( -- a u )` | validated configuration id (`smollm2-135m`, `qwen35-0.8b`, `qwen35-27b`) |
| `fb-model-architecture$` | `( -- a u )` | GGUF `general.architecture` (`llama`, `qwen35`) |
| `fb-model-name$` | `( -- a u )` | GGUF `general.name` |
| `fb-model-params` | `( -- n )` | `general.parameter_count`, 0 when absent |
| `fb-model-quant$` | `( -- a u )` | tensor-type histogram (`f32=133 f16=94 q8_0=93`) |
| `fb-model-bytes` | `( -- n )` | engine working-set estimate (state + scratch + batch) |
| `fb-model-limitations$` | `( -- a u )` | documented limitations of the configuration |
| `fb-model-layers` / `-width` / `-vocab` / `-context` | `( -- n )` | dimensions |
| `fb-info` | `( -- )` | one-line human-readable dump of the above |

Capability information a server needs for chat is available:
`fb-chat-template`, `arch-package-chat-template` (catalog field),
`arch-package-capabilities` (catalog field), `fb-context-used`,
`fb-context-capacity`, `fb-cache-valid?`.

**Gap (F1):** the words are only correct while a model is loaded and the last
load succeeded. After a *failed in-process replacement* the identity strings
still describe the previously loaded model while `fb-loaded?` is false, and
`fb-support-class$` aborts the process. A server must therefore either
(a) never call the information words unless `fb-loaded?` is true — which is what
the CLI does — or (b) wait for the fix. Recommendation: fix the engine
(`fb-close` should clear the whole `ml-*` state; `(fb-open)` should not use
`brain-close nip throw`) and add a durable test for the failed-replacement
window.

## 3. Can a server configure execution?

**Yes.** All configuration words are engine-level and application independent:
`fb-use-portable` / `fb-use-native` / `fb-use-auto`, `fb-set-workers`,
`fb-set-batch-size`, `fb-set-state-reuse`, `fb-set-emit`, `fb-set-stream`,
`fb-use-precision` / `fb-use-reference`, `fb-profile$`, `fb-worker-count`, and
the sampling words (`fb-sampler-greedy`, temperature/top-k/top-p/seed).
Environment configuration (`FORTHBRAIN_WORKERS`, `FORTHBRAIN_BATCH_SIZE`,
`FORTHBRAIN_PORTABLE_CORE`, `FORTHBRAIN_LIBDIR`) is also honored at load time.

The qualified strict-parity kernels are reachable from a server through
`forthbrain-use-r002-strict` / `forthbrain-parallel-r002-strict` (runtime
`find-name`, since the words exist only after the native backend is loaded), or
through the CLI's `/strict` wrapper. Independent verification confirmed the
selection changes the live bindings and is byte-identical numerically
(see `REPORT.md` §2.3).

## 4. Can a server handle loading and initialization failures?

**Partially — this is the weakest area.**

| Failure class | Current behavior | Server-usable? |
|---|---|---|
| missing / unreadable file | throwable diagnostic, model preserved | yes |
| empty file | throwable diagnostic, model preserved | yes |
| invalid GGUF (magic / version / truncated) | throwable diagnostic, model preserved | yes |
| unknown architecture | throwable diagnostic, model preserved | yes |
| tokenizer mismatch | throwable diagnostic, model preserved | yes |
| unvalidated configuration | throwable diagnostic, model preserved | yes |
| cross-package request while loaded | throwable diagnostic, model preserved | yes |
| **degenerate file that passes pre-flight** (valid metadata, unusable tensors) | pre-flight **accepts**; swap fails with a low-level engine message (F2) | needs fixing or documenting |
| **initialization failure during a replacement** | loading state clean and recoverable, but the information words are stale and one aborts (F1) | needs fixing |
| **exception codes** | Gforth `throw` codes; not stable and partially corrupted by `brain-close nip throw` (the same failure yielded `-2081` via `fb-load` and `-2082` via `fb-open`) | **no — an error-code map is missing** |

A server needs a documented, stable mapping from load failure to an API error
schema. Today the only stable signal is the **diagnostic string** (`error$`),
not the numeric code. `api-server-readiness.md` already lists "Error-code
mapping to API error schema" as an open item; this review confirms it is a real
prerequisite and adds that the numeric codes must not be relied on.

## 5. Can a server manage the loaded-model lifecycle?

**Yes, for one model per process.** `fb-loaded?`, `fb-close`, `fb-reset`,
`fb-cache-valid?`, `fb-context-used` / `fb-context-capacity`, plus the
replacement path (`fb-load` over a loaded model) are all engine-level. Verified
independently: in-process replacement of a model with active generation state
clears the context (18 → 0), leaves the cache valid, and produces
byte-identical logits to a fresh baseline.

Cross-architecture switching requires a fresh process. `api-server-readiness.md`
already recommends one engine process per active Brain or a pool of engine
processes; both call `fb-load` directly. `tools/bench-pids.py` is available for
inference-process bookkeeping, and this review confirmed it never terminates a
process whose recorded identity does not match.

## 6. Genuinely missing engine interfaces for a minimal standalone server

Only two are genuinely missing; everything else exists.

1. **A stable, machine-readable load-failure classification.** Today a server
   must string-match diagnostics or trust unstable numeric `throw` codes. A
   minimal addition would be an engine word returning a small enumerated
   failure class (path / gguf-structure / architecture / tokenizer /
   configuration / package-conflict / initialization / resource) alongside the
   human diagnostic. This is the single most valuable missing interface.
2. **A "would this load?" contract that covers tensors.** `fb-load-check` is
   documented as the pre-flight for admission checks but does not validate
   tensor requirements for SmolLM2-135M or Qwen3.5-0.8B (F2). A server that
   uses it as an admission gate would admit files that cannot load.

Not missing, and not required for the initial server:

- HTTP/SSE transport, request/response mapping, streaming and OpenAI-compatible
  formats (deliberately out of scope).
- Multi-model concurrency (one engine process per Brain is sufficient).
- Cross-architecture hot switching (explicitly not required).
- Automatic tuning, new kernels, new architectures, Brainware.

## 7. Additional engine observations relevant to a server

- `fb-load` performs the pre-flight itself; a caller does not need to call
  `fb-load-check` first. The CLI does call it first (finding F10), so a
  `/load`-equivalent server path should call `fb-load` only.
- `fb-model-bytes` is an engine working-set estimate (state + scratch + batch
  scratch) and excludes the mmap'd weight file; a server reporting memory
  footprint must state which figure it means. The 27B figure is
  capacity-dependent (165,324,032 B at capacity 64; 425,410,560 B at 2048 —
  see finding F3).
- `general.parameter_count` is absent from all three recorded models, so
  `fb-model-params` is 0 and the CLI prints `params=unknown`. A server should
  treat 0 as "unknown", not "zero parameters".
- `fb-model-quant$` is a bounded 192-byte buffer and silently truncates
  (`ml-qappend` / `ml-cappend` drop over-long input). Current recorded models
  fit; a server should not assume the string is complete for arbitrary models.
- `fb-model-limitations$` is a bounded 512-byte buffer with the same truncation
  behavior.
- The 27B text trunk does not execute the trailing MTP block or the vision
  tensors; the limitation string states this. A server exposing a
  vision-capable model must not claim vision support from the catalog alone.
