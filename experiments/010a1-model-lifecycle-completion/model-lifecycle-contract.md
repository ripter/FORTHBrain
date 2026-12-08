# 010A.1 — Model lifecycle and information contract

Authoritative engine behavior after this assignment. Engine-level, application
independent: the interactive CLI and a future standalone API server observe the
same guarantees through `forthbrain.fs` alone.

## 1. Loading interface

| Word | Effect |
|---|---|
| `fb-load-check ( path-a path-u -- )` | Full pre-flight: path resolution, GGUF structural parse, architecture identification, package compatibility, tokenizer compatibility, configuration classification, and — 010A.1 — the **complete required tensor layout** of the validated configuration (presence, dimensions, supported formats), evaluated on a scratch mapping. Throws on failure; an already-loaded model is **never disturbed**. |
| `fb-load ( path-a path-u max-seq -- )` | The complete unified load: `fb-load-check` then the swap. The previous Brain is released only after the pre-flight passes. A swap-phase failure (resource/allocation/backend) leaves a clean unloaded state with the original diagnostic. |
| `fb-load-swap ( path-a path-u max-seq -- )` | The check-free swap half. **Contract: the candidate must have passed `fb-load-check`.** `fb-load` = `fb-load-check` + `fb-load-swap`, so direct callers of `fb-load` never skip validation. The CLI uses check + swap so ordinary `/load` performs the requested validation exactly once (see `fb-load-check-count`). |
| `fb-load-check-count ( -- n )` | Number of completed scratch inspections since process start. One `fb-load-check` = 1; `fb-load` = 1; a CLI `/load` = 1. Instrumentation for admission accounting and tests. |
| `fb-open ( path-a path-u max-seq -- )` | Legacy loader (no pre-flight). Retained for compatibility; failures follow the same clean-unloaded rule. |

Pre-flight rejects (each with a category-naming diagnostic): missing/unreadable
files, empty files, invalid GGUF structure, unknown architectures, tokenizer
mismatches, unvalidated configurations, cross-package requests while loaded,
and — 010A.1 — files whose validated configuration metadata is not backed by
the required tensor layout.

Swap-phase failures that structural pre-flight cannot predict (e.g. memory
allocation, backend availability, out-of-range `max-seq`) leave the engine
cleanly unloaded with the diagnostic of the original failure.

## 2. Loaded-state information surface

Published once by the engine after a successful load (`ml-record-loaded`),
never re-inspected by callers:

| Word | Loaded value |
|---|---|
| `fb-loaded?` | 1 |
| `brain-open?` | 1 |
| `fb-support-class` | 1 supported / 2 experimental / 3 unsupported |
| `fb-support-class$` | `supported` / `experimental` / `unsupported` |
| `fb-model-config$` | validated configuration id (`smollm2-135m`, `qwen35-0.8b`, `qwen35-27b`) |
| `fb-model-architecture$` | GGUF `general.architecture` |
| `fb-model-name$` | GGUF `general.name` |
| `fb-model-quant$` | tensor-type histogram |
| `fb-model-limitations$` | documented limitations of the configuration |
| `fb-model-params` | `general.parameter_count` (0 = absent → "unknown") |
| `fb-model-bytes` | engine working-set estimate (state + scratch + batch scratch); **capacity-dependent**; excludes the mmap'd weight file |

## 3. Unloaded-state semantics (010A.1)

After `fb-close` or any failed swap, every information word reports the
documented unloaded state:

| Word | Unloaded value |
|---|---|
| `fb-loaded?` | 0 |
| `brain-open?` | 0 |
| `fb-support-class` | 0 |
| `fb-support-class$` | `none` |
| `fb-model-config$` / `-architecture$` / `-name$` / `-quant$` / `-limitations$` | empty string (len 0) |
| `fb-model-params` | 0 |
| `fb-model-bytes` | 0 |

Guarantees:

- Identity strings never describe a previously unloaded model.
- **None of the information words terminates the application.** (The
  historical abort — `fb-support-class$` crashing with "Invalid memory
  address" for class 0 under Gforth 1.0.2's `case` semantics — is fixed; the
  same latent pattern in `arch-batch-fallback$`, `cgen-replay-reason$`,
  `cli-prog-label` and `cli-stop-kind$` is fixed.)
- Queries are consistent across loaded, unloaded and failed-loading states.
- `fb-close` publishes this state through `fb-model-info-reset ( -- )`.

## 4. Failure reporting

- The failure diagnostic (`error$` on the caught throw code) is the stable
  contract and always represents the original failure: the swap clauses
  preserve the throw code with the `>r … r> throw` pattern (no `nip`,
  no stack residue confusion).
- Gforth's **numeric** throw codes are NOT stable across repeated caught
  failures in one process (observed window e.g. -2081/-2082/-2083 for the
  same failure); `error$` remains accurate. A server must map diagnostics,
  not codes.

## 5. Engine usability after failure

- After a failed pre-flight: the previous model, its conversation and its
  classification are fully preserved (bit-identical live GGUF state).
- After a failed swap: the engine is unloaded and immediately usable for
  further `fb-load` requests (repeated failure and recovery verified 3× in
  one process; generation after recovery is byte-identical to a fresh
  baseline).
- Same-package replacement (including 27B → 0.8B) and normal unloading
  behave as before.

## 6. Unknown execution configuration

Beyond loading, the server-relevant state words remain: `fb-execution-kind`,
`fb-profile$`, `fb-worker-count`, `fb-configured-workers`, `fb-batch-size`,
`fb-last-effective-batch`, `fb-last-batch-fallback$` (all with documented
unloaded/zero values), and the `/ops`-equivalent engine surface
(`arch-ops-info`, extended in 010A.1 to report the live pool kernels). Which
execution configuration is active is observable through these words without
the CLI.

## 7. Invariants preserved

- One architecture package per process (cross-package load requires a
  restart); replacement within a package works in-process.
- The numerical kernels, contract architecture and execution defaults are
  untouched; loading produces byte-identical logits to the archived 010a
  paths.
