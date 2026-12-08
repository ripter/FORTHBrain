# 010A.1 — API server readiness: engine lifecycle guarantees

The purpose of this assignment was to make the engine's loading lifecycle and
information surface reliable foundations for a future standalone API server.
**No HTTP/SSE/OpenAI-compatible endpoint was implemented.** This document
states what a future server can rely on, engine-level, through
`forthbrain.fs` alone, independent of the interactive CLI.

## 1. The questions a server must answer

| Server question | Engine answer |
|---|---|
| Is a model loaded? | `fb-loaded?` (and `brain-open?`); both 0/1, safe in every state. |
| Which model is loaded? | `fb-model-config$`, `fb-model-architecture$`, `fb-model-name$`, `fb-model-quant$`, `fb-model-params`, `fb-model-bytes`, `fb-support-class$`, `fb-model-limitations$` — produced once at load, never empty while loaded, and never stale after an unload or failed load (010A.1). |
| Does a requested replacement pass pre-flight? | `fb-load-check ( path -- )` throws category-naming diagnostics or returns; it now also validates the complete required tensor layout of the validated configuration (F2). A passing check does not disturb the loaded model. |
| Did the replacement succeed? | `fb-load ( path max-seq -- )` — no throw = success; the previous model is released only after the pre-flight passes. |
| Did a failed replacement preserve the old model or leave the engine unloaded? | Pre-flight failure → previous model preserved (bit-identical live GGUF state, byte-identical logits afterwards). Swap-phase failure → clean unloaded state (`fb-loaded?` 0, information surface at its documented unloaded values). |
| Can generation proceed? | `fb-loaded?` + `fb-cache-valid?` + context words; generation words throw `engine: load a Brain first` when nothing is loaded. |
| Which execution configuration is active? | `fb-execution-kind`, `fb-profile$`, `fb-worker-count`, `fb-configured-workers`, `fb-batch-size`, `fb-last-effective-batch`, `fb-last-batch-fallback$`, and the ops surface (`arch-ops-info`) which now reports the live pool kernels, so the qualified strict-parity selection is observable in every form (F4). |

## 2. Information queries in every state

The public information words behave consistently across loaded, unloaded and
failed-loading states; none terminates the application (the previous abort of
`fb-support-class$` for the unloaded class is fixed). Full unloaded-state
semantics: `model-lifecycle-contract.md` §3.

## 3. Loading convention for the server

- Call `fb-load` directly (it performs its own pre-flight). Do not call
  `fb-load-check` first — a server path that wants a separate "would this
  load?" pre-check can use `fb-load-check` followed by `fb-load-swap`, but
  the ordinary path is one `fb-load` call, exactly one inspection
  (`fb-load-check-count` documents this).
- One engine process per active Brain: the one-architecture-package-per-
  process restriction is preserved and unchanged; replacement within a
  package works in-process (27B → 0.8B verified), cross-package requires a
  fresh process with the existing diagnostic.
- `tools/bench-pids.py` remains the process-ownership helper for
  server-side inference-process bookkeeping.

## 4. Error handling contract

- The **diagnostic string** (`error$` on the caught throw code) is the stable
  signal; Gforth's numeric throw codes are not stable across repeated caught
  failures and must not be mapped (010A.1 verifies the diagnostics are
  identical through every path). A server should map failure diagnostics (or
  the category prefixes like `model loading:`, `brain:`, `cgen:`) to its
  API error schema during the API assignment; the pre-flight categories are
  enumerated in `model-lifecycle-contract.md` §1.

## 5. Remaining gaps for the API assignment (unchanged scope)

- HTTP/SSE transport, request/response mapping, streaming, OpenAI-compatible
  formats.
- Multi-engine concurrency strategy (pool of engine processes vs. redesign).
- Stable numeric error-code map (superseded by the diagnostic contract per
  §4).

## 6. Scope honored

No HTTP, SSE, OpenAI-compatible endpoint, MCP, Brainware, GPU path, model
loader beyond the scoped lifecycle, new architecture, or removal of the
one-architecture-package-per-process restriction. No automatic tuning, no
new kernels, no general tensor library.
