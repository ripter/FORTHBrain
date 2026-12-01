# Experiment 007C — Conservative Cache-Validity Policy

Because FORTHBrain allows interactive replacement of live neural operations inside a running Gforth session, cached keys and values generated under one set of neural definitions must never be silently mixed with new tokens executed under different neural definitions.

## 1. Tracked Neural Configuration Signature (`kv-sig`)

On `kv-alloc` and `kv-reset`, FORTHBrain snapshots `brain-map-addr` plus an **11-cell configuration signature** of all cache-affecting neural execution tokens:

1. `action-of matvec-q4-q8` (and active worker kernel `job-kernel-xt @`)
2. `action-of op-matvec-q4_1` (and active worker kernel `pool-q41-kernel @`)
3. `action-of op-quant-q8_0`
4. `action-of op-quant-q8_1`
5. `action-of op-rmsnorm`
6. `action-of op-rope`
7. `action-of op-silu-mul`
8. `action-of op-attn-cached`
9. `action-of op-transformer-block-cached`

Every incremental step (`model-cached-step`, `model-cached-prefill`, `cgen-continue`) checks `?kv-valid`:
- If `brain-open?` is false or `brain-map-addr` changed → **rejected immediately**.
- If `kv-valid` was cleared via `kv-invalidate` → **rejected immediately**.
- If ANY of the 11 tracked neural XTs differs from `kv-sig` → `kv-valid` is cleared to `0` and the step is **rejected immediately** until the user calls `kv-reset` or `kv-rebuild`.

## 2. Operations Permitted Without Cache Invalidation

The following operations NEVER write to or depend on cached K/V internals and are intentionally excluded from `kv-sig`:
- **Token selection & sampling**: `op-select-token`, `rng-uniform`, `sampler-seed`, `samp-temp`, `samp-top-k`, `samp-top-p`.
- **Output vocabulary projection**: `op-lm-head`, `op-matvec-q8_0` (e.g., switching `model-parallel-lmhead-on` / `1T` LM head does not affect layer K/V!).

Consequently, users can prefill a prompt once and run greedy, temperature/top-k/top-p, or custom `op-select-token` experiments directly against the cached state with **zero unnecessary cache rebuilds** (verified in `cache-lifecycle-results.json` and `repl-transcript.txt`).

## 3. Explicit Limitations & User Responsibilities

An execution-token snapshot **cannot detect every possible Forth behavioral mutation**:
- If a user keeps the exact same XT installed in a deferred word while mutating an internal `Variable`/`FVariable` that the word reads (e.g. changing a custom intervention scale factor variable in place), or redefines a subordinate word called indirectly, `kv-sig-matches?` will still return true.
- **User responsibility**: whenever mutating internal parameters or subordinate state that affects K/V computation outside the deferred-word replacement interface, users must explicitly call `kv-invalidate` followed by `kv-reset` or `kv-rebuild`.

## 4. Relationship Between Uncached and Cached Deferred Words

- `op-rmsnorm`, `op-quant-q8_0`, `op-quant-q8_1`, `matvec-q4-q8`, `op-matvec-q4_1`, `op-rope`, `op-silu-mul`, `op-lm-head`, `op-matvec-q8_0`, `op-select-token`, `rng-uniform` are **shared** by both uncached and cached paths.
- `op-attn` and `op-transformer-block` apply **only** to uncached multi-token execution; cached incremental execution uses `op-attn-cached` and `op-transformer-block-cached`. Changing `op-transformer-block` does NOT alter cached execution (users targeting cached execution replace `op-transformer-block-cached`).
