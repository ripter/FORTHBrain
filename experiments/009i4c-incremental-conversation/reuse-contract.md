# Exact-Prefix Reuse Contract — Experiment 009I.4C

## 1. Scope

Incremental conversation state reuse operates at the shared engine layer (`src/generate-cached.fs`, `src/architectures.fs`, `forthbrain.fs`) so the CLI and future applications (e.g. HTTP servers or embedded callers) share identical semantics without duplicating state logic.

Out of scope by design: partial-prefix rollback, recurrent-state snapshots/checkpoints, speculative reuse, approximate token matching, batched GEMM prefill, or cross-session caching.

## 2. Public Engine Interface (`forthbrain.fs` & `src/generate-cached.fs`)

- **Incremental entry point:** `fb-generate-tokens-incremental ( ids n max-new -- n-gen )` -> `cgen-from-tokens-incremental`.
  - Existing `fb-generate-tokens` (`cgen-from-tokens`) remains **explicit forced full replay** for backwards compatibility and controlled benchmark comparisons.
- **Runtime toggle & environment control:**
  - `fb-set-state-reuse ( flag -- )` (rejects while `cgen-busy` is non-zero via `?fb-configurable`).
  - `fb-state-reuse? ( -- flag )` (default: `true`).
  - Environment variable `FORTHBRAIN_STATE_REUSE`: `"0"` or `"off"` disables reuse at startup; `"1"` or `"on"` enables it.
- **Observability accessors (updated on every `fb-generate-tokens`, `fb-generate-tokens-incremental`, `fb-continue`):**
  - `fb-last-prompt-tokens ( -- n )`: total serialized prompt tokens `np`.
  - `fb-last-reused-tokens ( -- n )`: committed prefix tokens `L` reused without recomputation (`0` on full replay).
  - `fb-last-new-prompt-tokens ( -- n )`: newly prefilled prompt tokens `np - L` (`np` on full replay).
  - `fb-last-full-replay? ( -- flag )`: `true` if full replay occurred, `false` if incremental reuse succeeded.
  - `fb-last-replay-reason ( -- code )` and `fb-last-replay-reason$ ( -- a u )`:

| Code | Constant | String | Meaning |
|---:|---|---|---|
| `0` | `CGEN-REPLAY-NONE` | `"none"` | Incremental reuse succeeded |
| `1` | `CGEN-REPLAY-FORCED` | `"forced"` | Caller invoked forced full replay (`fb-generate-tokens` / `cgen-from-tokens`) |
| `2` | `CGEN-REPLAY-DISABLED` | `"reuse-disabled"` | Reuse disabled via `fb-set-state-reuse` or `FORTHBRAIN_STATE_REUSE=0` |
| `3` | `CGEN-REPLAY-EMPTY` | `"empty-state"` | No committed tokens in state (`arch-context-used == 0`) |
| `4` | `CGEN-REPLAY-INVALID` | `"state-invalidated"` | `arch-cache-valid?` is false or history/length inconsistent |
| `5` | `CGEN-REPLAY-POS0` | `"nonzero-pos0"` | Cached sequence starts at non-zero `pos0` (e.g. `arch-forward-last`) |
| `6` | `CGEN-REPLAY-PREFIX-MISMATCH` | `"prefix-mismatch"` | `L > np` or `init-ids[0..L-1] != arch-context-history[0..L-1]` |
| `7` | `CGEN-REPLAY-LOGITS-STALE` | `"logits-unavailable"` | `L == np` (0 suffix tokens) but cached `cgen-logits-buf` is missing/stale |
| `8` | `CGEN-REPLAY-HOOK-CHANGED` | `"hook-changed"` | `on-layer-done` XT changed since state was populated |

## 3. Architecture Contract Extensions (`src/architectures.fs`)

- `Defer arch-invalidate ( -- )`: explicitly marks persistent model/KV/recurrent state invalid without freeing buffers (`kv-invalidate` for SmolLM2, `q35m-invalidate` for Qwen3.5, no-op for fixture).
- `Defer arch-context-pos0 ( -- n )`: returns starting position offset (`q35m-pos0` for Qwen3.5, `0` for SmolLM2 and fixture).

## 4. Exact-Prefix Reuse Algorithm (`cgen-from-tokens-incremental`)

Given `( init-ids np maxn )`:

1. **Pre-validation (non-destructive):** Verify `?cgen-ready`, `cgen-busy == 0`, `np >= 1`, `maxn >= 0`, `np + max(0, maxn - 1) <= arch-context-capacity`, and every `init-ids[i]` in `[0, arch-model-vocab)`. Any rejection leaves existing cached state intact.
2. **Determine committed state (`cgen-check-reuse`):**
   - Check `cgen-reuse-on @ <> 0`, else `(0, CGEN-REPLAY-DISABLED)`.
   - Check `arch-cache-valid?`, else `(0, CGEN-REPLAY-INVALID)`.
   - Check `arch-context-pos0 == 0`, else `(0, CGEN-REPLAY-POS0)`.
   - Query `arch-context-history -> ( hist, hlen )`. Require `hlen == arch-context-used`, else `(0, CGEN-REPLAY-INVALID)`. If `hlen <= 0` or `hist == 0`, return `(0, CGEN-REPLAY-EMPTY)`.
   - Check `cgen-layer-hook-matches?` (`on-layer-done` XT unchanged), else `(0, CGEN-REPLAY-HOOK-CHANGED)`.
   - Check `hlen <= np` and `init-ids[0..hlen-1] == hist[0..hlen-1]`, else `(0, CGEN-REPLAY-PREFIX-MISMATCH)`.
   - If `hlen == np`: verify `cgen-logits-valid?` (`cgen-logits-valid @ <> 0`, `cgen-logits-len == hlen`, `cgen-logits-gen == brain-gen-id`, and `op-lm-head` XT matches `cgen-saved-lm-head`). If valid, return `(hlen, CGEN-REPLAY-NONE)`; otherwise return `(0, CGEN-REPLAY-LOGITS-STALE)`.
   - Otherwise (`hlen < np`), return `(hlen, CGEN-REPLAY-NONE)`.
3. **Execute prefill:**
   - Clear `cgen-pending-tok = -1` (any previously un-committed pending token is either present in `init-ids[hlen..]` or superseded by full replay).
   - If `reason != CGEN-REPLAY-NONE`: clear `cgen-logits-valid`, call `arch-reset`, snapshot hooks, and execute `init-ids np cgen-logits-buf arch-prefill`.
   - Else if `np - hlen > 0`: clear `cgen-logits-valid`, execute `init-ids hlen cells + (np - hlen) cgen-logits-buf arch-prefill` (advancing positions `hlen .. np-1` without touching slots `0 .. hlen-1`).
   - Else (`np == hlen`, `cgen-logits-valid?` true): `0 cgen-prefill-us !`, reuse `cgen-logits-buf` directly.
   - Mark `cgen-mark-logits-valid` after prefill.
4. **Execute decode:** Run `maxn true (cgen-decode-loop)`. Mark `cgen-mark-logits-valid` on clean completion.
5. **Failure safety:** Any exception thrown during `arch-prefill` or `(cgen-decode-loop)` immediately invokes `arch-invalidate`, clears `cgen-logits-valid`, resets `cgen-pending-tok = -1` and `cgen-busy = 0`, and re-throws so partial/interrupted state can never be reused on a subsequent turn.

## 5. Correctness Criterion

When both incremental execution and forced full replay run the same deterministic numerical operations on the same token sequence (with greedy sampling or identical teacher-forced suffixes):
- Final hidden states, vocabulary logits, attention KV entries (`0..used-1`), KV positions, recurrent matrices, convolution histories, `fb-context-used`, `fb-context-history`, and sampled token IDs must be **byte-identical** (`0` differing bytes).
- On exact-prefix turns with `new_prompt = np - L`, forward block evaluations during prefill must equal `new_prompt * n_layer` (zero forward passes on reused prefix tokens `0..L-1`).
