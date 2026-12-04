# State Invalidation Matrix — Experiment 009I.4C

## 1. Automatic & Explicit Invalidation Matrix

All invalidation reuses the existing architecture validity machinery (`kv-sig` / `kv-valid` in `src/kv-cache.fs`, `q35-sig` / `q35r-sig` / `q35m-sig` in `src/qwen35-*.fs`, and `cgen` lifecycle hooks) rather than introducing a duplicate policy.

| Condition / Trigger | Existing Mechanism Reused | Gap Closed in 009I.4C | Expected Replay Behavior |
|---|---|---|---|
| Loading / unloading a Brain (`fb-open`, `fb-close`, `/load`, `/unload`) | `cgen-free`, `cgen-alloc`, `brain-gen-id +1`, `brain-map-addr` check | `cgen-logits-valid` cleared in `cgen-free` & `cgen-alloc` | `empty-state` (`reused=0`) |
| Starting a new conversation (`fb-reset`, `/new`, `chat-clear`) | `cgen-reset` -> `arch-reset` sets `used=0`; `cli-new-command` calls `chat-clear fb-reset` | `cgen-logits-valid` cleared & stats reset in `cgen-reset` | `empty-state` (`reused=0`) |
| Changing system prompt (`chat-system!`, `/system`) | `cli-system-command` calls `fb-reset`; direct `chat-system!` changes serialized prefix tokens | None needed; both `fb-reset` and token prefix comparison catch it | `empty-state` (via `/system`) or `prefix-mismatch` |
| Changing chat template / thinking / effort / preserve settings | `cli-thinking!` calls `fb-reset`; serializer changes serialized tokens | None needed; both `fb-reset` and prefix mismatch catch it | `empty-state` or `prefix-mismatch` |
| Template history rewriting (`qwen35-0.8b` strips `<think>\n\n</think>\n\n` on prior turn) | Exact token-by-token comparison against `arch-context-history` | Automatic suffix vs full-replay decision in `cgen-check-reuse` | `prefix-mismatch` -> full replay |
| Conversation history truncation / modification (`chat-pop`, edit earlier turn) | Token prefix comparison (`hlen > np` or `init-ids[i] != hist[i]`) | Handled by `cgen-check-reuse` | `prefix-mismatch` -> full replay |
| Replacing numerical `Defer` ops (`op-rmsnorm`, `op-silu-mul`, `op-matvec-*`, `op-attn-cached`, `op-ssm-*`, `op-bf16-prepare`, etc.) | `kv-sig-matches?` / `q35m-sig-matches?` | `cgen-logits-valid?` also checks `op-lm-head` when `L == np` | `state-invalidated` (or `logits-unavailable` if only `op-lm-head` changed and `L == np`) |
| Changing numerical profile (`fb-use-precision`, `fb-use-reference`, `/profile`) | `fb-use-reference` / `fb-use-precision` call `fb-reset` AND swap `Defer` ops | None | `empty-state` (or `state-invalidated` if low-level words used directly) |
| Changing backend (`fb-use-portable`, `fb-use-native`, `fb-use-auto`, `/portable`, `/native`) | Swaps `Defer` ops caught by `kv-sig` / `q35m-sig` | Added `pool-q8-kernel`, `pool-f16-kernel`, `pool-bf16-kernel` to `q35m-sig` | `state-invalidated` |
| Changing worker count (`fb-set-workers`, `/workers`) | Serial <-> parallel swaps `Defer` XTs (`op-matvec-*`, `op-ssm-*`); `cli-workers-command` calls `fb-reset` when invalid | Parallel -> parallel with identical kernel XTs is proven 0-byte-diff in 009I.4A so stays valid | `state-invalidated` on serial<->parallel; incremental reuse preserved across parallel counts |
| Applying / removing SmolLM2 activation interventions (`act-install`, `act-int-set`, `act-int-add`, `act-int-val!`, `act-int-clear`, `act-restore`) | `act-probe.fs` calls `act-invalidate-cache` -> `kv-invalidate` | None | `state-invalidated` |
| Applying / removing Qwen3.5 hooks (`q35-attn-gate-hook`, `q35-ffn-act-hook`, `q35r-conv-hook`, `q35m-layer-hook`) | `q35m-sig` / `q35-sig` / `q35r-sig` snapshot all 4 hook XTs | None | `state-invalidated` |
| Applying / removing `on-layer-done` (SmolLM2) | Not previously in `kv-sig` | `cgen-snapshot-hooks` / `cgen-layer-hook-matches?` tracks `on-layer-done` XT | `hook-changed` |
| Entering / returning from Forth REPL (`/forth` -> `chat-resume`) | `cli-forth` calls `fb-reset` on return | Conservative full reset covers arbitrary REPL mutations | `empty-state` |
| Non-zero starting position (`q35m-forward-last` / `model-forward-last` with `pos0 > 0`) | `q35m-pos0-v` | Added `arch-context-pos0` check in `cgen-check-reuse` | `nonzero-pos0` |
| Context capacity exhaustion | Pre-check in `cgen-from-tokens-incremental` before mutating state | Leaves valid state intact if rejected; smaller `max-new` still reuses | Request throws without corrupting state |
| Interrupted / failed generation (exception during prefill or decode) | `arch-prefill` / `arch-step` rollbacks | `cgen-from-tokens-incremental` / `cgen-from-tokens` / `cgen-continue` call `arch-invalidate` and `cgen-clear-logits-valid` on catch | `state-invalidated` on next turn |
| Reuse disabled (`fb-set-state-reuse false`, `/reuse off`, `FORTHBRAIN_STATE_REUSE=0`) | Explicit bypass | Checked first in `cgen-check-reuse` | `reuse-disabled` |

## 2. Mutable Policies That Cannot Be Automatically Detected

Because FORTHBrain executes native Forth words with direct memory access, the following mutations cannot be detected automatically by comparing XT pointers or GGUF mappings:

1. **Internal mutable variables inside a custom hook or `Defer` word:** If user code installs a custom `Defer` word (e.g. a parameterized `q35r-conv-hook` or custom `op-rmsnorm`) and later mutates a Forth `Variable` read by that word without changing the XT pointer, `q35m-sig-matches?` / `kv-sig-matches?` still sees the same XT. **Required contract:** Any caller mutating parameters read by an active intervention or custom kernel MUST explicitly call `fb-reset` or `arch-invalidate` (as `src/act-probe.fs` already does in `act-int-val!`, `act-int-add`, `act-int-clear`).
2. **Direct raw memory writes to `act-int-*` arrays or `kv-*`/`q35*` state buffers:** Bypassing `act-probe.fs` APIs or directly poking into `kv-k-base`, `q35-k-base`, `q35r-rec-base`, `q35r-conv-base`, or hyperparameters (`q35-eps`, `tb-eps`, `q35-rope-base`, `tb-freq`) cannot be observed by XT signatures. **Required contract:** Call `fb-reset` or `arch-invalidate` after raw memory edits; in the interactive CLI, `/forth` unconditionally calls `fb-reset` on `chat-resume` so REPL experimentation never leaves stale state.
3. **External modification of an already-mmapped GGUF file:** `brain-open` maps files read-only and tracks `brain-map-addr` and `brain-gen-id`. Mutating the underlying file on disk while mapped is outside the read-only Brain contract and requires `fb-close` + `fb-open`.

## 3. Intentionally Non-Invalidating Operations

- **Sampler changes (`fb-sampler-greedy`, `fb-sampler-prob`, `fb-seed`, `/temperature`, `/top-k`, `/top-p`, `/seed`):** Sampling operates strictly on output logits after the forward pass and does not alter KV, recurrent, or convolution state.
- **Parallel worker count changes between two parallel counts (`Nw1 > 1` -> `Nw2 > 1`) when kernel XTs are unchanged:** Proven 0-byte-diff in Experiment 009I.4A (`pool-gemv-*`, `pool-ssm-delta`, `pool-ssm-conv`), so `kv-sig` / `q35m-sig` remain valid.
- **SmolLM2 `op-lm-head` replacement when `L < np`:** `op-lm-head` does not affect KV slots `0..L-1`, so suffix prefill (`L..np-1`) can safely reuse KV while computing final logits with the new `op-lm-head`. When `L == np` (`new_prompt == 0`), `cgen-logits-valid?` compares `op-lm-head` against `cgen-saved-lm-head` and triggers `logits-unavailable` full replay if `op-lm-head` changed.
