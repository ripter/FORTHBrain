# R003.D.3 — Metal Incremental State Compatibility Contract

## Why Reuse Was Previously Disabled

In R003.B/C, R003.D.1, and R003.D.2, incremental conversation-state reuse was
unconditionally disabled in Metal mode at three points:

1. `forthbrain.fs` (`fb-apply-backend`, case `3`) forced `0 cgen-reuse-on !`.
2. `forthbrain.fs` (`fb-set-state-reuse`) threw an error whenever `fb-config @ 3 =`
   and the caller passed a nonzero flag.
3. `tools/server/api.fs` (`api-apply-exec-config`) forced `0 fb-set-state-reuse`
   when `cfg-backend @ 3 =`.

This was conservative while Metal was un-qualified for batched prefill and lacked
explicit execution-mode/kernel/quiescence checks in the Qwen3.5 state signature.

## Qualified Reuse Contract

FORTHBrain reuses the existing CPU persistent-state architecture
(`src/generate-cached.fs`, `src/qwen35-model.fs`, `src/qwen35-block.fs`,
`src/qwen35-recurrent.fs`) with **no parallel Metal conversation-state subsystem**.

All mutable neural state (KV cache, DeltaNet recurrent state, convolution history,
committed token IDs, pending-token boundary) remains on the CPU and separate from
immutable model weights and persistent Metal weight buffers.

A Metal-generated evaluated prefix `hist[0..hlen-1]` may be reused for a new prompt
`ids[0..np-1]` **only when every condition below holds**:

1. **Reuse enabled (`cgen-reuse-on <> 0`)** — otherwise `reuse-disabled`.
2. **Valid model & block state (`arch-cache-valid?`)**:
   - `q35m-ready?` (Brain open, matching `brain-map-addr` and `brain-gen-id`).
   - `q35m-sig-matches?`, `q35-sig-matches?`, `q35r-sig-matches?` match:
     - All active op tokens and resolved forwarder targets (including F-1 protections:
       kernel contract records, capabilities, tiers, qualifications, `kernel-contract-profile`,
       `pool-partition-identity`, `pool-partition-compat-nw`).
     - Grouping hooks (`op-proj-group-begin`, `commit`, `wait`, `abort`).
     - Backend compatibility hooks (`op-backend-state-ok?`, `op-backend-exec-id`,
       `op-backend-reuse-ok?`).
     - Backend execution identity scalar `op-backend-exec-id` (`mt-exec-id` hashing
       readiness, active flag, `grouped`/`sync` mode, `b1`/`b4` kernel, device, and
       both pipeline handles).
   - `q35-kv-valid?`, `q35r-valid?`, and `q35m-lengths-consistent?`.
   - `op-backend-state-ok?` (`mt-state-quiescent?`): Metal initialized & active,
     `mt-grp-state = 0`, `mt-grp-handle = 0`, `mt-grp-depth = 0`,
     `metal-live-groups = 0`, and `mt-weight-gen == brain-gen-id`.
3. **Backend reuse qualification (`op-backend-reuse-ok?` → `mt-reuse-qualified?`)**:
   - `mt-state-quiescent?` holds.
   - `arch-config-id` equals `"qwen35-0.8b"`.
   - Default kernel `b1` is selected (`mt-use-b4 = 0`); `b4` is diagnostic-only and
     falls back with `backend-unqualified`.
   - Active profile is `TIER-METAL-FUSED2-EXP`.
   - `q35m-ops-batch-compatible?` passes (live `op-matvec-q8_0`/`op-matmul-q8_0`,
     `f16`, `bf16`, `f32`, `quant-batch` match qualified contract records).
   - *Note:* `q35m-ops-batch-compatible?` is intentionally called in `cgen-check-reuse`,
     **never** inside `q35m-sig-matches?`, preserving F-1's guarantee that reading
     the signature does not alter `contract-gate-fail-code`.
4. **Zero base position (`arch-context-pos0 = 0`)** — otherwise `nonzero-pos0`.
5. **Non-empty history & matching layer hook** — otherwise `empty-state` / `hook-changed`.
6. **Exact token prefix (`hlen <= np` and `ids[0..hlen-1] == hist[0..hlen-1]`)** —
   otherwise `prefix-mismatch`.
7. **For `hlen == np`, valid logits (`cgen-logits-valid?`)** — otherwise `logits-unavailable`.

## Transition & Invalidation Policy

| Transition | Mechanism | Outcome |
|---|---|---|
| Native CPU ↔ Metal | `op-matvec-q8_0`, `op-matmul-q8_0`, `kernel-contract-profile`, `op-backend-exec-id`, hooks | Invalidated (`state-invalidated`); fresh replay |
| Portable CPU ↔ Metal | Same + `contract-clear-metal-profile` + `op-backend-hooks-reset` | Invalidated (`state-invalidated`); fresh replay |
| Grouped ↔ Sync Metal | `mt-exec-id` + `op-proj-group-*` | Invalidated (`state-invalidated`); fresh replay |
| `b1` ↔ `b4` kernel | `mt-exec-id`; `mt-reuse-qualified?` rejects `b4` | Transition: `state-invalidated`; repeat `b4`: `backend-unqualified` |
| Profile cleared / wrong | `kernel-contract-profile` in signature + `mt-reuse-qualified?` | Transition: `state-invalidated`; repeat: `backend-unqualified` |
| Custom/unqualified Q8_0 op | `op-matvec-q8_0`/`op-matmul-q8_0` in signature + `q35m-ops-batch-compatible?` | Transition: `state-invalidated`; repeat: `backend-unqualified` |
| Batch size `1 ↔ 2 ↔ 4 ↔ 8 ↔ 16 ↔ 32(eff=1)` | Same `b1` fused2 2D grid arithmetic | **Compatible — reused**; verified byte-identical (`max_abs_diff = 0.0`) |
| Sampling param / seed change | Not part of neural state | **Compatible — reused** without invalidation |
| GPU fault / CPU exception / cancel | `q35m-invalidate` calls `op-proj-group-abort`, drains GPU, clears valid flags | Invalidated (`state-invalidated`); fresh replay |
| Model close / replacement | `fb-close` drains groups & frees weight buffers; `brain-gen-id` advances | Full isolation across models |

## Serialization Caveat

The native `qwen35-0.8b` GGUF template strips `<think>\n\n</think>\n\n` from historical
assistant turns once a new user message arrives. That legitimately alters the serialized
token prefix on Turn 2+, so FORTHBrain properly reports `prefix-mismatch` and replays.
Prefix-preserving multi-turn reuse is available without changing default model policy
via `--chat-serializer qwen38-27b --thinking off --preserve on` (server) or
`METAL_CHAT_SERIALIZER=qwen38-27b FORTHBRAIN_THINKING=off FORTHBRAIN_PRESERVE=on` (CLI).
