# R003.F.4B Handoff — Next GPU-Resident Operations

## 1. Where R003.F.4A Leaves Us (Qwen3.8-27B, `auto`, `graph=1`)

After fusing the 6-op Q8_0 FFN chain inside `gx-ctx`, the remaining `177` blocking command-buffer waits/token and `2,853.4 ms` (`178.3 ms/tok`) over `decode16_net` break down as:

- **Remaining true sync overhead:** `715.5 ms` (`25.1%` of decode wall, `177 × ~253 µs/tok`).
- **Remaining GPU active:** `1,497.2 ms` (`52.5%`).
- **Remaining CPU work outside waits:** `~640.7 ms` (`22.5%`), dominated by:
  - Full-attention Q/K/V BF16 projections (`auto` keeps small `attn_k/v` & `B<16` `attn_q` on CPU), RoPE, KV cache append, and GQA attention (which scales **linearly** on decode and **quadratically** on prefill: `137 -> 23,109 ms`!).
  - DeltaNet causal conv1d + recurrent state update (`~9.8 ms/tok` decode, `734 ms` on `card185` prefill).
  - Per-layer `residual_add` + `rmsnorm` boundaries (`128` pairs/token on 27B).

## 2. Recommended Next Integration Order (Using `gx-ctx` Directly)

### Priority 1 — `residual_add + rmsnorm_f32_exact` (Eliminates Inter-Block Host Boundaries)
- **Why first:** Simple, exact, zero state complexity, directly removes the CPU round-trip between `ffn_down` and the next block's `attn_norm` **and** between `attn_output` / `ssm_out` and `post_attention_norm`!
- **Wait reduction potential:** Up to **`−128` waits/tok** when chained into adjacent projection groups (dropping `27B auto` from `177` toward **`~49–65` waits/tok**).
- **Exact contract:** Binary64-accumulator RMSNorm kernel matching `op-rmsnorm` bit-for-bit, reusing `gx-ctx` arena slots and `MTLBarrierScopeBuffers` hazard tracking.

### Priority 2 — GPU-Resident `conv1d + DeltaNet` Recurrence (48/64 Trunk Layers on 27B)
- **Why second:** Eliminates the `48 × 2 = 96` waits/tok currently split across DeltaNet pre-projections (`attn_qkv/gate/beta/alpha`) and `ssm_out`, plus removes `~9.8 ms/tok` CPU decode and `~734 ms` CPU prefill (`card185`).
- **State ownership:** Move Tier-2 DeltaNet recurrent state + conv1d ring buffers into per-context `gx-ctx` ownership (see [`BUFFER-STATE-OWNERSHIP.md`](BUFFER-STATE-OWNERSHIP.md)), preserving `mt-state-quiescent?` and reset/invalidation semantics.

### Priority 3 — GPU-Resident Full Attention + KV Cache + RoPE (Fixes Long-Context Scaling!)
- **Why third:** Milestone 3 proved CPU KV-attention is the **sole true long-context scaling bottleneck** (`42 -> 706 ms` over 16 decode tok; `137 -> 23,109 ms` prefill across `ctx=64..1,315`).
- **Benefit:** Eliminates the remaining `32` waits/tok on full-attention blocks and flattens long-context prefill/decode latency dramatically.

### Priority 4 — Command-Buffer Coalescing & `qdelay` Mitigation
- Milestone 3 showed cold/idle `qdelay` hysteresis causes transient `2×` cliffs (`qdelay` jumping `100 -> 500+ µs`). Reducing command buffers per token from `177` down to **`~1–4`** per token (once Priorities 1–3 keep the residual stream GPU-resident) shrinks total queue-start exposure by **~45×–177×**.

### Priority 5 — Separate Independent Review of Relaxed BF16 Contracts
- R003.F.4A intentionally kept strict `TIER-FUSED2` BF16 certified-EFT intact. Relaxing BF16 precision (e.g., FP32/BF16-MMA or `dd_exp`) belongs in a separate, explicitly authorized precision-contract assignment once the execution-graph overhead is out of the way.

## 3. Qualification Template for Each R003.F.4B Op Chain

Reuse R003.F.4A's exact harness verbatim:
1. Bit-exact kernel check under `MTL_DEBUG_LAYER=1` (`qualify-exec-ops.fs` pattern).
2. `0/248,320` logit diffs across `B=1..32`, partial batches, seeded sampling, incremental continuation, edited history, mode switches, and overflow recovery (`verify_numerical_r003f4a.py`).
3. Targeted observation/intervention split test (`run_act_intervention.py`) proving Forth hooks remain non-bypassable with `+1` sync only.
4. Full `MTL_DEBUG_LAYER=1` fault injection including `group_barrier` (`run_lifecycle_r003f4a.py`).
5. Rotated sequential benchmarks + non-wrapping `eff_b=32` profile (`recalc_summary.py`).
