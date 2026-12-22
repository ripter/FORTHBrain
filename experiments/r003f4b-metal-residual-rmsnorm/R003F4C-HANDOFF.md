# R003.F.4C Handoff — Next Milestone Recommendations

## 1. Where R003.F.4B Leaves the Architecture

R003.F.4B completed the residual, strict RMSNorm, cross-layer connection, and final-head GPU integration across `gx-ctx`:

- **Blocking waits hit the exact CPU-island floor:**
  - **Qwen3.8-27B:** **`65` waits/token** (`auto` and `strict`), down from `177 / 193` in R003.F.4A (`−112 / −128` waits/tok) and `241 / 257` in R003.F.3B.
  - **Qwen3.5-0.8B:** **`27` waits/token**, down from `49` in R003.F.4A (`−22`) and `68` in R003.F.3B.
- **Zero remaining inter-layer host round-trips on 27B:** Every `attn_output / ssm_out -> residual_add_1 -> post_attention_norm -> FFN -> residual_add_2 -> next attn_norm -> pre-projections` sequence executes inside a **single** `MTLCommandBuffer`, and `blk.63 -> output_norm -> output.weight` executes inside a single final `MTLCommandBuffer`.
- **Decode throughput:** Qwen3.8-27B `auto` decode reached **`6.06 tok/s`** (`w3_short`, `+9.2%` vs 4A, `+49.6%` vs CPU R002), **`5.89 tok/s`** (`card185`, `+8.7%` vs 4A), **`5.50 tok/s`** (`long512`, `+7.6%` vs 4A), **`4.64 tok/s`** (`long1200`, `+5.0%` vs 4A). Qwen3.5-0.8B Metal decode improved **`+11.1%` to `+11.9%`** vs 4A across all workloads (`43.77–49.96 tok/s`).
- **True sync overhead cut by more than half on 27B decode:** `688.4 -> 329.8 ms` (`−52.1%` vs 4A in `auto`), `707.2 -> 280.3 ms` (`−60.4%` vs 4A in `strict`). GPU utilization during `27B strict` decode rose from `67.6%` (4A) to **`80.9%`** (4B).

---

## 2. Exact Remaining Bottlenecks (Measured in `PROFILE-ANALYSIS.md`)

On Qwen3.8-27B `graph=2`, the **65 remaining blocking waits per token** come from exactly three sources:

1. **48 Linear / Gated DeltaNet CPU Islands (48 of 65 waits, 73.8% of remaining syncs):**
   - Depthwise Conv1D (`k=4`, `d=10,240`), SiLU, L2 norm, recurrent Gated DeltaNet state update (`n_v=48`, `d_k=128`, `d_v=128`), and gated output RMSNorm (`ssm_norm`).
   - Accounted for **`154–161 ms`** of CPU time per 16 decode steps and **`~738 ms`** on `card185` 166-token prefill.
2. **16 Full-Attention CPU Islands (16 of 65 waits, 24.6% of remaining syncs):**
   - Per-head `attn_q_norm` / `attn_k_norm`, RoPE, KV cache append, causal GQA (`48 Q heads`, `4 KV heads`, `hd=256`), and sigmoid attention output gate.
   - At short context (`166t`), CPU attention is `~15 ms / 16 decode`, **but scales linearly with sequence length** (`long1200` prefill drops from `25.04 -> 18.01 tok/s` and decode from `5.89 -> 4.64 tok/s`).
3. **1 Final Host Sampling Wait (1 of 65 waits):** Irreducible host boundary (`output.weight -> CPU greedy/prob sampler`).
4. **Two Secondary Findings Discovered in R003.F.4B:**
   - **Strict GPU RMSNorm `B=32` straggler penalty (`d=5,120`):** Because Apple GPUs lack native FP64, the `~4.5%` per-row Stage 3 left-to-right binary64 fallback fires on `~75%` of `B=32` RMSNorm dispatches (`1 - 0.955^32`), adding `~656 ms` of GPU time on `card185` prefill (`26.14 -> 25.04 tok/s`, `−4.2%` vs 4A).
   - **Qwen3.5-0.8B F16 projections:** 18 `ssm_out`, 5 FFN blocks (`1, 2, 3, 15, 23`), 36 `ssm_alpha/beta`, and tied `token_embd.weight` are F16 and remain CPU-bound (leaving 27 waits/tok on 0.8B).

---

## 3. Recommended Next Milestone: R003.F.4C — GPU-Resident Gated DeltaNet & Conv1D (48 Linear Layers)

**Why DeltaNet/Conv1D first (before Full Attention / KV Cache):**

1. **Removes 48 of the 64 interior waits (75% of all remaining interior syncs):**
   - `27B` waits/token would drop from **`65 -> 17`** (`16` full-attention islands + `1` final sampler), fusing 3 consecutive linear layers (`blk.4k`, `blk.4k+1`, `blk.4k+2`) directly into the surrounding full-attention layer inside **one continuous 4-layer GPU command buffer**!
   - Eliminates `~75%` of the remaining `330 ms` decode true sync overhead (`~245 ms / 16 tok`) **and** `~738 ms` of CPU DeltaNet/Conv1D compute on `card185` prefill!
2. **Fixed, bounded per-context GPU state (zero sequence-length growth):**
   - Unlike KV cache, Conv1D ring state (`48 × 3 × 10,240 × 4 B = 5.9 MiB`) and DeltaNet recurrent state (`48 × 48 × 128 × 128 × 4 B = 150.9 MiB` in F32) are constant-size per-context `gx-ctx` resources, making snapshot/reset/invalidation straightforward.
3. **Standalone strict numerical qualification:**
   - DeltaNet `L2` norm, `exp(g)`, `softplus`, and `ssm_norm` can be qualified with the exact same `Sd` / certified-cascade methodology established in R003.F.4A (`silu_mul_f32_exact`) and R003.F.4B (`rmsnorm_f32_exact`).
4. **Optional Companion Optimization (Non-Relaxing):**
   - Investigate a faster 32-bit-word (`uint hi, lo`) or parallel prefix-verified Stage 3 for `rmsnorm_f32_exact` (or batch-size-aware CPU/GPU placement policy for `B >= 16` prefill while keeping `graph=2` active for `B < 16` / decode) to recover the `+4.2%` `B=32` prefill throughput gap without relaxing strict binary64 parity.

---

## 4. Suggested Follow-On After R003.F.4C

- **R003.F.4D — GPU-Resident KV Cache, RoPE, Q/K Norm & Causal GQA (16 Full-Attention Layers):**
  - Removes the final `16` interior waits (`17 -> 1` wait/token — the true irreducible sampler boundary) and directly solves the long-context (`long1200` / `4096+`) linear CPU attention scaling bottleneck.
- **Independent Review Track:**
  - Complete the separate independent verification of the R003.F.3B BF16 certification proof (unchanged by R003.F.4B).
