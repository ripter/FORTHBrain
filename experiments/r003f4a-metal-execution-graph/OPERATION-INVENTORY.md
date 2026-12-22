# R003.F.4A — Execution Dependency Inventory

Machine-readable source: [`evidence/operation-inventory.json`](evidence/operation-inventory.json)  
Generator (read-only GGUF header scan): [`tools/build_op_inventory.py`](tools/build_op_inventory.py)  
Visualizations:
- Current CPU/GPU execution: [`evidence/diagram1-existing-execution.png`](evidence/diagram1-existing-execution.png) ([`SVG`](evidence/diagram1-existing-execution.svg))
- Proposed GPU-resident architecture: [`evidence/diagram2-proposed-architecture.png`](evidence/diagram2-proposed-architecture.png) ([`SVG`](evidence/diagram2-proposed-architecture.svg))

---

## 1. Model Topology & Tensor-Type Summary

| Property | Qwen3.5-0.8B (`UD-Q8_K_XL`) | Qwen3.8-27B (`UD-Q8_K_XL`) |
|---|---:|---:|
| File size (read-only zero-copy mmap) | 1,186,443,520 B | 31,457,991,680 B |
| Executable trunk layers | 24 (6 full, 18 linear) | 64 (16 full, 48 linear) |
| Trailing unused MTP layers (`blk.64`) | 0 | 1 (not executed) |
| Hidden width `d_model` / FFN `d_ff` | 1,024 / 3,584 | 5,120 / 17,408 |
| Full attention (`n_head` / `n_kv` / `head_dim` / `n_rot`) | 8 / 2 / 256 / 64 | 24 / 4 / 256 / 64 |
| DeltaNet (`n_k` / `n_v` / `s_k` / `conv_k`) | 16 / 16 / 128 / 4 | 16 / 48 / 128 / 4 |
| Vocabulary (`output.weight`) | 248,320 (Q8_0, tied) | 248,320 (BF16, untied) |
| Trunk Q8_0 projections | 93 (incl. tied head) | 448 |
| Trunk BF16 projections | 0 | 49 (48 Q/K/V + `output.weight`) |
| Trunk F16 projections | 94 (executed on CPU) | 0 |
| All-Q8_0 FFN layers (`up`, `gate`, `down` all Q8_0) | **19 / 24** (blocks `1,2,3,15,23` are F16) | **64 / 64** (all trunk layers) |

---

## 2. Per-Decode-Token Command-Buffer & Synchronization Inventory

Matching the exact dispatch and grouping branches in `src/qwen35-block.fs`, `src/qwen35-recurrent.fs`, and `experiments/r003f3b-metal-bf16-projections/forth/metal-backend.fs`:

| Model / Mode | Current `cmd_bufs` = `sync_waits` | GPU Dispatches | Q8_0 GPU | BF16 GPU | BF16 CPU | F16 CPU | After R003.F.4A FFN Chain | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **27B `bf16=off` (grouped)** | 240 | 448 | 448 | 0 | 49 | 0 | **176** | **−64 (−26.7%)** |
| **27B `bf16=auto` (default)** | **241** | 449 | 448 | 1 | 48 | 0 | **177** | **−64 (−26.6%)** |
| **27B `bf16=output` (grouped)** | 241 | 449 | 448 | 1 | 48 | 0 | **177** | **−64 (−26.6%)** |
| **27B `bf16=strict` (`grp=1`)** | **257** | 497 | 448 | 49 | 0 | 0 | **193** | **−64 (−24.9%)** |
| **27B `bf16=strict` (`grp=0`)** | 289 | 497 | 448 | 49 | 0 | 0 | 225 | −64 (−22.1%) |
| **27B `bf16=off` (`sync`)** | 448 | 448 | 448 | 0 | 49 | 0 | 384 | −64 (−14.3%) |
| **0.8B `grouped`** | **68** | 93 | 93 | 0 | 0 | 94 | **49** | **−19 (−27.9%)** |
| **0.8B `sync`** | 93 | 93 | 93 | 0 | 0 | 94 | 74 | −19 (−20.4%) |

> Note: In `bf16=auto` at `B=1`, `output.weight` executes on Metal (1 dispatch/cmd) while all 48 Q/K/V projections stay on CPU R002. During prefill with `B >= 16`, `attn_q` also moves to Metal (`+16` GPU dispatches/chunk, grouped with K/V only in `strict`/`qkv` modes).

---

## 3. Complete Forward-Pass Operation Dependency Matrix

Full machine-readable per-operation entries (including exact byte I/O, shapes, mutable state, RAW/WAR/WAW dependencies, and hook compatibility) live in [`evidence/operation-inventory.json`](evidence/operation-inventory.json).

| Operation | Scope (27B / 0.8B) | Current Backend | Contract | Mutable State | True Host Sync? | Deferred GPU Compat. |
|---|---|---|---|---|---|---|
| Embedding lookup (`q35m-embedding`) | 1 / 1 | CPU scalar dequant | Exact row decode | None | No (host origin) | High (GPU gather) |
| Input `RMSNorm` (`op-rmsnorm`) | 64 / 24 | CPU ARM64 NEON | Binary64 L→R | None | **No** (impl-imposed) | High (ordered warp sum) |
| `quant_q8(xnorm)` (`op-quant-q8_0[-batch]`) | 48 / 24 | CPU ARM64 NEON | Bit-exact Q8_0 RNE | None | **No** (impl-imposed) | High (`quantize_f32_q8_0_exact`) |
| Full `attn_q/k/v` projections | 48 / 18 | Metal BF16/Q8 or CPU | `TIER-FUSED2` / `METAL-FUSED2-EXP` | None (mmap) | **No** (impl-imposed) | High (already Metal) |
| Q/K split + Q/K `RMSNorm` + NEOX RoPE | 16 / 6 | CPU Forth + NEON | Binary64 `fsincos`/norm | None | **No** (impl-imposed) | Medium (exact trig parity) |
| KV write + causal GQA (`op-attn-cached`) | 16 / 6 | CPU NEON / Forth | Binary64 softmax/accum | **KV cache** | **No** (impl-imposed) | Medium (GPU KV ownership) |
| Attention `sigmoid_mul` + `attn_gate_hook` | 16 / 6 | CPU ARM64 NEON | Binary64 exp/mul | None | Only if hook active | High |
| Full `attn_output` projection | 16 / 6 | Metal Q8_0 / CPU F16 | `METAL-FUSED2-EXP` | None (mmap) | **No** (impl-imposed) | High (already Metal) |
| Linear `qkv/gate/beta/alpha` projections | 192 / 72 | Metal Q8_0 (grp) + CPU F16 | `METAL-FUSED2-EXP` | None (mmap) | **No** (impl-imposed) | High (already Metal Q8) |
| Linear `sigmoid` + `softplus` gate + `conv1d` + L2 + `conv_hook` | 48 / 18 | CPU Forth / NEON | Binary64 exp/log/silu/L2 | **Conv history** | Only if hook active | Medium (GPU conv state) |
| DeltaNet recurrence (`op-ssm-delta`) | 48 / 18 | CPU NEON / Forth | Binary64 decay/accum | **Recurrent state** | **No** (impl-imposed) | Medium (GPU state ownership) |
| Linear `ssm_norm` + `silu_mul` + `ssm_out` | 48 / 18 | CPU → Metal Q8_0 | Binary64 / `METAL-FUSED2-EXP` | None | **No** (impl-imposed) | High |
| Residual `vec_add` + `post_attention_norm` | 64 / 24 | CPU ARM64 NEON | Binary64 add/norm | None | **No** (impl-imposed) | High |
| **FFN `quant_q8(post)`** | **64 / 19** | **CPU → Metal (R003.F.4A)** | **Bit-exact Q8_0 RNE** | None (GPU arena) | **No** | **R003.F.4A** |
| **FFN `up` & `gate` projections** | **128 / 38** | **Metal Q8_0 (grp)** | **`METAL-FUSED2-EXP`** | None (mmap) | **No (eliminated!)** | **R003.F.4A** |
| **FFN `silu_mul` + `ffn_act_hook`** | **64 / 19** | **CPU → Metal (R003.F.4A)** | **Bit-exact binary64** | None (GPU arena) | **Only if hook/obs/int** | **R003.F.4A** |
| **FFN `quant_q8(swiglu)`** | **64 / 19** | **CPU → Metal (R003.F.4A)** | **Bit-exact Q8_0 RNE** | None (GPU arena) | **No (eliminated!)** | **R003.F.4A** |
| **FFN `down` projection** | **64 / 19** | **Metal Q8_0** | **`METAL-FUSED2-EXP`** | None (mmap) | **1 wait at chain end** | **R003.F.4A** |
| Final residual `vec_add` + `layer_hook` | 64 / 24 | CPU ARM64 NEON | Binary64 add | None | Only if hook active | High |
| `output_norm` (`q35m-final-norm`) | 1 / 1 | CPU ARM64 NEON | Binary64 L→R | None | **No** (impl-imposed) | High |
| `output.weight` projection (`q35m-logits`) | 1 / 1 | Metal BF16 / Q8_0 | `TIER-FUSED2` / `METAL-FUSED2-EXP` | None (mmap) | **Yes (CPU sampling)** | High (already Metal) |
| Sampling (`op-select-token`) | 1 / 1 | CPU Forth | Greedy / seeded PRNG | Sampler PRNG | **Yes (true host visibility)** | Optional GPU argmax |

---

## 4. True Data Dependencies vs Implementation-Imposed Synchronization

Of the **241 blocking command-buffer waits** per generated token in Qwen3.8-27B (`bf16=auto`), **only 1** (`output_proj → op-select-token`, to return the sampled token ID to the host and check stop/streaming conditions) is a *genuinely necessary* host synchronization point during ordinary inference. The other **240 waits** exist solely because intermediate operations (`RMSNorm`, `quant_q8`, `silu_mul`, `sigmoid_mul`, `vec_add`, `RoPE`, `KV/attn`, `conv1d`, `DeltaNet`) execute on the CPU between Metal projections.

During research runs, additional host synchronization points become *genuinely necessary* **only** at the exact `(blk, pos)` boundary targeted by an active Forth observation/intervention hook (`q35-attn-gate-hook`, `q35r-conv-hook`, `q35-ffn-act-hook`, `q35m-layer-hook`, or `gx-obs`/`gx-int`).

---

## 5. Ranked Smallest Useful GPU-Resident Chains

| Rank | Chain | Ops Kept GPU-Resident | Waits Saved / Tok (27B / 0.8B) | Traffic Eliminated / Tok (27B `B=1` / `B=32`) | New Exact Ops Needed | Risk / Scope |
|---:|---|---|---:|---|---|---|
| **1 (Selected: R003.F.4A)** | **FFN Chain** | `quant(post) → (up, gate) → silu_mul → [hook?] → quant(swiglu) → down` | **64 / 19** (**−26.6% / −27.9%**) | **8.91 MB dl + 1.18 MB ul** (`285.21 MB dl + 37.88 MB ul` per `B=32` chunk) | `silu_mul_f32_exact`, `quantize_f32_q8_0_exact` | **Low** — stateless, no KV/DeltaNet ownership change, exercises `q35-ffn-act-hook` |
| 2 (Next: R003.F.4B) | Post-attn norm → FFN → Final residual | Adds `vec_add` + `RMSNorm` around FFN chain | +0–64 (merges into FFN/attn boundary) | Eliminates `post`/`down` round-trips | `vec_add_f32_exact`, `rmsnorm_f32_exact` | Low–Medium (exact L→R binary64 reduction) |
| 3 (R003.F.4B/C) | Linear pre-proj → conv → L2 → DeltaNet → gate → `ssm_out` | Entire linear block core | **96 / 36** (2 waits/layer → 0) | Eliminates `qkv/z/beta/alpha` dl & `gated` ul | `conv1d`, `softplus`, `l2`, `deltanet`, `ssm_norm` | High (requires GPU conv & DeltaNet state ownership) |
| 4 (R003.F.4C) | Full QKV → norm/RoPE → KV/GQA → `sigmoid_mul` → `attn_output` | Entire full-attention block core | **32 / 12** (2 waits/layer → 0) | Eliminates QKV dl & `gated` ul | `rope_neox`, `kv_write`, `gqa_attn`, `sigmoid_mul` | High (requires GPU KV cache ownership & exact trig/softmax) |
| 5 (R003.F.4D) | Whole-trunk `embed → 64 blocks → output_norm → output.weight` | Full model forward | Collapses **241 → 1** sync wait/token | Eliminates all intermediate host traffic | All above + `embed_gather` | Final destination |

The **FFN Chain** is strictly the best bounded integration for R003.F.4A: it cuts **26.6%** of all 27B blocking waits (and **27.9%** on 0.8B) with only **two** small, stateless exact auxiliary kernels (`silu_mul_f32_exact` and `quantize_f32_q8_0_exact`), keeps all existing KV/DeltaNet/conv state ownership untouched, and directly proves Forth-controlled selective synchronization for activation observation and intervention at `q35-ffn-act-hook`.
