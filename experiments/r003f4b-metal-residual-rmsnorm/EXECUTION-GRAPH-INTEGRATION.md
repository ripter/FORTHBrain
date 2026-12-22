# R003.F.4B — GPU Execution Graph Integration (`MT-GRAPH-LAYER`)

> **Design principle:** Forth controls *what* executes, *when* command buffers open or drain, and *where* host synchronization occurs. Objective-C (`metal/bridge.m`) remains a thin interop layer with zero graph logic. Metal shaders (`metal/kernels.metal`) execute qualified strict numerical kernels (`compile_flags = 0`, fast math OFF).

---

## 1. Execution Graph Modes & Backward Compatibility

R003.F.4B extends R003.F.4A's per-context `gx-ctx` architecture rather than introducing a parallel engine:

| Mode | Value | Forth Selector | Env (`FORTHBRAIN_METAL_GRAPH`) | Active GPU Chains |
|---|---:|---|---|---|
| Off | `0` (`MT-GRAPH-OFF`) | `metal-use-graph-off` | `0` | R003.F.3B grouped/sync projections only |
| FFN Chain (R003.F.4A) | `1` (`MT-GRAPH-FFN`) | `metal-use-graph-ffn` / `metal-use-graph-on` | `1` | 6-op Q8_0 FFN chain only (`op-ffn-chain`) |
| Connected Layer (R003.F.4B) | `2` (`MT-GRAPH-LAYER`, default) | `metal-use-graph-layer` | `2` | Cross-layer connected residuals, strict RMSNorm, Q8_0/BF16 projections, and final `output_norm -> output.weight` |

`metal-use-graph-on` remains an alias for `MT-GRAPH-FFN (1)` so existing R003.F.4A contracts and `tests/test_metal_exec_graph_r003f4a.py` pass unmodified.

---

## 2. Portable Architectural Boundary Hooks (`src/`)

Five hardware-agnostic `Defer` hooks were added in `src/batch-config.fs` (defaulting to clean no-ops that return `false` / `noop`, reset in `op-backend-hooks-reset`) and recorded in `q35m-write-sig` (`/q35m-sig` expanded from `43` to `48` xt pairs):

1. `op-layer-pre ( inp xnorm o0 o1 o2 o3 B blk pos full? -- handled? )`
   - Invoked at the entry of `q35-block-inner`, `q35-block-batch-inner` (`src/qwen35-block.fs`) and `q35r-block-inner`, `q35r-block-batch-inner` (`src/qwen35-recurrent.fs`).
   - When handled, drains any deferred open command buffer from layer `l-1`'s `residual_add_2` by appending `attn_norm` and all GPU-eligible pre-projections (`attn_q/k/v` or `attn_qkv/attn_gate/ssm_beta/ssm_alpha`) onto the *same* command buffer, then issues **one** sync wait for the CPU attention/DeltaNet island.
   - If any pre-projection executes on CPU (e.g., `27B auto B=1` BF16 `Q/K/V`, `27B auto B>=16` BF16 `K/V`, or `0.8B` F16 `ssm_alpha`/`ssm_beta`), `GX-SLOT-NORM` is downloaded into host `xnorm` and the remaining CPU pre-projections run via `q35-gemv-shared` / `q35-gemm-shared`.
2. `op-layer-post ( gated inp out B blk pos full? -- handled? )`
   - Invoked after the CPU attention/DeltaNet island produces `gated`.
   - Encodes onto a single command buffer:
     - `attn_output` (GPU Q8_0) or CPU F16 `ssm_out` (on 0.8B linear layers, uploaded into `GX-SLOT-OUT`),
     - `vec_add_f32_exact` (`res = x + out_proj`, `GX-SLOT-X + GX-SLOT-OUT -> GX-SLOT-RES`),
     - `rmsnorm_f32_exact` (`post_attention_norm`, `GX-SLOT-RES -> GX-SLOT-IN-F32`),
     - `quantize_f32_q8_0_exact` -> (`ffn_up`, `ffn_gate`) -> `silu_mul_f32_exact` -> `quantize_f32_q8_0_exact` -> `ffn_down`,
     - `vec_add_f32_exact` (`out = res + ffn_down`, `GX-SLOT-RES + GX-SLOT-OUT -> GX-SLOT-X`).
   - Unless `q35m-layer-hook` is active or a targeted `POST-RES2` observation/intervention matches `(blk, pos)`, the command buffer stays **open (`GX-OFF-DEFERRED = 1`)** with `GX-SLOT-X` live on GPU so layer `l+1`'s `op-layer-pre` (or `op-final-norm`) fuses directly onto it with **zero host round-trip and zero blocking wait**.
3. `op-final-norm ( last-x dst-x B blk pos -- handled? )`
   - Invoked at the end of `q35m-core-inner` and `q35m-chunk-core` (`src/qwen35-model.fs`).
   - Encodes `rmsnorm_f32_exact` directly from GPU-resident `GX-SLOT-X` at byte offset `(B - 1) * d * 4` into `GX-SLOT-NORM` (`[1, d]`).
   - When `q35m-expect-logits` is true and `output.weight` will execute on GPU (27B BF16 `output.weight` in `auto`/`strict`/`output` modes), leaves the command buffer open for `op-final-logits`; otherwise syncs and downloads `GX-SLOT-NORM` into `q35m-x` (e.g., 0.8B tied F16 `token_embd.weight` or non-last prefill chunks).
4. `op-final-logits ( logits -- handled? )`
   - Invoked in `q35m-logits` when model/KV/DeltaNet state is valid.
   - Appends `output.weight` (`bf16_a6_strict_dd_cert_s8` or Q8_0) reading `GX-SLOT-NORM -> GX-SLOT-LOGITS` onto the open deferred command buffer, executes **one final sync**, and downloads `logits` and `q35m-x` (`GX-SLOT-NORM`).
5. `op-graph-flush ( -- )`
   - Drains any open deferred command buffer cleanly to `GX-IDLE` and downloads `GX-SLOT-X` or `GX-SLOT-NORM` to host whenever host state is inspected (`q35m-hidden`), logits are skipped (`q35m-step` with `logits=0`), an F16 FFN layer declines (`mt-materialize-x`), or state is reset/invalidated (`q35m-reset`, `q35m-invalidate`).

---

## 3. Extended Per-Context Arena (`gx-ctx`, 16 Slots)

`experiments/r003f4b-metal-residual-rmsnorm/forth/metal-exec-graph.fs` extends `gx-ctx` from 7 to 16 lazily grown shared `MTLBuffer` arena slots (all owned per-context, pre-sized while `GX-IDLE` before `gx-begin` so buffers are never reallocated while a command buffer is open):

| Slot | Constant | Contents | 27B Size (`B=1` / `B=32`) |
|---:|---|---|---:|
| `0` | `GX-SLOT-IN-F32` | `post_attention_norm` output (`[B, d]`) | 20 KiB / 640 KiB |
| `1` | `GX-SLOT-IN-Q8` | Quantized Q8_0 activation (`[B, K_max/32*34]`) | 8.5 KiB / 272 KiB |
| `2` | `GX-SLOT-UP` | `ffn_up` output (`[B, d_ff]`) | 68 KiB / 2,176 KiB |
| `3` | `GX-SLOT-GATE` | `ffn_gate` output (`[B, d_ff]`) | 68 KiB / 2,176 KiB |
| `4` | `GX-SLOT-SWIGLU` | `silu_mul_exact` output (`[B, d_ff]`) | 68 KiB / 2,176 KiB |
| `5` | `GX-SLOT-SWIGLU-Q8` | Quantized Q8_0 `swiglu` | 18.2 KiB / 583 KiB |
| `6` | `GX-SLOT-OUT` | `attn_output` / `ffn_down` (`[B, d]`) | 20 KiB / 640 KiB |
| `7` | `GX-SLOT-X` | GPU-resident residual stream `x_l` (`[B, d]`) | 20 KiB / 640 KiB |
| `8` | `GX-SLOT-RES` | GPU-resident post-attention residual `res_l` (`[B, d]`) | 20 KiB / 640 KiB |
| `9` | `GX-SLOT-NORM` | `attn_norm` / `output_norm` (`[B, d]`) | 20 KiB / 640 KiB |
| `10` | `GX-SLOT-GATED` | Uploaded gated attn/DeltaNet output (`[B, K_out]`) | 24 KiB / 768 KiB |
| `11..14` | `GX-SLOT-PRE0..3` | Pre-projection outputs (`qkv/q`, `gate/k`, `beta/v`, `alpha`) | 82 KiB / 2,612 KiB |
| `15` | `GX-SLOT-LOGITS` | Final vocabulary logits (`[1, 248320]`) | 970 KiB / 970 KiB |

Measured total `gx-ctx` arena on Qwen3.8-27B:
- `B=1` (decode only): **`1,436,416 B` (1.37 MiB)**
- `B=17` (partial batch): **`8,455,936 B` (8.06 MiB)**
- `B=32` (full prefill batch): **`~15.0 MiB`**

---

## 4. Hazard Tracking, Safety Guards & Replaceable Operation Integrity

- **Automatic RAW/WAR/WAW barriers (`gx-hazard-check`):** Every recorded op (`gx-rec-quant-q8`, `gx-rec-q8-proj`, `gx-rec-bf16-proj`, `gx-rec-silu-mul`, `gx-rec-vec-add`, `gx-rec-rmsnorm`) declares its read and write slot bitmasks. A `MTLBarrierScopeBuffers` barrier is emitted only when `(rm & dirty_w) | (wm & (dirty_r | dirty_w)) != 0`. Disjoint parallel projections (`ffn_up`/`ffn_gate` and `attn_qkv`/`attn_gate`/`ssm_beta`/`ssm_alpha`) execute with **zero redundant barriers** between them.
- **Slot & aliasing validation:** `gx-check-slot` rejects null contexts, out-of-range slot indices, and unallocated slots before encoding. `gx-rec-rmsnorm` rejects nonzero byte offsets on in-place (`sy == sx`) calls. `gx-check-no-partial-overlap` rejects partial overlapping host buffers.
- **Non-bypass of custom Forth `Defer` ops:** `mt-layer-graph-eligible?` verifies `op-matvec-q8_0`, `op-matmul-q8_0`, `op-silu-mul`, `op-quant-q8_0`, `op-quant-q8_0-batch`, `op-vec-add`, `op-rmsnorm`, and BF16 bindings match their qualified defaults. Replacing `op-vec-add` or `op-rmsnorm` cleanly falls back (calling the custom Forth words all 48 / 397 times on 0.8B) and invalidates cached state via `q35m-sig-matches?`.
- **Quiescence safety:** `mt-gx-state-ok?` permits `GX-OPEN` + `deferred=1` + `live_groups=1` **only** inside `q35m-in-forward` during the inter-layer `0..n_layer-1` loop. At every external boundary (`q35m-step`, `q35m-prefill`, `q35m-hidden`, `q35m-logits`, `fb-close`), `op-graph-flush` drains the context back to strict `GX-IDLE` (`live_groups=0`).

---

## 5. Initial Integration Verification

| Model / Mode | Graph Off (`g0`) | R003.F.4A (`g1`) | R003.F.4B (`g2`) | Prediction Match | Logit Diffs (`/248,320`) |
|---|---:|---:|---:|---|---:|
| Qwen3.5-0.8B (`B=1` & `B=17`) | `68` | `49` | **`27`** | Exact (`−22` vs 4A) | **`0`** |
| Qwen3.8-27B `auto` (`B=1` decode) | `241` | `177` | **`65`** | Exact (`−112` vs 4A) | **`0`** |
| Qwen3.8-27B `auto` (`B=17` prefill) | `257` | `193` | **`65`** | Exact (`−128` vs 4A) | **`0`** |
| Qwen3.8-27B `strict` (`grp=1`, `B=1`) | `257` | `193` | **`65`** | Exact (`−128` vs 4A) | **`0`** |

Zero leaked buffers (`live_bufs=0`), zero leaked groups (`live_grps=0`), balanced stacks (`depth=0`, `fdepth=0`), and all existing `tests/contract-signature-009i5a5.fs` and `tests/test_metal_exec_graph_r003f4a.py` regression tests pass.
