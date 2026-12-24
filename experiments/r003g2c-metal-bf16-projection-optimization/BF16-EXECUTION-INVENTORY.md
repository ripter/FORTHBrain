# R003.G.2C — BF16 Execution Inventory (Qwen3.8-27B, production Metal backend)

Machine-checkable source: `evidence/bf16-inventory.json`
(`tools/bf16_inventory.py`, GGUF metadata only). Dispatch/selector facts were
read from the production backend generated for this assignment
(`forth/metal-backend-bf16opt.fs`, `forth/metal-full-attention-bf16opt.fs`),
which itself is generated from the archived R003.G.2B modules.

## 1. Tensors (Qwen3.8-27B)

| family | shape M×K | count | bytes each | calls / forward |
|---|---|---:|---:|---:|
| `blk.N.attn_q.weight` | 12,288 × 5,120 | 16 full-attention layers | 125,829,120 | 16 per token |
| `blk.N.attn_k.weight` | 1,024 × 5,120 | 16 | 10,485,760 | 16 per token |
| `blk.N.attn_v.weight` | 1,024 × 5,120 | 16 | 10,485,760 | 16 per token |
| `output.weight` | 248,320 × 5,120 | 1 | 2,542,796,800 | 1 per forward that produces logits |

49 executed projections, `4,891,607,040` logical weight bytes, `2,445,803,520`
MACs per token for Q/K/V plus `1,271,398,400` for the output head. All file
offsets are 64-byte aligned and resolved zero-copy (`mt-resolve-weight-bf16`,
`copied_bytes = 0`). The unused MTP block (`blk.64.*`) is not executed.
**Qwen3.5-0.8B has zero BF16 tensors** (94 F16, 93 Q8_0, 133 F32): no BF16
selector affects it.

Per decode token: 48 Q/K/V calls, `2,349,107,200` logical weight bytes
(`2.35 GB`). Prefill: 48 calls per batch chunk (B ≤ 32), same logical bytes per
chunk; the output head runs once per request (last position), not per position.

## 2. Batch support and geometry

* `B ∈ [1, 32]` qualified (`?batch-bmk`); partial final batches occur at every
  prompt length that is not a multiple of the batch size (e.g. 55 → 32+23,
  166 → 5×32+6, 547 → 17×32+3).
* Incumbent GPU geometry: `a6` grid `((M+15)/16·128, B, 1)` threads
  `(128,1,1)`, i.e. 16 rows per threadgroup, 8 lanes per row, 4 independent
  rows per SIMD group; `a6b4` grid `((M+15)/16·128, (B+3)/4, 1)`: 4 tokens per
  weight load.
* R003.G.2C `a7`: same grid as `a6` (8 lanes per row, 3 buffers + parameters,
  plus a 2-word device counter buffer); `a8b2` (2 tokens per weight load) is
  archived as a measured candidate only.

## 3. Effective kernel selection (before / after R003.G.2C)

| path | policy |
|---|---|
| graph=2, `bf16=auto` | GPU `a6` for `M ≥ 65536`; GPU `a6b4` for `M ≥ 8192 ∧ B ≥ 16`; CPU `r002_bf16_f2_pw_ldnp` / `gemm-bf16-f32-forth-neon` otherwise → **decode Q/K/V and K/V prefill are CPU** |
| graph=2, `bf16=strict`/`qkv` | GPU `a6`/`a6b4` for every Q/K/V projection |
| graph=2/3 Q8_0-only fallback graph | same as graph=2 `auto` |
| graph=4 (`attn-full`) | every BF16 projection is GPU-encoded (`m4-proj`, no CPU BF16); `a6` for `B<16` or `M≥65536`, `a6b4` for `B≥16 ∧ M<65536` |
| **R003.G.2C selector `a7`** (default) | `bf16_a7_strict_dd_cert_s8_v4` for every `M<65536` projection (Q/K/V, `B = 1…32`, decode and prefill), else incumbent |
| **selector `a7all`** | alias of `a7` (same domain; retained so that evidence rows recorded under the earlier Q-decode carve-out remain interpretable) |
| **selector `inc`** | incumbent dispatch everywhere |

The output projection (`M=248,320`) always keeps the incumbent: the same
arithmetic change applies, but no material isolated gain was measured
(`BF16-GEMV-CANDIDATES.md`), so the production default is unchanged there.

## 4. Grouping, residency, scratch

* graph=2 sync path (`mt-project-bf16-sync`): one command buffer and one wait
  per projection; input `B·K·4` bytes uploaded, output `B·M·4` bytes
  downloaded through `mt-input` / `mt-output` scratch.
* graph=2 grouped path (`mt-project-bf16-grouped`, only when the BF16 mode
  groups Q/K/V and the caller opened a group): Q, K and V share one command
  buffer; the activation upload is deduplicated on `(dtype, X, B, K)`.
* graph=4: projections are encoded into the per-context execution graph
  (`g4-rec-bf16-proj-a7`) between GPU-resident slots; activations, KV cache and
  recurrent/conv state stay on the GPU; **exactly one blocking wait per
  forward** and zero KV upload/download were maintained in every R003.G.2C
  whole-model run (see `evidence/cli-server/`, `evidence/whole-engine/`).
* No new host round trip is introduced by the cascade: L2/L3 execute inside
  the same dispatch as L1.

## 5. Accumulation precision and fallback accounting

The arithmetic is the incumbent contract (`BF16-NUMERICAL-CONTRACT.md`):
exact BF16×FP32 products, binary64 FMA lanes `k ≡ l (mod 8)`, tree
`((l0+l2)+(l4+l6)) + ((l1+l3)+(l5+l7))`, one RNE rounding to binary32.

* Incumbent GPU certificate (`a6`): 0.59–0.80 % of real rows fell back to exact
  integer arithmetic (archived R003.F.3B measurement, `cert_margin` cause).
* R003.G.2C cascade, **device-measured** on a real 27B graph=4 run
  (65-token prompt + 8 new tokens, selector `a7`, `evidence/cli-server/cli-27b-graph4-a7.log`
  and `evidence/whole-model/selectors-27b.log`): `1,032,192` projection rows,
  `23,426` (2.27 %) entered the triple-single level L2 and `158` (0.0153 %)
  reached the exact integer level L3. Counters are hardware atomics
  (`stats[0]` = L2 entries, `stats[1]` = L3 rows), reset per request and
  reported by `/stats`, the server log and `x_fb`.
* Counters are diagnostic only; they are written on slow paths (never on an L1
  row) and do not influence results or reuse decisions.

## 6. Selector state and invalidation

`mt-exec-id` hashes `mt-bf16-kernel-id` and the `a7` pipeline handle, so
switching `inc ↔ a7 ↔ a7all` invalidates cached incremental state exactly as
the Q8 selector switch does (`SWITCH_KERNEL valid_after=0 reason=state-invalidated`
in the whole-model driver). A missing `a7` pipeline falls back to the incumbent
dispatch and increments `mt-bf16-a7-fallbacks`.
