# R003.F.3A Milestone 1 — BF16 Operation Inventory

Source evidence: [`evidence/bf16-inventory.json`](evidence/bf16-inventory.json) (generated read-only from GGUF headers/tensor directories by [`tools/inventory_bf16.py`](tools/inventory_bf16.py); raw log [`evidence/bf16-inventory.log`](evidence/bf16-inventory.log)). Starting commit: `91ea5f2838c75f113f7ce31f9a162fd05fb695c1`.

## 1. Scope and Model Identity

Matrix convention: GGUF `ne[0] = K` is the contiguous row axis (inner reduction width); `ne[1] = M` is the row count. Weight `W` is row-major `[M, K]` with row `m` at `W + m * row_bytes(K)`; activations and outputs are row-major `[B, K]` token-major and `[B, M]` token-major, all IEEE binary32 (`F32`) unless stored weights are BF16 (`uint16` high-half bits).

| Field | Qwen3.8-27B (target) | Qwen3.5-0.8B (reference) |
|---|---|---|
| File | `~/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B) | `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B) |
| Architecture / layers | `qwen35`; 64 trunk layers (48 linear + 16 full-attention), 1 unused MTP block (`blk.64.*`) | `qwen35`; 24 trunk layers (18 linear + 6 full-attention), 0 MTP |
| Dimensions | `d=5120`, `ff=17408`, `nh=24`, `nkv=4`, `hd=256`, `vocab=248320`, full-attention interval 4 | `d=1024`, `ff=3584`, `nh=8`, `nkv=2`, `hd=256`, `vocab=248320`, full-attention interval 4 |
| Tensor types (count / bytes) | BF16 53 / `5,143,265,280`; F32 360 / `10,686,464`; Q8_0 453 / `26,293,043,200` | BF16 **0 / 0**; F32 133 / `1,993,984`; F16 94 / `799,145,984`; Q8_0 93 / `374,341,632` |
| Executable trunk BF16 projections | **49** matrices, `4,891,607,040` B (`4.556 GiB`) | **0** |
| Unused MTP BF16 tensors | 4 tensors, `251,658,240` B (`blk.64.attn_q/k/v.weight`, `blk.64.nextn.eh_proj.weight`) | none |

## 2. Exact BF16 Projection Categories

### Qwen3.8-27B — 49 executable BF16 projections

The 16 full-attention layers are `blk.3, blk.7, ..., blk.63` (blocks where `(blk+1) mod 4 == 0`). All 48 full-attention `attn_q`, `attn_k`, `attn_v` tensors and the untied `output.weight` are BF16. The 48 linear-attention layers have no BF16 projections (their projections are Q8_0).

| Category | GGUF type | M (rows) | K (inner) | Count | Weight size each | Total bytes | File-offset alignment (all instances) |
|---|---|---:|---:|---:|---:|---:|---|
| `blk.*.attn_q.weight` (full-attn only) | BF16 | 12,288 | 5,120 | 16 | `125,829,120` B | `2,013,265,920` B | `file_off % 64 == 0`; `% 256 ∈ {0,128}` |
| `blk.*.attn_k.weight` (full-attn only) | BF16 | 1,024 | 5,120 | 16 | `10,485,760` B | `167,772,160` B | `file_off % 64 == 0`; `% 256 ∈ {0,128}` |
| `blk.*.attn_v.weight` (full-attn only) | BF16 | 1,024 | 5,120 | 16 | `10,485,760` B | `167,772,160` B | `file_off % 64 == 0`; `% 256 ∈ {0,128}` |
| `output.weight` | BF16 | 248,320 | 5,120 | 1 | `2,542,796,800` B | `2,542,796,800` B | `file_off = 10,996,736` (`% 64 == 0`, `% 256 == 0`) |
| **Total executable** | — | — | — | **49** | — | **`4,891,607,040` B** | all `% 32 == 0`, `% 64 == 0`, 4-byte aligned |

The assignment's `248,320 × 5,120` output projection is `output.weight` in `(M, K)` order: 248,320 output vocabulary rows × 5,120 contiguous BF16 elements per row (`10,240` B/row), total `2,542,796,800` B (`2.368 GiB`).

All executable BF16 projections satisfy production shape regularity: `M % 2 == 0`, `K = 5120`, `K % 16 == 0`, `K % 32 == 0`. The Metal reference implementation nevertheless supports odd and partial `M`, `K` and `B` for future correctness work.

### Qwen3.5-0.8B — no BF16 projections

The 0.8B file contains **0 BF16 tensors** (`94` F16, `93` Q8_0, `133` F32). Its full-attention `attn_q/k/v` are F16 or Q8_0; `attn_output`, linear-attention projections, and FFN projections mix F16/Q8_0; `token_embd.weight` (serving the tied output head) is F16. No `op-matvec-bf16`/`op-matmul-bf16` call is reachable on the 0.8B model. BF16 Metal integration therefore changes only 27B execution; 0.8B remains a regression guard (CPU/Q8_0 behavior must stay unchanged).

## 3. Formats, Current CPU Kernels, and Operation Bindings

| Item | Active behavior at starting commit `91ea5f2` |
|---|---|
| Weight storage | BF16 `uint16` in GGUF `mmap` (two bytes/element); decoded as exact high-16 bits of binary32 (`u32 << 16`). No weight repacking or persistent converted copy. |
| Activation input | `F32` vectors (`[K]` GEMV; `[B,K]` token-major GEMM). Default activation contract is `bf16-act-preserve` (`op-bf16-prepare` / `op-bf16-prepare-batch` identity, zero scratch). Optional `bf16-act-reference` rounds each activation once through BF16 RNE into scratch (`src/bf16.fs`, `src/batch-ops.fs`); selected only by explicit portable/reference profile. |
| Output | `F32` logits/activations (`[M]` per token GEMV; `[B,M]` token-major GEMM). |
| Single-token operation | `Defer op-matvec-bf16 ( W-u16 x-f32 y-f32 M K -- )` in `src/bf16.fs`. Native default binding: `gemv-bf16-f32-forth-fused2` (single worker) or `pool-gemv-bf16` → pool kernel `gemv-bf16-f32-forth-fused2` (pooled). Explicit `--strict`/`forthbrain-parallel-r002-strict`: `r002-bf16-f2-pw-ldnp`, byte-identical TIER-FUSED2 candidate. |
| Batched operation | `Defer op-matmul-bf16 ( W-bf16 X-f32 Y-f32 B M K -- )` in `src/batch-ops.fs`. Native default: `gemm-bf16-f32-forth-neon` (single) / `pool-gemm-bf16` → `gemm-bf16-f32-forth-neon` or pooled row slices `gemm-bf16-f32-raw` (both TIER-FUSED2). Explicit `--gemm r002`: `r002-gemm-bf16-forth-neon` / bounded `r002-gemm-bf16-raw` (`r002-bf16-gemm-b4-pw-raw` / `-l1tile-raw`), byte-identical TIER-FUSED2. |
| Dispatch site | `q35-gemv` / `q35-gemv-shared` and `q35-gemm` / `q35-gemm-shared` in `src/qwen35-block.fs` switch on `brain-tensor-type`: type `30` → `op-bf16-prepare` (single) or `op-bf16-prepare-batch` (batched) → `op-matvec-bf16`/`op-matmul-bf16`. Shared helpers cache the prepared activation across Q/K/V (and across FFN up/gate for Q8_0 only on 27B). |
| QKV grouping | Condition `attn_q.type == 8 || attn_k.type == 8` in `q35-block-inner` / `q35-block-batch-inner` is false for all 27B full-attention layers because `attn_q/k/v` are all BF16. The 27B QKV path therefore executes on CPU; the surrounding Metal grouping hooks are empty no-ops (no Metal Q8_0 operation is enqueued for those layers). Q/K/V share the activation-preparation scratch via `q35-gemv-shared` / `q35-gemm-shared`. |
| Numerical contract | `TIER-FUSED2`: binary64 accumulation with the exact four-accumulator / two-lane `fmla.2d` tree, binary64 tree reduces, single binary32 rounding (`fcvt s0,d0`), plus paired-row vs trailing-odd row tree distinction (documented in `NUMERICAL-FEASIBILITY.md`). `r002-bf16-f2-pw-ldnp`, `gemm-bf16-f32-forth-neon`, `gemm-bf16-f32-raw`, R002 GEMM variants are byte-identical to `gemv-bf16-f32-forth-fused2` per row across tested shapes/odd tails. Portable `gemv-bf16-f32` is a separate binary64 sequential tier (`TIER-SCALAR`), not byte-identical to FUSED2 on crafted reduction-order fixtures. |

## 4. Invocation Frequency and Dependencies

### Full-attention Q/K/V (48 BF16 projections per token/decoder step)

Order in a full-attention layer (`src/qwen35-block.fs`, `q35-block-inner` and `q35-block-batch-inner`):

1. `attn_norm`: RMSNorm of input hidden state → F32 `xnorm` `[d]` per token (`q35-b-xnorm`; batched `q35b-norm`).
2. **`attn_q`** BF16 projection → F32 `qg` `[2*nh*hd = 12288]` per token; **`attn_k`** → F32 `k` `[nkv*hd = 1024]`; **`attn_v`** → F32 `v` `[1024]`. In sequential decode/prefill, `q35-gemv-shared` calls the three projections per token. In batched prefill, `q35-gemm-shared` calls one batched GEMM per tensor over `B` tokens (sharing weight reads and activation preparation).
3. Dependent CPU operations: split interleaved `qg` into per-head `q`/`gate`; per-head Q RMSNorm (`attn_q_norm`), K RMSNorm (`attn_k_norm`); NEOX/M-RoPE on Q/K; KV cache write; causal GQA attention (`op-attn-cached`); sigmoid gate multiply (`q35-attn-gate-hook` intervention point); then Q8_0 `attn_output` projection + residual add, post-attention RMSNorm, FFN Q8_0 projections, SwiGLU (`q35-ffn-act-hook`), residual.

Frequency:
- **Decode (`B = 1`)**: every generated token runs all 16 full-attention layers → `16 × 3 = 48` BF16 GEMV calls/token. R003.E raw profile (`experiments/r003e-metal-qwen27b/evidence/profile-27b.log`, 16 steps): `qkv_n = 768 = 48 × 16`; accumulated CPU time `334,613 µs` = **`20.91 ms/token`**.
- **Prefill (`B > 1`, e.g. `B=16`/`32`)**: every chunk runs one batched GEMM per matrix per full-attention layer → `48` BF16 GEMM calls per chunk, evaluated for **every prefill position** (tokens in the chunk share weight reads). R003.E raw profile (176 tokens, `B=16`, 11 chunks): `bf16_mm_n = 528 = 48 × 11`; accumulated `1,779,667 µs` = **`10.11 ms/token`** over 176 tokens (`177.97 ms` per 16-token chunk). R003.F.2 references the same BF16 share in its prefill profile analysis.

### Output head (`output.weight`, 248,320 × 5,120, one BF16 projection)

- Input: final `q35m-x` hidden state `[d = 5120]` after `output_norm` RMSNorm (`q35m-final-norm` in `src/qwen35-model.fs`), produced only for the last token of each prefill chunk sequence and for every decode token.
- Invoked from `q35m-logits` (`src/qwen35-model.fs`) via `q35-gemv` on `q35m-out-tid`.
- **Prefill**: `q35m-prefill-seq` and `q35m-prefill-batched` call `q35m-logits` **once after all prefill tokens**, for the last token's hidden state. `q35m-chunk-core` runs `q35m-final-norm` only when `last?` is true and copies only the last token into `q35m-x`. Therefore `output.weight` is **not** evaluated at every prefill position; it runs once per request prefill (amortized `20,125 µs / 176 = 0.114 ms/token` in the R003.E `B=16`, 176-token profile; `bf16_out_n = 1`).
- **Decode**: `q35m-step` calls `q35m-logits` for each token when logits are requested (normal CLI/server sampling); `16` steps → `bf16_out_n = 16`, `334,105 µs` = **`20.88 ms/token`**. A caller using only `q35m-core` without logits can omit the head; standard generation does not.
- Dependencies: final RMSNorm output → BF16 GEMV → `248,320` F32 logits → sampler/tokenizer; no activation hook inside the projection; state/signature invalidation covers `op-matvec-bf16`.

### Critical-path conclusion

- All 49 executable BF16 projections are on the generation critical path in ordinary 27B use.
- **Decode**: output head and QKV are near-equal bottlenecks: `20.88 ms` (output, 1 call, `2.543 GB` read) + `20.91 ms` (QKV, 48 calls, `2.349 GB` read) = `41.79 ms/token`, **`16.63%` of the `251.23 ms/token` R003.E decode wall** (contended host; R003.F.2 profile notes ~`41.4 ms/token` uncontended and `4.97 tok/s` uncontended snapshot decode).
- **Prefill**: BF16 QKV GEMM dominates (`10.11 ms/token` in the R003.E 176-token `B=16` profile; `10.33%` of wall), while the output head is only `0.114 ms/token` amortized (once per prompt). Offloading the output head is mostly a decode optimization; QKV offloading matters for both.
- The 49 BF16 weights are `4.892 GB` (`4.556 GiB`), `16.57%` of the 27B projection weight bytes (`MODEL-INVENTORY.md`), with 48 QKV matrices `2.349 GB` and output head `2.543 GB`.

## 5. Zero-Copy `mmap`-Backed Metal Buffer Eligibility

All 53 BF16 tensors (including the 4 unused MTP tensors) are eligible for the existing zero-copy path:

- The R003.F.2 Metal backend wraps the single `PROT_READ | MAP_PRIVATE` GGUF mapping once through `fbm_buffer_wrap_nocopy` (`experiments/r003f2-metal-tiled-prefill/forth/metal-backend.fs`, `mt-ensure-mapped`). Page-aligned pointer, aligned length, and `brain-before-unmap` drain ordering were verified on the 27B file in R003.E/F.2; no second weight allocation is needed.
- All 53 BF16 tensor file offsets are multiples of 64 bytes (`% 32 == 0`, `% 4 == 0`), satisfying the dispatch offset 4-byte alignment check (`mt-resolve-weight` / `off 3 and 0=`) and row alignment (`K*2 = 10,240` B for 27B QKV/output; `nextn.eh_proj` `K*2 = 20,480` B). Every tensor range is within `file_size`.
- A BF16 resolver needs `row_bytes = K*2`, `matrix_bytes = (uint64)M*K*2`, overflow-checked bounds against `mt-mapped-size`, and the same 4-byte offset alignment check. In `nocopy` mode this adds **0 B** extra weight allocations and **0** copies. The existing `copy` fallback (`MT-MAX-WEIGHTS = 1024`) can hold 49 BF16 buffers if explicitly requested, but is not needed.
- Because the whole `31.46 GB` mapping is already wrapped in `mt-mapped-buf`, the 4 unused MTP BF16 tensors are mapped but never read; keeping one mapping preserves the existing lifecycle.

## 6. Non-BF16 Facts That Matter for Integration

- `token_embd.weight` on 27B is Q8_0 (`1,350,860,800` B) and decoded on CPU per token; `ssm_conv1d` is F32 (`7,864,320` B) CPU; MTP `blk.64.*` is never executed (`q35-n-layer = 64`).
- Activation-preparation mode B (`bf16-act-reference`) changes numerical semantics to GGML-compatible BF16-rounded activations and requires scratch (`q35-b-bf16` / `q35b-bf16`); mode A remains the default precision-preserving contract. Any Metal BF16 integration must respect the selected `op-bf16-prepare`/`op-bf16-prepare-batch` action rather than assuming raw F32 activations.
- `q35m-sig` / `q35-sig` snapshot the `op-matvec-bf16`, `op-matmul-bf16`, `op-bf16-prepare`, `op-bf16-prepare-batch` action addresses and kernel-contract family fields plus backend execution identity; any replacement binding or backend selector must change these so cached state invalidates.
