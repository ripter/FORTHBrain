# R003.F.4D — Full-Attention Dependency Inventory

Date: 2026-12-22. Branch: `feature/metal-full-attention`.
Starting commit: `e0e70117f14f3425212d51e10a5e3621e3bd89e4` (`main`, R003.F.4C.3
closeout). Prior assignment verified complete and merged (`f85f721`), graph=3
is opt-in, graph=2 is the Metal default, ordinary CPU is the non-Metal default.

## 1. Verified model geometries (read from actual GGUF headers)

Geometry and tensor types were inspected from the actual GGUF headers/tensor
directory during M1 and are re-verified by runtime counters in
`evidence/memory-characterization.json` and `evidence/whole-model/qualify-*.log`.

| Field | Qwen3.5-0.8B-UD-Q8_K_XL.gguf | Qwen3.8-27B-UD-Q8_K_XL.gguf |
|---|---:|---:|
| bytes | 1,186,443,520 | 31,457,991,680 |
| SHA-256 | `167183ae…23662805` | `af36ecb6…2d990377` |
| configuration id | `qwen35-0.8b` | `qwen35-27b` |
| executable trunk layers / block_count | 24 / 24 | 64 / 65 (1 trailing MTP, not executed) |
| `full_attention_interval` | 4 | 4 |
| full-attention blocks | 3,7,11,15,19,23 | 3,7,11,15,19,23,27,31,35,39,43,47,51,55,59,63 |
| `n_full` | 6 | 16 |
| linear-attention blocks (`n_linear`) | 18 | 48 |
| `d_model` | 1024 | 5120 |
| `d_ff` | 3584 | 17408 |
| `n_head` / `n_kv` / group ratio | 8 / 2 / 4 | 24 / 4 / 6 |
| `head_dim` (key = value length) | 256 | 256 |
| `n_rot` (NEOX text RoPE dims) | 64 | 64 |
| `rope.freq_base` | 10,000,000 | 10,000,000 |
| `rms_norm_eps` (f32) | 9.99999997475243e-7 | 9.99999997475243e-7 |
| Q projection width `2*n_head*head_dim` | 4096 | 12,288 |
| Q/K/V KV width `n_kv*head_dim` | 512 | 1024 |
| attention value width `n_head*head_dim` | 2048 | 6144 |
| vocab / final logits | 248,320 | 248,320 |

### Tensor types per block (GGUF type codes: 1=F16, 8=Q8_0, 30=BF16)

0.8B full-attention blocks:

| block | q | k | v | o | ffn_gate/up/down |
|---:|---:|---:|---:|---:|---:|
| 3 | 1 | 1 | 8 | 8 | 1,1,1 |
| 7 | 8 | 8 | 8 | 8 | 8,8,8 |
| 11 | 8 | 8 | 8 | 8 | 8,8,8 |
| 15 | 1 | 1 | 8 | 8 | 1,1,1 |
| 19 | 8 | 8 | 8 | 8 | 8,8,8 |
| 23 | 1 | 1 | 8 | 8 | 1,1,1 |

0.8B linear blocks: `attn_qkv` Q8_0, `attn_gate`/`ssm_beta`/`ssm_alpha`/`ssm_out`
F16, FFN Q8_0. Final output head is tied `token_embd.weight` (F16).

27B full-attention blocks (all 16 identical): q/k/v **BF16 (30)**, o Q8_0 (8),
FFN gate/up/down Q8_0 (8). All 27B linear blocks are Q8_0. `output.weight` BF16
(30); `token_embd.weight` Q8_0.

Note: `head_dim=256` (not 64). The Forth-authored ARM64 generic NEON paths are
used for scores and V accumulation; `grp` is 4 (0.8B) / 6 (27B), so the
`neon-gqa3` 3:1 fast path does not apply.

## 2. Actual full-attention execution path in graph=3

Entry points (`src/qwen35-model.fs`):

- single token: `q35m-core-inner` -> `q35m-layer` -> `q35-block-token` ->
  `q35-block-inner` (`src/qwen35-block.fs`);
- batched prefill chunk (`B>=2`): `q35m-chunk-core` ->
  `q35-block-batch` -> `q35-block-batch-inner`.
- `q35m-layer` sets `q35-kv-len-v = committed_length` before each full block;
  `q35-write-kv` writes slot `len` and increments `kv-len`. Positions are
  strictly increasing, so populated slot index equals position for the
  ordinary contiguous contract; the CPU also stores `q35-pos-base[slot]`.

Per full-attention block, the CPU path performs:

1. **attn_norm**: `op-rmsnorm` (native `rms-norm-f32-forth-neon` when
   `METAL_ELEM=native` and native backend active; exact left-to-right binary64
   sum + `1/sqrt(sum/n + eps)` + `(x*inv)*w` rounded to f32) `[B, d_model]`.
2. **Q/K/V projections** (batched `op-gemm-shared` / single `op-gemv-shared`):
   `attn_q` M=`2*n_head*head_dim`, K=`d_model`; `attn_k`,`attn_v`
   M=`n_kv*head_dim`, K=`d_model`. Weight types as above; Q/K/V are BF16
   (27B; under `bf16=auto` graph=2/3 handles some shapes on CPU), F16 (0.8B
   blocks 3/15/23 CPU), or Q8_0 (0.8B blocks 7/11/19 GPU).
3. **Q/gate split**: bitwise copy from interleaved `[q(hd), gate(hd)]` per head
   into `q35-b-q [B, n_head*hd]` and `q35-b-gate [B, n_head*hd]`.
4. **per-head Q RMSNorm**: `op-rmsnorm` over `n_head` rows x `head_dim`
   with F32 `attn_q_norm.weight`; same for **K RMSNorm** over `n_kv` rows with
   `attn_k_norm.weight`. Binary64 L->R contract identical to full-row RMSNorm.
5. **RoPE** (`q35-rope-neox`): text-only M-RoPE -> NEOX rotation of the first
   `n_rot=64` dims in pairs `(k, k+n_rot/2)` using binary64
   `theta = (pos * pow(freq_base, -2*k/n_rot))`, Gforth
   `fsincos` (binary64 sin/cos), then
   `p[k]=f32(x0*c - x1*s)`, `p[k+half]=f32(x0*s + x1*c)` where each binary64
   product/sub/add is rounded to binary64 before the final f32 store.
   Applied to `n_head` Q rows and `n_kv` K rows per token.
6. **KV cache write** (`q35-write-kv`): copies K/V f32 row into
   `q35-k-base/q35-v-base` at layer offset `q35-slot(blk)*cap*kv_dim`
   (plus slot `kv-len`), stores `pos` in `q35-pos-base[slot]`, increments
   `q35-kv-len-v` / `q35-kv-dirty`. FP32 representation, K and V stored
   separately. Capacity 4096 on 27B = 536,870,912 B K+V (16 layers);
   on 0.8B = 100,663,296 B (6 layers), plus positions/scores.
7. **Causal GQA attention** (`op-attn-cached` = native
   `causal-gqa-attn-cached-neon-stages`):
   - head mapping `hkv = h / (n_head/n_kv)`;
   - scale `f32(1/sqrt(head_dim))` (exactly 0.0625 for hd=256);
   - **scores**: `attn_scores_1h_forth_neon` general path (`hd!=64`): 4-lane
     f32 FMA accumulation `v0.4s = fmla(v0, q[4j..], k[4j..])` over 64 chunks,
     `fadd` tree `(l0+l1)+(l2+l3)`? actual arm code: `faddp v0.4s,v0.4s` then
     `faddp s0,v0.2s` giving `(l0+l1)+(l2+l3)`? (v0 becomes [l0+l1,l2+l3,
     l0+l1,l2+l3], then s0 = v0[0]+v0[1]); then `fmul s0,scale` f32.
   - **softmax** (`softmax-f32`, portable Forth binary64 even under
     `METAL_ELEM=native`): max over f32 scores via Gforth `fmax`; for
     `i=0..nvalid-1`: `e=fexp((double)score[i]-(double)max)` in binary64 libm
     exp, store `y[i]=f32(e)`, accumulate `total += e` in **binary64
     left-to-right**; `inv = 1.0/total` binary64 RNE; `y[i]=f32((double)y[i]
     * inv)`. In-place on scores buffer.
   - **V accumulation** (`attn_vsum_1h_forth_neon` general path): zero out
     `hd` outputs; for each position, `s0=probs[i]` and for each 4-float chunk
     `out += fma(prob, v_chunk)` in f32, sequential over positions.
   - causal bound `nvalid = number of stored positions <= pos` = `pos+1` in
     the contiguous contract.
8. **Attention output gate**: `op-sigmoid-mul` on `n_head*head_dim` elements:
   `dst=f32(x * (1/(exp(-(double)gate)+1)))` binary64 libm exp, matching
   native `sigmoid_mul_f32_forth_neon` / `sigmoid-mul-f32`. Legacy
   `q35-attn-gate-hook` is called in-place on the gated vector.
9. **attn_output projection**: Q8_0 (all full blocks both models) M=`d_model`,
   K=`n_head*head_dim`.
10. **residual add 1**: `op-vec-add` native `f32((double)a+(double)b)`.
11. **post_attention_norm**: `op-rmsnorm`.
12. **FFN**: Q8_0 gate/up (or F16 on 0.8B blocks 3/15/23 CPU), `op-silu-mul`
    exact binary64 `f32((g/(exp(-g)+1))*u)` (cutlass layout: gate,up order;
    legacy `q35-ffn-act-hook` called on SwiGLU), `ffn_down` M=`d_model`,
    K=`d_ff`.
13. **residual add 2**: `op-vec-add` to `out`; legacy `q35m-layer-hook` on
    `out`; `op-layer-post` / graph=3 deferral machinery may keep residual on
    GPU for adjacent graph=3 blocks.
14. After last block: `output_norm` (`op-rmsnorm` on last token row),
    `output.weight` BF16 GPU (existing `bf16_a6` exact) -> full logits; single
    blocking wait in graph=2/3 (final logits only for linear layers).

## 3. Operations already qualified on Metal

| Operation | Existing qualified implementation | Graph use |
|---|---|---|
| Q8_0 projection (fused2 order) | `q8_0_projection_fused2*` TIER-METAL-FUSED2-EXP | attn_output, FFN, linear Q8 |
| BF16 projection | `bf16_a6_strict_dd_cert_s8{,_b4}` TIER-FUSED2 | output.weight, BF16 Q/K/V |
| strict RMSNorm full row | `rmsnorm_f32_exact` (3-stage certified, R003.F.4B) | attn_norm, post norm, output norm |
| strict head RMSNorm (128) | `rmsnorm_head_f32_exact` (R003.F.4C.3) | DeltaNet ssm_norm (cols=128) |
| strict residual add | `vec_add_f32_exact` | residual adds |
| strict Q8 quant | `quantize_f32_q8_0_exact` | projection inputs |
| strict SiLU*mul | `silu_mul_f32_exact` | FFN SwiGLU |
| strict sigmoid | `ssm_sigmoid_f32_exact` | DeltaNet beta (sigmoid only) |
| strict L2 norm, Conv1D, DeltaNet | R003.F.4C.3 kernels | linear layers |
| graph=2/3 command-group graph | `gx-ctx`, 25 slots, hazards, taps | all layers |

## 4. Gaps in graph=3 (what R003.F.4D must build or bound)

1. Full-attention blocks are not handled by graph hooks; `mt-layer-pre`
   flushes and returns false for them on 27B decode, so the whole block runs on
   CPU. Each full layer contributes a host wait + residual download/upload.
   27B: 16 full blocks + final logits = **17 blocking waits/forward call**.
2. **BF16 Q/K/V GPU promotion**: under default `bf16=auto`, 27B Q/K/V BF16
   projections at B=1 run CPU. The exact TIER-FUSED2 `bf16_a6*` kernels are
   qualified but graph=4 must force them for full-attention blocks to remove
   that boundary.
3. **Q/K head RMSNorm at `cols=256`**: existing exact kernel supports general
   cols (qualified n=128,256,5121), but needs an attention layout/stride test
   and qualification (interleaved QG stride 2*hd for Q).
4. **RoPE (NEOX, n_rot=64)**: no Metal implementation. Needs exact binary64
   `pow`/`sincos` coefficients or cached coefficient table generated by the
   incumbent Forth binary64 operations, plus exact binary64 multiply/add/sub
   and f32 rounding.
5. **KV cache**: entirely CPU host buffers; no GPU persistent per-context
   ownership, no GPU write/read path, no layer ownership/state machine.
6. **Strict attention scores**: need exact f32 FMA (single rounding, no device
   FTZ/DAZ, no NaN canonicalization) in NEON's 4-lane reduction order and f32
   scale multiply.
7. **Strict softmax**: needs binary64 `fexp` matching libm across normal,
   subnormal/extreme, rounding-boundary and exceptional inputs; exact binary64
   left-to-right total sum; binary64 reciprocal; f32 store of exp; f32 final
   probability.
8. **Strict V accumulation**: f32 FMA chain sequential over positions for each
   V dimension, head-mapped, no FTZ.
9. **Attention sigmoid gate**: `x * sigmoid(gate)` in binary64 -> f32 (existing
   `ssm_sigmoid_f32_exact` covers sigmoid only, not the product with x).
10. **Batched attention**: causal per-token boundaries within a prefill chunk
    (token `t` sees slots `0..L0+t`).
11. **Full-block post attention**: `attn_output` Q8 + residual + norm + FFN +
    residual must join the existing open command buffer without host roundtrip;
    legacy hooks and activation taps must split/fallback correctly.
12. **Diagnostics/lifecycle**: KV ownership transitions, reset/invalidations,
    graph switching, fault injection, independent contexts, memory reporting,
    CLI/server selection of graph=4.

## 5. Incumbent fidelity items requiring explicit protection on Metal

- Apple GPU probes (R003.F.4C.2): DAZ subnormal inputs, FTZ subnormal outputs,
  contraction `a*b+c` -> FMA, no reassociation, NaN payload canonicalization
  (device), signed-zero rules preserved.
- Therefore strict attention kernels must either use integer/software binary64
  (`Sd`) or guard hardware f32 paths against subnormal/NaN/Inf and exact
  rounding-boundary fallbacks; never silently accept FTZ or canonicalized NaN.
- Persistent KV representation stays IEEE binary32; no reduced precision,
  no transposition/re-layout that changes bit values; unpopulated capacity is
  never read or zeroed on ordinary replay.
