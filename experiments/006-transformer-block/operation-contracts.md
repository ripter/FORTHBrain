# Experiment 006 — Operation Contracts & Replaceable Boundaries

## 1. Transformer Block Interface (`src/transformer-block.fs`)

- **`tb-alloc ( max-seq -- )`**: requires an open Llama-architecture Brain (`?brain-open`, `?matvec-quiescent`). Reads hyperparameters from GGUF metadata and allocates reusable contiguous scratch buffers for sequence lengths `1..max-seq` (`1,255,232` bytes for `max-seq = 32`, `315,104` bytes for `max-seq = 8`).
- **`tb-free ( -- )`**: verifies `?matvec-quiescent` and frees all scratch buffers.
- **`tb-scratch-bytes ( -- u )`**: returns total allocated scratch size in bytes.
- **`brain-embed-tokens ( tok-ids-addr dst-f32 seq -- )`**: dequantizes `seq` real token embeddings (indexed by cell array `tok-ids-addr`) directly from mapped `token_embd.weight` (`Q8_0`) into contiguous `[seq, d_model]` FP32 `dst-f32`.
- **`transformer-block-forward` / `op-transformer-block ( inp out pos0 seq blk-idx -- )`**:
  - `inp`: `[seq, d_model]` contiguous IEEE binary32 input hidden states (read-only; verified immutable).
  - `out`: `[seq, d_model]` contiguous IEEE binary32 output hidden states (may alias `inp` safely because `inp` is read only through Step 5 into `tb-ffn-inp`, while `out` is written in Step 10 from `tb-ffn-inp + tb-ffn-down`).
  - `pos0`: starting integer position (`>= 0`; token `t` receives RoPE position `pos0 + t`).
  - `seq`: sequence length (`1 <= seq <= tb-max-seq`; rejected otherwise).
  - `blk-idx`: block index (`0 <= blk-idx < llama.block_count`; rejected otherwise).
- **Inspectable intermediate scratch buffers** (valid until next `transformer-block-forward` or `tb-free`):
  `tb-attn-norm`, `tb-q-pre`, `tb-k-pre`, `tb-q` (post-RoPE), `tb-k` (post-RoPE), `tb-v`, `tb-attn-ctx`, `tb-attn-out`, `tb-ffn-inp`, `tb-ffn-norm`, `tb-ffn-gate`, `tb-ffn-up`, `tb-ffn-mid`, `tb-ffn-down`.

## 2. Numerical Primitive Contracts (`src/quantize.fs`, `src/nn-ops.fs`)

All FP32 buffers are contiguous IEEE binary32; internal scalar reductions use IEEE binary64 on Gforth's FP stack (with explicit binary32 rounding `>f32` in the activation quantizers to match GGML's FP32 quantizer arithmetic).

| Word | Stack Effect | Precision & Invariants |
|---|---|---|
| `f>f16` | `( F: r -- ) ( -- u16 )` | Exact IEEE binary64 → binary16 round-to-nearest-even (normals, subnormals, overflow → `±Inf`, underflow → `±0`, `NaN`). |
| `quantize-f32>q8_0-scalar` | `( src-f32 dst-q8 n -- )` | `n % 32 == 0`; `d = float32(amax / 127)`, `qs[j] = clamp(rint(float32(x[j] * inv_d)), -127, 127)`. Bit-identical to ARM64 GGML `quantize_row_q8_0` (`vcvtnq_s32_f32`). Zero blocks emit `d = 0, qs = 0`. |
| `quantize-f32>q8_1-scalar` | `( src-f32 dst-q8_1 n -- )` | Same as `q8_0` plus `s = f>f16(float32(d * sum(qs)))` at offset `2` (`36 B/block`). |
| `dequant-q8_0-row` | `( src-q8 dst-f32 n -- )` | Decodes `n` (`n % 32 == 0`) `Q8_0` elements into FP32 via `f16-fast`. |
| `gemv-q4_1-q8_1-scalar` | `( W x-q8_1 y M K -- )` | `K % 32 == 0`; exact integer block dot + binary64 `(d_w*d_x)*sumi + (m_w*s_x)` → FP32 store. Operates directly on mapped `Q4_1` bytes with zero weight conversion. |
| `rms-norm-f32` | `( x w y n -- ) ( F: eps -- )` | `mean = (1/n) sum x_i^2`, `y_i = x_i / sqrt(mean + eps) * w_i`. |
| `rope-norm-f32` | `( vec n-head head-dim pos -- ) ( F: freq-base -- )` | In-place Llama NORM RoPE rotating consecutive pairs `(2i, 2i+1)` with `theta = pos * freq_base^(-2i / head_dim)`. |
| `softmax-f32` | `( x y n -- )` | Numerically stable max-subtracted softmax (`exp(x_i - max) / sum`); handles `±1000` without overflow/NaN; normalizes to `1.0`. |
| `silu-mul-f32` | `( gate up dst n -- )` | `dst_i = (gate_i / (1 + exp(-gate_i))) * up_i`. |
| `vec-add-f32` | `( a b dst n -- )` | `dst_i = a_i + b_i` (safe in-place). |
| `causal-gqa-attn-f32` | `( Q K V out seq nh nkv hd sbuf -- )` | Causal GQA (`h_kv = h / (nh / nkv)`), scale `1 / sqrt(hd)`, strict masking (`s > t` never read or accumulated). |

## 3. Replaceable `Defer` Boundaries (Experiment 004 Pattern)

Late-bound only at meaningful layer-operation boundaries (never inside elementwise inner loops):
- `op-quant-q8_0`, `op-quant-q8_1`, `op-matvec-q4_1`, `matvec-q4-q8` (Exp 004)
- `op-rmsnorm`, `op-rope`, `op-silu-mul`, `op-attn`, `op-transformer-block`

All binding replacements obey Experiment 004's single-controller quiescent-boundary policy (`?matvec-quiescent`) and dictionary-lifetime rules.
