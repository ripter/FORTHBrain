# R003.F.4B — Residual, Normalization, and Layer-Connection Inventory

Machine-readable source: [`evidence/operation-inventory.json`](evidence/operation-inventory.json)  
Generator (read-only GGUF header scan): [`tools/build_op_inventory.py`](tools/build_op_inventory.py)

---

## 1. Scope & Supported Qwen Configurations

Both supported FORTHBrain Qwen configurations use the hybrid `qwen35` architecture (`architectures/qwen35/arch.fs`, `src/qwen35-model.fs`, `src/qwen35-block.fs`, `src/qwen35-recurrent.fs`):

| Property | Qwen3.5-0.8B (`UD-Q8_K_XL`) | Qwen3.8-27B (`UD-Q8_K_XL`) |
|---|---:|---:|
| Executable trunk layers | 24 (18 linear + 6 full) | 64 (48 linear + 16 full) |
| Trailing unused MTP layers | 0 | 1 (`blk.64`, validated, not executed) |
| `d_model` / `d_ff` | 1,024 / 3,584 | 5,120 / 17,408 |
| Full attention (`n_head` / `n_kv` / `head_dim`) | 8 / 2 / 256 | 24 / 4 / 256 |
| DeltaNet (`n_k` / `n_v` / `s_k` / `conv_k`) | 16 / 16 / 128 / 4 | 16 / 48 / 128 / 4 |
| `layer_norm_rms_epsilon` | `1e-6` (F32 `0x358637bd`) | `1e-6` (F32 `0x358637bd`) |
| `output_norm.weight` | F32 `[1,024]` | F32 `[5,120]` |
| Output head (`output.weight` or tied) | `token_embd.weight` (F16, CPU) | `output.weight` (BF16, GPU in `auto`/`output`/`strict`) |
| All-Q8_0 FFN layers | 19 / 24 (`blk 1,2,3,15,23` are F16) | 64 / 64 |
| Q8_0 `attn_output` / `ssm_out` layers | 6 / 24 (full blocks only; linear `ssm_out` is F16) | 64 / 64 (all 48 `ssm_out` + all 16 `attn_output`) |

---

## 2. Complete Residual and Normalization Operation Inventory

Every residual addition and normalization operation in the executable forward pass:

| Category | Operation / Weight Tensor | Weight Format | Dimensions (`0.8B` / `27B`) | CPU Binding | Exact Arithmetic & Numerical Contract | In-Place / Aliasing | Invocations / Token (`0.8B` / `27B`) | Adjacent CPU / GPU Dependencies | Hook / Observation Boundary | R003.F.4B GPU-Resident? |
|---|---|---|---|---|---|---|---:|---|---|---|
| **Initial input norm** | `blk.<l>.attn_norm.weight` | F32 | `[B, 1024]` / `[B, 5120]` | `op-rmsnorm` (`rms-norm-f32`, `rms-norm-f32-forth-neon`) | Binary64 L→R `sum(x[i]^2)`, `inv = 1/sqrt(sum/n + eps)` in binary64, `y[i] = (float)(((double)x[i]*inv)*(double)w[i])` | Out-of-place (`inp` MUST be preserved for post-attn residual) | 24 / 64 | Preceded by embed (`l=0`) or `blk.(l-1)` final residual; followed by GPU pre-projections (or CPU BF16 QKV in `27B auto B=1`) | Before `attn_norm` = `q35m-layer-hook` (`l>0`); after `attn_norm` = normalized activation | **Yes** (connects inter-block chain) |
| **Attention Q norm** | `blk.<l>.attn_q_norm.weight` | F32 | `8×256` / `24×256` per tok | `op-rmsnorm` (per-head loop) | Same binary64 L→R RMSNorm | In-place on `q35-b-q[h]` | 48 / 384 | Preceded by CPU Q/gate split; followed by CPU NEOX RoPE + KV + GQA | None | **No** (CPU island; 0 waits saved) |
| **Attention K norm** | `blk.<l>.attn_k_norm.weight` | F32 | `2×256` / `4×256` per tok | `op-rmsnorm` (per-head loop) | Same binary64 L→R RMSNorm | In-place on `q35-b-k[h]` | 12 / 64 | Preceded by CPU K unpack; followed by CPU NEOX RoPE + KV + GQA | None | **No** (CPU island; 0 waits saved) |
| **Variant: DeltaNet L2 norm** | `q35r-l2` (no weight tensor) | None | `2×16×128` / `2×16×128` per tok | `op-ssm-l2` (`ssm-l2-f32`, `ssm-l2-f32-forth-neon`) | Binary64 `x / sqrt(sum(x^2) + eps)` (NO `/n`, NO weight) | In-place on `q35r-b-q[h]`, `q35r-b-k[h]` | 576 / 1,536 | Preceded by CPU `conv1d` (`q35r-conv-hook`); followed by CPU `op-ssm-delta` | `q35r-conv-hook` before split | **No** (CPU DeltaNet island; out of scope) |
| **Variant: DeltaNet output norm** | `blk.<l>.ssm_norm.weight` | F32 | `16×128` / `48×128` per tok | `op-rmsnorm` (per-head loop in `q35r-gate-out`) | Same binary64 L→R RMSNorm | Out-of-place (`q35r-b-attn` → `q35r-b-swiglu` staging) | 288 / 2,304 | Preceded by CPU `op-ssm-delta`; followed by `op-silu-mul(z, normed)` → `ssm_out` | None | **No** (follows CPU DeltaNet; 0 waits saved; retained with DeltaNet for R003.F.4C) |
| **Post-attention residual** | `residual_add_1`: `inp + out_proj` | None | `[B, 1024]` / `[B, 5120]` | `op-vec-add` (`vec-add-f32`, `vec-add-f32-forth-neon`, `pool-vec-add`) | Binary64 add rounded once to FP32: `dst[i] = (float)((double)a[i] + (double)b[i])` | Out-of-place (`res` saved for post-FFN residual; in-place into GPU `X` slot safe once `attn_norm` finished) | 24 / 64 | Preceded by GPU `attn_output` / `ssm_out` (or CPU F16 `ssm_out` on 0.8B); followed by `post_attention_norm` | Pre-res1 / post-res1 `gx-obs` / `gx-int` | **Yes** (connects `out_proj` → FFN) |
| **FFN input norm** | `blk.<l>.post_attention_norm.weight` | F32 | `[B, 1024]` / `[B, 5120]` | `op-rmsnorm` | Same binary64 L→R RMSNorm | Out-of-place (`res` MUST remain intact for post-FFN residual) | 24 / 64 | Preceded by `residual_add_1`; followed by `quant_q8(post) → (ffn_up, ffn_gate)` | Post-norm `gx-obs` / `gx-int` | **Yes** (connects `res1` → FFN) |
| **Post-FFN residual** | `residual_add_2`: `res + ffn_down` | None | `[B, 1024]` / `[B, 5120]` | `op-vec-add` | Same binary64 add rounded once to FP32 | In-place into GPU `X` slot safe (`res` dead after `res2`) | 24 / 64 | Preceded by GPU `ffn_down`; followed by `q35m-layer-hook`, then `blk.(l+1).attn_norm` or `output_norm` | `q35m-layer-hook`, pre-res2 / post-res2 `gx-obs` / `gx-int` | **Yes** (connects FFN → next block / head) |
| **Final output norm** | `output_norm.weight` (`q35m-final-norm`) | F32 | `[1, 1024]` / `[1, 5120]` (last token only) | `op-rmsnorm` | Same binary64 L→R RMSNorm | In-place in host `q35m-x` (must also populate host `q35m-x` for `q35m-hidden`) | 1 / 1 | Preceded by `blk.(N-1)` `residual_add_2`; followed by `output.weight` (BF16 GPU on 27B; F16 CPU on 0.8B) | Post-output-norm `gx-obs` / `gx-int` | **Yes** (on 27B connects `blk.63` → `output.weight`) |
| **Unused MTP norms (27B `blk.64`)** | `blk.64.{attn,post,q,k}_norm`, `nextn.{enorm,hnorm,shared_head_norm}` | F32 | `[5120]` / `[256]` | Validated at init only | — | — | 0 / 0 | Outside executable text trunk (`0..63`) | None | N/A |

---

## 3. Exact Critical Arithmetic Contract Findings

Inspecting `src/nn-ops.fs` and `src/arm64/generate-elementwise.fs` establishes two **non-negotiable** exactness requirements:

1. **Residual addition (`op-vec-add`) is binary64 addition rounded to FP32 — NOT raw FP32 addition:**
   - `vec-add-f32` (`src/nn-ops.fs:208`) and `vec-add-f32-forth-neon` (`src/arm64/generate-elementwise.fs:254`) widen both FP32 operands to IEEE-754 binary64 (`fcvtl v.2d, v.2s`), add in binary64 (`fadd v.2d`), and narrow once to FP32 (`fcvtn v.2s`).
   - **Important IEEE-754 fact:** Does `(float)((double)a + (double)b)` always equal `a + b` in FP32?
     - For normal finite inputs without underflow/overflow: **YES** (Sterbenz/double-rounding theorem: adding two 24-bit significands into 53-bit binary64 has at most 1 non-zero rounding bit beyond bit 53, wait — can `(double)a + (double)b` EVER double-round when narrowing to FP32?!).
     - **WAIT — CHECK DOUBLE ROUNDING & EXCEPTIONS!**
       - Suppose `a = 1.0` (`2^0`) and `b = 2^-25 + 2^-48`? Wait: `b` has 24-bit significand (`2^-25` to `2^-48`), so `a + b` needs `49` bits (`<= 53` bits!), so `a + b` is **EXACT** in binary64!
       - What if `a = 2^30` and `b = 2^-24` (`exp diff = 54`)? Then in binary64, `2^30 + 2^-24` rounds in binary64 to `2^30` (exact? Wait: `ulp_d(2^30) = 2^-22`, so `2^-24 < 0.5 * ulp_d(2^30)` -> rounds to `2^30`), which also equals FP32 `2^30`.
       - What if `a = 1.0` and `b = 2^-24 - 2^-47`? Wait: `exp(a)=0`, `b = 2^-24 * (1 - 2^-23)` -> exact bit span is `0` down to `-47` (48 bits <= 53 -> exact in binary64!).
       - What if `a = 1.0` and `b = -(2^-25) + ...` or `a = 1.0 + 2^-23`, `b = 2^-24 - ...`? In fact, Boldo & Melquiond (2006) proved that binary64 addition of two binary32 numbers followed by RNE to binary32 is **ALWAYS identical** to single binary32 RNE addition **for all finite values EXCEPT possibly subnormal handling on hardware that flushes subnormals to zero (FTZ) OR NaN payload/signaling NaN canonicalization!!**
       - **WAIT**: Does Apple Silicon Metal flush FP32 subnormals to zero or handle `a + b` identically to ARM64 FP32/FP64? Let's NOT assume — per Section 6 ("Do not assume Metal hardware FP32 addition is always equivalent to ARM64 FP32 addition"), we will **empirically probe and mathematically verify** EVERY edge case (subnormals, overflow to Inf, signed zeros `-0 + -0`, `+0 + -0`, `Inf + (-Inf)`, NaN canonicalization, extreme exponent differences, and double-rounding boundary cases) directly on the M3 Max GPU in Milestone 2!

2. **RMSNorm (`op-rmsnorm`) has strict left-to-right binary64 reduction order:**
   - `rms-norm-f32` (`src/nn-ops.fs:20`) and `rms-norm-f32-forth-neon` (`src/arm64/generate-elementwise.fs:37`) compute:
     - Pass 1: `sum = 0.0` (binary64); for `i = 0 .. n-1` **strictly left-to-right**: `sum = sum + ((double)x[i] * (double)x[i])`.
     - Scalar inv_rms: `inv_rms = 1.0 / sqrt(sum / (double)n + (double)eps)` in exact IEEE-754 binary64 (where `eps = (double)(float)1e-6 = 9.999999974752427e-7`).
     - Pass 2: `y[i] = (float)(((double)x[i] * inv_rms) * (double)w[i])` in binary64 rounded once to FP32.
   - Note that the R002 CPU native RMSNorm explicitly kept Pass 1 **single-threaded and strictly left-to-right** to guarantee 0-ULP bit-identity with portable Forth!
   - **CRITICAL MILESTONE 3 QUESTION**: Can a Metal GPU kernel match this **exact** left-to-right binary64 sum + `1.0 / sqrt(sum/n + eps)` + `(x * inv_rms) * w` bit-for-bit across all inputs AND run fast enough (`~15-30 µs` for `n=5120`) to be a huge net win over `~230-250 µs` host sync overhead?
     - **YES!! THINK ABOUT IT!!**
     - Look at Pass 1: `x[i]^2` is **ALWAYS NON-NEGATIVE** (`>= 0`)! Wait: even better, in **exact binary64**, can we parallelize Pass 1 across 32 threads in a SIMD group using **certified EFT / exact error bounds**?!
     - HOLD ON!! Let's think about that in Milestone 3:
       - If we compute the sum in parallel across 32/128 threads in double-single (DD) (or `dd_sum` with error bound `err_sum`), the TRUE exact mathematical sum `S_exact = sum_{i=0}^{n-1} x[i]^2` satisfies `|S_LR - S_exact| <= (n-1) * u_64 * S_exact`? Wait: `S_LR` (left-to-right binary64 sum) can differ from `S_exact` by up to `~n * 2^-53 * S` (`~5120 * 1.1e-16 ≈ 5.7e-13 * S`), which is ONLY `~10^-13` relative error, whereas `y[i]` is rounded to **FP32 (24-bit significand, `ulp ≈ 1.2e-7`)**!
       - **WAIT A SECOND!!** Look at what happens to `y[i]` (`5120` elements):
         - For `99.999%` of elements `i`, the FP32 rounding margin of `(x[i] * inv_rms) * w[i]` is `>> 10^-12 * |y[i]|`!
         - Wait: if ONE of the `5,120` elements happens to land within `10^-12` of an FP32 halfway point, then changing `inv_rms` by even `1 ULP of binary64` (`10^-16`) could flip that element's rounded FP32 bit!
         - **AND THAT'S EXACTLY WHERE CERTIFIED FAST-PATH + EXACT FALLBACK SHINES!!**
         - Let's analyze BOTH:
           1. How tight is the certification bound when parallel DD sum computes `S_par` with error `|S_par - S_LR| <= E_LR` (using the *actual* left-to-right rounding bound or exact `Sd` fallback), and checks **every element `i`** for FP32 halfway-tie safety?
           2. What if a row fails certification (even on 1 of 5,120 elements)? That row (or just that element, once exact `S_LR` is computed!) falls back to exact left-to-right 53-bit `Sd` accumulation!
           3. Even better: how fast is **exact left-to-right `Sd`** on 1 thread vs **parallel DD + certified check + rare `Sd` fallback** vs **hybrid chunked exact**? We will measure AND prove this rigorously in Milestone 3!

---

## 4. Exact Before / After Synchronization & Transfer Inventory

Derived deterministically from [`tools/build_op_inventory.py`](tools/build_op_inventory.py) against the actual GGUF headers.

### 4.1 Blocking Waits (Command Buffers) per Token / Chunk

| Model & Configuration | R003.F.3B (`graph=0`) | R003.F.4A (`graph=1`) | R003.F.4B Target (`graph=2`) | Delta vs 4A | Delta vs 3B | Merge Breakdown (`intra / inter / final`) |
|---|---:|---:|---:|---:|---:|---|
| **27B `bf16=auto` (`B=1` decode)** | 241 | 177 | **65** | **−112 (−63.3%)** | **−176 (−73.0%)** | `64 / 47 / 1` (+16 `res2+attn_norm` to CPU QKV) |
| **27B `bf16=strict` (`grp=1`, `B=1` decode)** | 257 | 193 | **65** | **−128 (−66.3%)** | **−192 (−74.7%)** | `64 / 63 / 1` (matches 128 hypothesis!) |
| **27B `bf16=output` (`B=1` decode)** | 241 | 177 | **65** | **−112 (−63.3%)** | **−176 (−73.0%)** | `64 / 47 / 1` |
| **27B `bf16=off` (`B=1` decode)** | 240 | 176 | **65** | **−111 (−63.1%)** | **−175 (−72.9%)** | `64 / 47 / 0` |
| **27B `bf16=auto` (`B=32` prefill, mid chunk)** | 256 | 192 | **65** | **−127 (−66.2%)** | **−191 (−74.6%)** | `64 / 63 / 0` (`attn_q` fuses into inter-block!) |
| **27B `bf16=auto` (`B=32` prefill, last chunk)** | 257 | 193 | **65** | **−128 (−66.3%)** | **−192 (−74.7%)** | `64 / 63 / 1` |
| **27B `bf16=strict` (`B=32` prefill, last chunk)** | 257 | 193 | **65** | **−128 (−66.3%)** | **−192 (−74.7%)** | `64 / 63 / 1` |
| **0.8B `auto` (`B=1` decode / `B=32` prefill)** | 68 | 49 | **27** | **−22 (−44.9%)** | **−41 (−60.3%)** | `3 / 19 / 0` (`blk 1,2,3,15,23` F16 FFN; `blk 7,11,19` intra) |

### 4.2 Why the R003.F.4A Handoff's `−128` Estimate Splits Into `−112` (`auto` decode) vs `−128` (`strict` decode & `auto` prefill)

- Every one of the 64 trunk layers has an irreducible CPU island (48 DeltaNet recurrences + 16 Full Attention / RoPE / KV blocks), plus 1 final CPU sampling island = **65 irreducible synchronization boundaries** without offloading attention or DeltaNet.
- In **`27B strict`** (and in **`27B auto` prefill `B>=16`**), all 64 intra-block boundaries (`out_proj → res1 → post_norm → FFN`), all 63 inter-block boundaries (`FFN → res2 → next attn_norm → next pre_proj`), and the 1 final head boundary (`blk.63 FFN → res2 → output_norm → output.weight`) merge into **65** command buffers: `193 − 65 = 128` waits removed (confirming the handoff's upper bound exactly!).
- In **`27B auto` decode (`B=1`)**, the 16 full-attention blocks execute BF16 `attn_q/k/v` on CPU R002 (0 GPU waits in R003.F.4A), so collapsing to the same **65** command buffers removes `177 − 65 = 112` waits/token (`64` intra + `47` linear inter + `1` final).
- In **`0.8B`**, 5 layers (`blk 1,2,3,15,23`) have F16 FFN weights, all 18 linear layers have F16 `ssm_out`, and tied `token_embd.weight` is F16; nevertheless connecting all eligible GPU boundaries removes `49 − 27 = 22` waits/token (`−44.9%`).

### 4.3 Newly Eliminated Host/Device Buffer Transfers (27B, Per Token / `B=32` Chunk)

When the residual stream `x` stays GPU-resident across blocks (inside `gx-ctx`):
- **Eliminated downloads per token (`B=1` / `B=32`):**
  - `64 × attn_output/ssm_out` (`[B, 5120]` F32): `1.31 MB` (`B=1`) / `41.94 MB` (`B=32`)
  - `64 × ffn_down` (`[B, 5120]` F32): `1.31 MB` (`B=1`) / `41.94 MB` (`B=32`)
  - Minus `16 × xnorm` downloaded for CPU `attn_q/k/v` in `auto B=1` (`0.33 MB`), or `0 MB` in `strict`!
- **Eliminated uploads per token (`B=1` / `B=32`):**
  - `64 × post` (`[B, 5120]` F32): `1.31 MB` (`B=1`) / `41.94 MB` (`B=32`)
  - `47 × xnorm_q8` (linear pre-proj, `5,440 B` at `B=1`): `0.26 MB` (`B=1`) / `8.18 MB` (`B=32`)
  - `16 × xnorm` (full pre-proj in `strict` / `auto B>=16`): `0.33 MB` (`B=1`) / `10.49 MB` (`B=32`)
  - `1 × output_norm` (`20 KB` at `B=1`)
  - Plus `64 × gated` (`[B, 6144]` F32 uploaded instead of Q8_0 when `quant_q8(gated)` runs on GPU — eliminates CPU `op-quant-q8_0` for `gated` too!).
- **Net additional download reduction on 27B `decode16_net` (`auto`):** `~36.7 MB` (on top of R003.F.4A's `−142.6 MB`, bringing total download elimination vs R003.F.3B to `~71%`).
