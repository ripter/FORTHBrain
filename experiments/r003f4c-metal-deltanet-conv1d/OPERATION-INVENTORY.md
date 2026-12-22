# R003.F.4C — Linear-Attention (Gated DeltaNet & Conv1D) Dependency Inventory

Machine-readable source: [`evidence/operation-inventory.json`](evidence/operation-inventory.json)  
Generator (read-only GGUF header scan): [`tools/build_op_inventory.py`](tools/build_op_inventory.py)

---

## 1. Supported Qwen Linear-Attention Dimensions

| Property | Qwen3.5-0.8B (`UD-Q8_K_XL`) | Qwen3.8-27B (`UD-Q8_K_XL`) |
|---|---:|---:|
| Executable trunk layers (`linear` / `full`) | 24 (`18` / `6`) | 64 (`48` / `16`) |
| `d_model` / `d_ff` | 1,024 / 3,584 | 5,120 / 17,408 |
| DeltaNet `s_k` (state size) | 128 | 128 |
| DeltaNet `n_k` (key head count) | 16 | 16 |
| DeltaNet `n_v` (value head count / `dt_rank`) | 16 (`1:1` head ratio) | 48 (`3:1`, `hk = h mod n_k`) |
| `key_dim` / `value_dim` / `conv_dim` | 2,048 / 2,048 / 6,144 | 2,048 / 6,144 / 10,240 |
| `ssm_conv_kernel` / history taps `nh = k - 1` | 4 / 3 | 4 / 3 |
| `layer_norm_rms_epsilon` | `1e-6` (`0x358637bd`) | `1e-6` (`0x358637bd`) |
| Linear pre-projections (`qkv / gate / beta / alpha`) | `Q8_0 / F16 / F16 / F16` | **`Q8_0 / Q8_0 / Q8_0 / Q8_0`** |
| Linear `ssm_out.weight` | `F16` (CPU) | **`Q8_0` (GPU)** |
| Linear FFN (`up / gate / down`) | 13× `Q8_0`, 5× `F16` (`1,2,3,15,23`) | **48× `Q8_0`** |
| `ssm_conv1d.weight`, `ssm_dt.bias`, `ssm_a`, `ssm_norm.weight` | `F32` | `F32` |

### Exact Per-Context Persistent Linear-Attention State Size

| Model | Conv1D History (`F32`) | DeltaNet State (`F32`) | Total Exact Bytes | Binary (`MiB`) | Decimal (`MB`) |
|---|---:|---:|---:|---:|---:|
| **Qwen3.5-0.8B** (`18` linear) | `18 × 6,144 × 3 × 4 = 1,327,104 B` | `18 × 16 × 128 × 128 × 4 = 18,874,368 B` | **`20,201,472 B`** | **`19.266 MiB`** | `20.201 MB` |
| **Qwen3.8-27B** (`48` linear) | `48 × 10,240 × 3 × 4 = 5,898,240 B` | `48 × 48 × 128 × 128 × 4 = 150,994,944 B` | **`156,893,184 B`** | **`149.625 MiB`** | `156.893 MB` |

Note: Earlier prose rounded the 27B figure to "157 MiB" (confusing decimal MB `156.893 MB` with binary MiB `149.625 MiB`). Exact binary capacity is **`149.625 MiB`** (`156,893,184` bytes), constant with respect to sequence length.

---

## 2. Complete Linear-Attention Operation Inventory

| # | Operation | Weight / Param Format | Shapes (`0.8B` / `27B`) | Incumbent CPU Binding & Exact Arithmetic Contract | Mutable State & Scope | Parallelism Axes | Aliasing Constraints | Tap / Hook |
|---:|---|---|---|---|---|---|---|---|
| 1 | `attn_norm` | `F32` `[d]` | `[B, 1024]` / `[B, 5120]` | `op-rmsnorm`: binary64 L→R `sum(x^2)`, `1/sqrt(mean+eps)`, `(float)((x*inv)*w)` | None | Independent per row | Out-of-place (`x` kept for `res1`) | `GX-TAP-ATTN-NORM (6)` |
| 2 | `attn_qkv`, `attn_gate`, `ssm_beta`, `ssm_alpha` | 0.8B: `Q8/F16/F16/F16`; 27B: all `Q8_0` | `[B, conv_dim]`, `[B, value_dim]`, `[B, n_v]`, `[B, n_v]` | `q35-gemv-shared` / `q35-gemm-shared` (`TIER-METAL-FUSED2-EXP` on GPU) | None | All 4 projections independent | Disjoint `GX-SLOT-PRE0..3` | `GX-TAP-PRE-CONV (8)` on `qkv` |
| 3 | `op-ssm-sigmoid` | None | `[B, 16]` / `[B, 48]` | `ssm-sigmoid-f32`: `(float)(1.0 / (1.0 + exp(-(double)raw)))` | None | Independent `(t, h)` | Safe in-place or `PRE2 -> GX-SLOT-BETA` | `GX-TAP-SSM-BETA (10)` |
| 4 | `op-ssm-gate` + `decay = exp(g)` | `F32` `ssm_dt.bias`, `ssm_a` | `g:[B, n_v]` F32, `decay:[B, n_v]` F64 | `ssm-gate-f32` + `fexp`: `x = alpha + dtb` (f64); `sp = (x>20)? x : ln(exp(x)+1)`; `g = (float)(sp*a)`; `decay = exp((double)g)` | None | Independent `(t, h)` | Out-of-place (`PRE3 -> GX-SLOT-G, GX-SLOT-DECAY`) | `GX-TAP-SSM-G (11)` |
| 5 | `op-ssm-conv` + `commit_hist` | `F32` `[conv_dim, k]` | `qkv:[B, conv_dim]`, `hist:[conv_dim, nh]` | `ssm-conv-f32` / `ssm_conv_f32_forth_neon`: binary64 L→R tap sum (`hist[0..nh-1]`, then `x`; note `(double)a*(double)b` is **exact** for finite FP32 so `fmadd` matches mul+add), SiLU from f64 acc → single RNE F32; `newhist = window[1:]` | `conv_history [conv_dim, nh]` F32; batched kernel commits final window once via `ssm_conv1d_commit_hist` | Independent `(t, ch)` reading immutable `hist_in` | Staged `GX-SLOT-CONV-NH` prevents WAR hazard on `hist_in` | `GX-TAP-POST-CONV (9)` + `q35r-conv-hook` |
| 6 | `q35r-split` + `op-ssm-l2` | None | `Q, K: [B, 2*key_dim]` | `ssm-l2-f32`: binary64 L→R `sum(x^2)`, `inv = 1/sqrt(sum+eps)` (**no `/n`**, **no weight**), `(float)(x*inv)` | None | Independent `(t, q/k head)` | Out-of-place (`GX-SLOT-CONV` kept intact for `V` slice) | `GX-TAP-SSM-QK (12)` |
| 7 | `op-ssm-delta` | None | `state:[n_v,128,128]`, `qk:[B,4096]`, `v:[B,vd]` (strided in `conv`), `decay:[B,n_v]` F64, `beta:[B,n_v]` F32 | `ssm-delta-f32-native` (`ssm_delta_f32_forth_neon`): transposed `M[j][i]=S[i][j]`; decay `M=(float)(M*decay)`, **4-lane binary64 FMA** `p=dot(M,k)`, `delta=(float)((v-p)*beta)`, `M=(float)(M+delta*k)`, **4-lane binary64 FMA** `o=(float)(dot(M,q)/sqrt(s_k))`, `hk=h mod n_k` | `recurrent_state [n_v, s_k, s_k]` F32; updated in-place across `t=0..B-1` | Independent `(h, row)`; SIMD cooperative across `col=0..127`; **strictly sequential across `t=0..B-1`** | Row held in registers across `t=0..B-1`; writes back once | `GX-TAP-SSM-ATTN (13)` |
| 8 | `ssm_norm` | `F32` `[128]` | `[B*n_v, 128]` | `op-rmsnorm`: binary64 L→R RMSNorm per value head | None | Independent `(t, h)` | Out-of-place (`GX-SLOT-SSM-ATTN -> GX-SLOT-SSM-NORM`) | `GX-TAP-SSM-NORM (14)` |
| 9 | `op-silu-mul` | None | `z, normed -> gated [B, vd]` | `silu-mul-f32`: `(float)((z / (exp(-z)+1.0)) * normed)` | None | Independent per element | Out-of-place (`PRE1, GX-SLOT-SSM-NORM -> GX-SLOT-GATED`) | `GX-TAP-SSM-GATED (15)` |
| 10 | `ssm_out + res1 + post_norm + FFN + res2` | 0.8B: `ssm_out` F16; 27B: all `Q8_0` | `[B, d]` | Existing R003.F.4B `op-layer-post` | None | R003.F.4B chain | On 27B consumes `GX-SLOT-GATED` directly without host upload | `GX-TAP-PRE-RES1..POST-RES2 (1..5)` |

---

## 3. Architectural Dependencies vs. Implementation-Imposed Synchronization

- **True sequential dependency inside DeltaNet:** Only token index `t = 0..B-1` within a single `(h, row)` of `op-ssm-delta` is sequential. Everything else (`conv1d`, `sigmoid`, `gate/decay`, `l2`, `ssm_norm`, `silu_mul`, and all `(h, row)` in DeltaNet) is parallel.
- **27B (`graph=3`):** Because all 4 pre-projections (`attn_qkv/gate/beta/alpha`), `ssm_out`, and FFN are `Q8_0`, 3 consecutive linear layers (`blk.4k`, `blk.4k+1`, `blk.4k+2`) + the following full-attention layer's `attn_norm` and pre-projections fuse into **one continuous `MTLCommandBuffer`**.
- **0.8B (`graph=3`):** All 18 linear layers have **F16** `attn_gate`, `ssm_beta`, `ssm_alpha`, and `ssm_out` (which stay CPU-resident; F16 GPU offloading is out of scope for R003.F.4C). Executing GPU DeltaNet on 0.8B qualifies every kernel on real 0.8B weights/state, but forces **two** host boundaries per linear layer (`cpu_pre=18`, `cpu_out=18`), raising 0.8B waits from `27 -> 45` unless F16 projections are kept or offloaded.

### Predicted Blocking Waits per Token / Chunk (`build_op_inventory.py`)

| Model & Scenario | `g0` (3B) | `g1` (4A) | `g2` (4B) | `g3` (4C Predicted) | Delta (`g3` vs `g2`) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **27B `auto` (`B=1` decode)** | `241` | `177` | `65` | **`17`** | **`−48` (−73.8%)** | 16 full-attn islands + 1 final sampler |
| **27B `strict` (`B=1` decode)** | `257` | `193` | `65` | **`17`** | **`−48` (−73.8%)** | 16 full-attn islands + 1 final sampler |
| **27B `output` / `off` (`B=1`)** | `241` / `240` | `177` / `176` | `65` | **`17`** | **`−48` (−73.8%)** | `off` keeps final `res2` wait |
| **27B `auto` (`B=32` prefill mid/last)** | `256` / `257` | `192` / `193` | `65` | **`17`** | **`−48` (−73.8%)** | Exact 17 waits/chunk |
| **27B `strict` (`B=32` prefill last)** | `257` | `193` | `65` | **`17`** | **`−48` (−73.8%)** | Exact 17 waits/chunk |
| **0.8B `auto` (`B=1` & `B=32`)** | `68` | `49` | `27` | **`45`** | **`+18`** | F16 `gate/beta/alpha/ssm_out` CPU islands |

---

## 4. Expected Command-Buffer Topology on Qwen3.8-27B (`graph=3`)

For each group of 4 layers `k = 0..15` (`blk.4k`, `blk.4k+1`, `blk.4k+2` linear; `blk.4k+3` full):
- **Single command buffer `CB[k]`:**
  `[prev full out_proj..res2] -> blk.4k(attn_norm -> pre4 -> sigmoid -> gate/decay -> conv1d -> commit_hist -> l2 -> delta -> ssm_norm -> silu_mul -> q8 -> ssm_out -> res1 -> post_norm -> FFN -> res2) -> blk.4k+1(...) -> blk.4k+2(...) -> blk.4k+3(attn_norm -> pre_proj[Q,K,V]) -> SYNC for CPU full-attention`.
- **Single final command buffer `CB[16]`:**
  `blk.63(out_proj -> res1 -> post_norm -> FFN -> res2) -> output_norm -> output.weight -> FINAL SYNC`.
- **Total:** `16 + 1 = 17` command buffers / blocking waits per generated token (and per `B=32` prefill chunk).
