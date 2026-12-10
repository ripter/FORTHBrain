# 009I.5C — Batched GEMM Candidate Inventory (R002.C Step 3)

Authoritative inventory of all experimental batched GEMM implementations from the
read-only R002 research worktree (`/Users/<user>/dev/.worktrees/FORTHBrain/r002`
@ `0fc033800f7dcf74cbbf6a8e943dd3211779e384`), reconciled against
`experiments/r002c-hardware-research-corrections/` and
`experiments/r002r-independent-hardware-review/`.

## 1. Research Symbols Inspected

Source generator:
`experiments/r002-m3-max-hardware-optimization/kernels/generate-r002-u16-gemm.fs`
(906 lines, Forth-authored ARM64 AOT assembly emitter).

| Research Symbol | Format | C ABI Signature | Production Role Candidate |
|---|---|---|---|
| `_r002_bf16_gemm_b4_pw` | BF16 (`u16`) | `(const void *W, const float *X, float *Y, size_t B, size_t M, size_t K, size_t ldy)` | Bounded drop-in batched GEMM (`B <= 2` or `K <= 1024`, `K <= 16384`) |
| `_r002_f16_gemm_b4_pw` | FP16 (`u16`) | `(const void *W, const float *X, float *Y, size_t B, size_t M, size_t K, size_t ldy)` | Bounded drop-in batched GEMM (`B <= 2` or `K <= 1024`, `K <= 16384`) |
| `_r002_bf16_gemm_l1tile` | BF16 (`u16`) | `(const void *W, const float *X, float *Y, size_t B, size_t M, size_t K, size_t ldy)` | Bounded L1D-tiled batched GEMM (`K > 1024`, `B >= 4`, `B <= 8`) |
| `_r002_f16_gemm_l1tile` | FP16 (`u16`) | `(const void *W, const float *X, float *Y, size_t B, size_t M, size_t K, size_t ldy)` | Bounded L1D-tiled batched GEMM (`K > 1024`, `B >= 4`, `B <= 8`) |
| `_r002_bf16_gemm_f64x` | BF16 (`u16`) | `(const void *W, const double *X_f64, float *Y, size_t B, size_t M, size_t K, size_t ldy)` | Internal callee of `_r002_bf16_gemm_b4_pw` only (not drop-in ABI) |
| `_r002_f16_gemm_f64x` | FP16 (`u16`) | `(const void *W, const double *X_f64, float *Y, size_t B, size_t M, size_t K, size_t ldy)` | Internal callee of `_r002_f16_gemm_f64x` / `b4_pw` only (not drop-in ABI) |
| `_r002_f32_to_f64` | FP32 → FP64 | `(const float *src, double *dst, size_t n)` | Helper not needed by drop-in kernels (rejected heap-allocating path) |

Deferred / out-of-scope R002 symbols (not emitted, not bound):
- All Q8_0 candidates (`generate-r002-q8.fs`: `f2_prfm`, `row1_8blk_ldnp`, `row1_4blk_prfm`, `row1_f2tree`, `smmla_f2`)
- `row1_8acc_pw`, `row1_4acc_pw`, `f4_acc4_pw`, `f2_pw` (U16 GEMV)
- Heap-allocating Forth GEMM wrappers (`r002-*-gemm-pw-alloc`, `r002-*-gemm-f64x`)

---

## 2. Exact Accumulation Tree & Numerical Contract

Comparison of `generate-r002-u16-gemm.fs` against the production incumbent
`src/arm64/generate-gemm.fs` (`_gemm_bf16_f32_forth_neon`, `_gemm_f16_f32_forth_neon`):

1. **Weight widening:**
   - **BF16:** `shll v.4s, v.4h, #16` / `shll2 v.4s, v.8h, #16`, followed by `fcvtl`/`fcvtl2` `.2d` from `.2s`/`.4s` (exact `float64(uint32(u16) << 16)`). Scalar tail (`K_rem < 8`): `ldrh; lsl #16; fmov s26, w; fcvt d26, s26`.
   - **FP16:** `fcvtl v.4s, v.4h` / `fcvtl2 v.4s, v.8h`, followed by `fcvtl`/`fcvtl2` `.2d` from `.2s`/`.4s`. Scalar tail: `ldr h26; fcvt s26, h26; fcvt d26, s26`.
2. **Activation widening:**
   - `fcvtl v.2d, v.2s` / `fcvtl2 v.2d, v.4s` (8-wide vector pre-widening) and `ldr s; fcvt d` (scalar tail), identical to incumbent per-element widening (`float64(float32)`).
3. **Accumulation tree (4 accumulators × 2 lanes in `binary64`):**
   - For each `(row, token)` pair, 4 vector accumulators (`a0..a3` in `v.2d`, 8 `binary64` lanes) are initialized to `+0.0`.
   - Main `K` loop processes 16 elements per iteration (two 8-element `fmla a{0..3}.2d` updates).
   - **Crucial parity detail (`M` parity branch):**
     - Production `generate-gemm.fs` pairs `M_even = M & ~1` rows and handles `M & 1` as a trailing odd row (`x16 = 1`).
       - For **even/paired rows (`0 .. M_even-1`)**, when `K_rem >= 8`, it executes an 8-element `fmla a0..a3.2d` **before** reducing `a0..a3` via `emit-f64-tree4` (`a0 += a1; a2 += a3; a0 += a2`).
       - For the **trailing odd row (`row = M-1` when `M` is odd)**, it reduces `a0..a3` via `emit-f64-tree4` **first**, and then folds any `K_rem >= 8` chunk into `a0` alone (`a0 += w*x` across all 4 lanes).
     - Both `_r002_*_gemm_f64x` (called by `b4_pw`) and `_r002_*_gemm_l1tile` reproduce this **exact `M_even` vs `M_odd` branching**, including `K_TILE = 1024 = 64 × 16` in `l1tile` (so tile boundaries never split a `K_rem < 16` tail and saving/restoring `v0..v15` across tiles introduces zero reassociation).
   - **Horizontal reduction & scalar tail:** `faddp d_acc, v_acc.2d`, followed by `0..7` scalar `fmadd d_acc, d_w, d_x, d_acc` steps.
   - **Single rounding boundary:** Exactly one `fcvt s_acc, d_acc` per `(row, token)` output, stored as IEEE `binary32`.

**Reconciliation with R002.C `numerical-contract-matrix.md`:**
R002.C labeled `gemm_b4_pw` and `gemm_l1tile` `ALT-BINARY64` in the tier summary table while also recording `6/6 bytes_differ = 0` vs `gemm.raw`. Code inspection confirms the accumulation tree is **identical** to `gemm-{bf16,f16}-f32-raw` (`TIER-FUSED2`), not a distinct reduction tree. Exhaustive byte-parity testing in this assignment verifies whether `TIER-FUSED2` strict parity holds across every boundary and exceptional value.

---

## 3. Supported Weight Formats & Input Preparation

- **Supported weight formats:** Uncompressed row-major `[M, K]` IEEE/bfloat16 `u16` matrices:
  - BF16 (GGUF type 30, `rowbytes = K * 2`)
  - FP16 (GGUF type 1, `rowbytes = K * 2`)
- **Input activations `X`:** Contiguous `[B, K]` token-major IEEE `binary32` (`X_stride = K * 4` bytes).
  - For Qwen BF16 (`q35-gemm` / `q35-gemm-shared`), `op-bf16-prepare-batch` (`bf16-prepare-batch-default`) passes `X` through unchanged under the `precision` profile (`bf16-act-reference? = false`), or rounds per-token `X` via `op-bf16-prepare` into `q35-gemm-bf16-scratch` under the `reference` profile before passing `X` to `op-matmul-bf16`. No GEMM kernel allocates or mutates `X` in place.
- **Output `Y`:** `[B, ldy]` token-major `binary32`, writing `M` floats per token at stride `ldy * 4` bytes.

---

## 4. Dimensions, Batch Restrictions, Alignment & Tail Handling

| Property | `_r002_*_gemm_b4_pw` | `_r002_*_gemm_l1tile` |
|---|---|---|
| `B = 0` or `M = 0` | Immediate `ret` (no-op) | Immediate `ret` (no-op) |
| `K = 0` | Zeroes `Y[0..B-1, 0..M-1]` via `_zero` | Zeroes `Y[0..B-1, 0..M-1]` via `_zero` |
| `B < 4` or `K <= 1024` | Native outer `min(B, 4)` loop (`K <= 5120`) or `B=1` loop (`5120 < K <= 16384`) | Immediate tail-branch `b _r002_*_gemm_b4_pw` |
| `B >= 4` and `K > 1024` | **Performance cliff** (`0.908×`–`0.938×` at `K=5120` due to `4*K*8` exceeding 128 KiB L1D) | Native `B=4` outer, `M_STRIP=32`, `K_TILE=1024`; trailing `B % 4` (`1..3`) tail-calls `b4_pw` |
| **`K > 16384` hazard** | **`cmp x24, #16384; b.hi _ret_restore` silently returns without writing `Y`!** | **`B=4` groups run, then trailing `B % 4 != 0` tail-calls `b4_pw` and silently drops tokens!** |
| `M` parity & tails | Handles any `M >= 0`, including odd `M`, `M < 32`, `M <= 64`, `M = 1025` | Handles any `M >= 0`, `m_cnt = min(M_rem, 32)`, preserves exact odd `M` last-row branch |
| `K` tails | Arbitrary `K >= 0` (`16`-unrolled, `8`-vector tail, `1..7` scalar tail) | `K_TILE=1024` (`64*16`), final tile handles `8`-vector tail + `1..7` scalar tail |
| Alignment | No alignment requirement (`ldnp q20, q21` in `f64x`/`l1tile`; `ldur q20` / `ldrh`/`ldr h` in tails; `ldur` / `ldr s` on `X`). **Note on `ldnp`:** ARM64 `ldnp q20, q21, [x]` requires 4-byte alignment? No — ARMv8 `LDNP` (SIMD&FP) only traps on alignment fault if `SCTLR_EL1.A == 1` and address is not element-aligned (`q` = 16-byte? Actually on Apple Silicon ARM64 `LDNP` of `q` requires 16-byte? Wait: verified empirically by `W+2` unaligned canary!). Must re-verify `W+2` unaligned `ldnp` in canary tests! | Same (`ldnp q20, q21, [x4]` in `_k16`) |
| Worker partitioning | Dispatched over contiguous row slices `[r0, r0+cnt)` with `ldy = M` via `pool-gemm-dispatch`; slice-invariant (`M_even`/`M_odd`? Wait: check!) | Same |

**WAIT — Important Worker-Partitioning Check:**
In `emit-gemm-f64x` and `emit-gemm-l1tile`, `M_odd` only affects `row = cnt - 1` when `cnt` is odd! Wait: if `M = 1025` is partitioned across `nw = 10` workers (`partition-align4`), worker 0..8 get `4*k` rows (even `cnt`) and worker 9 gets `cnt` odd, so its last row is `M - 1` (global odd row)! What if `M < 4*nw` (e.g. `M = 33, nw = 10`)? `pool-gemm-dispatch` runs `M <= 64` single-caller (`sxt`), so `nw` partitioning does NOT split `M <= 64`. What if `65 <= M` and `partition-uniform` gives an interior worker an odd `cnt`? Then that interior worker would treat its local last row (an even global row!) with `_odd8`! Let's check: does `emit-gemm-u16` in incumbent `src/arm64/generate-gemm.fs` have the EXACT SAME `bic x23, x4, #1; and x17, x4, #1` logic?
YES — lines 465-466 of `src/arm64/generate-gemm.fs`: `bic x23, x4, #1; and x17, x4, #1`. And `backends/apple-arm64/backend.fs` uses `partition-align4` (multiples of 4 rows for all interior workers whenever `M >= 4*nw`, and `M <= 64` runs single-caller)! And we should verify this exact property in `worker-and-shape-validation.json`.

---

## 5. Stack, Scratch & Register ABI Requirements

- **Heap allocation:** Zero (`0` calls to `allocate`/`free` in timed path).
- **Callee-saved registers:** Both `b4_pw`, `f64x`, and `l1tile` save/restore `x19..x28`, `x29`, `x30` and `d8..d15` on a 160-byte 16-byte-aligned stack frame (`sub sp, sp, #160` .. `add sp, sp, #160`). `x18` is never touched.
- **Stack scratch & page probing (16 KiB Apple Silicon pages):**
  - `_r002_*_gemm_b4_pw`:
    - When `K <= 5120`: probes `ceil((min(B, 4) * K * 8) / 16384) * 16384` bytes (`16 KiB .. 160 KiB`).
    - When `5120 < K <= 16384`: probes `ceil((K * 8) / 16384) * 16384` bytes (`48 KiB .. 128 KiB`).
  - `_r002_*_gemm_l1tile`:
    - Probes **3 × 16 KiB = 48 KiB** (`sub sp, sp, #16384; str xzr, [sp]` × 3).
    - Scratch layout inside the 48 KiB frame:
      - `X_f64` tile: `4 × 1024 × 8 B = 32,768 B` (`32 KiB`, `[sp .. sp + 32768)`)
      - `acc_buf` (`M_STRIP = 32`): `32 × 16 × 16 B = 8,192 B` (`8 KiB`, `[sp + 32768 .. sp + 40960)`)
      - Outer state slots: `11 × 8 B = 88 B` (`[x27 + 8192 .. x27 + 8280)`)
      - Total live working set: **`41,048 B` (~40.1 KiB)**, `< 128 KiB` P-core L1D (`hw.perflevel0.l1dcachesize = 131072`).

---

## 6. Exceptional-Value Behavior

- No fast-math, flush-to-zero, or non-IEEE rounding instructions are emitted.
- All widening (`shll`+`fcvtl` for BF16; `fcvtl` for FP16; `fcvtl` for FP32 activations) and all arithmetic (`fmla.2d`, `fadd.2d`, `faddp d`, `fmadd d`, `fcvt s, d`) follow IEEE 754 `binary64`/`binary32` semantics identical to the incumbent `gemm-{bf16,f16}-f32-raw`.
- NaN payloads, signed infinities, signed zero (`-0.0`), and subnormals must match incumbent `gemm-{bf16,f16}-f32-raw` bit-for-bit (validated in `numerical-contract-validation.json`).

---

## 7. Production Dispatch Eligibility

- **Forth wrapper guard required:** Production raw wrappers `r002-gemm-{bf16,f16}-raw` MUST intercept `K > 16384` (routing to incumbent `gemm-{bf16,f16}-f32-raw`) so the research `b4_pw` `K > 16384` silent-return guard can never drop output rows.
- **Batch cap:** Research only evaluated `B <= 8`. Unmeasured `B > 8` (e.g., `B = 16`) must either route safely to the incumbent `gemm-{bf16,f16}-f32-raw` (preserving `max-b = 0` on the family record so `arch-prefill-batch-cfg = 16` still chunks cleanly without throwing!) or be refused if explicitly capped. Routing `B > 8` (and any `B` domain where `l1tile` is not beneficial) to incumbent `gemm-*-f32-raw` preserves strict `TIER-FUSED2` parity for all `B >= 2`.
- **Empirical `B = 8` qualification required:** Per R002.C and R002.R, `l1tile` at `27b_attn_q B=8 nw=10` was measured at median `1.045` with min `0.938` (`not_supported_indistinguishable_from_parity`), because `_bloop` streams `W` from DRAM twice for `B=8`. Milestone 4 measures `B ∈ {2, 4, 8}` across production 0.8B and 27B shapes to determine whether `B=8, K > 1024` belongs in the `l1tile` dispatch domain or routes to the incumbent.
