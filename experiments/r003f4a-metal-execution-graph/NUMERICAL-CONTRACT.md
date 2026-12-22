# R003.F.4A Numerical Contract & Strict Qualification

## 1. Contract Preserved

R003.F.4A preserves **zero relaxation** of existing numerical contracts:

- **Q8_0 projections:** Unchanged `TIER-METAL-FUSED2-EXP` kernels from R003.F.1 / R003.F.2 (`metal-gemv-q8_0-f32-fused2-exp` / `metal-gemm-q8_0-f32-fused2-exp`).
- **BF16 projections:** Unchanged R003.F.3B certified-EFT kernels (`bf16_a6_strict_dd_cert_s8` / `_b4`) under `TIER-FUSED2`. No proposed relaxed BF16 performance contracts were activated.
- **Exact auxiliary Metal kernels added in R003.F.4A:**
  - `silu_mul_f32_exact` — bit-exact IEEE-754 binary64 `g / (1 + exp(-g)) * u` rounded to FP32, using double-single Horner with exact Cody-Waite `dd_two_prod` and full 53-bit software `Sd` fallback for extreme exponents/edge cases.
  - `quantize_f32_q8_0_exact` — bit-exact `Q8_0` block quantization using pure-integer `f32_bits_to_f16_rne`, `f32_div_bits_rne`, `f32_mul_rint_i8`, and unaligned-safe byte stores.
- **Execution-signature integrity:** `/q35m-sig` was expanded from 42 to 43 deferred-xt pairs to hash `action-of op-ffn-chain`; `mt-exec-id` additionally hashes `mt-graph-enabled`, auxiliary pipeline handles, and `gx-int-gen`. Verified via `tests/contract-signature-009i5a5.fs` (`009I5A5_SIGNATURE_OK`).

## 2. Kernel-Level Qualification (`MTL_DEBUG_LAYER=1`)

Raw evidence: [`evidence/qualify-exec-ops.log`](evidence/qualify-exec-ops.log)

| Test | Elements / Bytes | Diffs | GPU Time |
|---|---|---:|---:|
| `SILU edge_cartesian` | 1,024 | 0 | — |
| `Q8_0 edge_blocks` | 224 | 0 | — |
| `SILU lcg_27b_b32` | 557,056 | 0 | 296 µs |
| `SILU lcg_1m` | 1,048,576 | 0 | 490 µs |
| `SILU wide_128k` | 131,072 | 0 | — |
| `Q8_0 lcg_27b_ff_b1` | 17,408 | 0 | 31 µs |
| `Q8_0 lcg_27b_ff_b32` | 557,056 | 0 | 273 µs |
| `Q8_0 lcg_1m` | 1,114,112 bytes | 0 | 509 µs |

Result: `QUALIFY_EXEC_OPS_PASS live_bufs=0 live_grps=0 stack_balanced=1`.

## 3. Whole-Model Strict Qualification

Raw evidence:
- [`evidence/numerical-validation-08b.json`](evidence/numerical-validation-08b.json) (`18/18 PASS`, `10.95s`)
- [`evidence/numerical-validation-27b.json`](evidence/numerical-validation-27b.json) (`22/22 PASS`, `71.52s`)
- Raw logs: [`evidence/numerical-validation-08b.log`](evidence/numerical-validation-08b.log), [`evidence/numerical-validation-27b.log`](evidence/numerical-validation-27b.log)

Every comparison checks the **full 248,320-element output logit vector** bit-for-bit (`uint32` comparison), `max_abs`, non-finite count, and generated token equality:

| Case Group | Qwen3.5-0.8B (18 cases) | Qwen3.8-27B (22 cases) |
|---|---|---|
| `auto_b1`, `b2`, `b4`, `b8`, `b16`, `b32` (`g=1` vs `g=0`) | 0/248,320 diffs, `max_abs=0.0`, `nonfin=0` | 0/248,320 diffs, `max_abs=0.0`, `nonfin=0` |
| Partial final batches (`auto_p17_b8`, `auto_p55_b32`) | 0/248,320 diffs | 0/248,320 diffs |
| BF16 policies (`off_p55_b32`; 27B also `strict_b1`, `strict_p17_b8`, `strict_p55_b32`) | 0/248,320 diffs | 0/248,320 diffs |
| Direct vs native CPU R002 (`vs_cpu_auto_p17_b8`, `vs_cpu_auto_p55_b32`; 27B also `vs_cpu_strict_p17_b8`) | 0/248,320 diffs | 0/248,320 diffs |
| Seeded stochastic (`top-k=40, temp=0.8, top-p=0.95`, seed `123456789`) | 0/248,320 diffs, `tok_diffs=0` | 0/248,320 diffs, `tok_diffs=0` |
| Incremental continuation vs fresh `g=0` (`reused=20`) | 0/248,320 diffs, `tok_diffs=0` | 0/248,320 diffs, `tok_diffs=0` |
| Edited-history replay (`reused=0`, `full_replay=-1`) | 0/248,320 diffs, `tok_diffs=0` | 0/248,320 diffs, `tok_diffs=0` |
| Bit-exact `swiglu` intermediate (`gx-obs` vs CPU hook) | blk 0 & blk 22: 0/3,584 diffs | blk 0 & blk 63: 0/17,408 diffs |
| Mode switch round-trip (`g=1 -> g=0 -> native -> portable -> g=1`) | 0/248,320 diffs | 0/248,320 diffs |
| Context overflow recovery (`ctx=16`, `12+8 > 16`) | `caught=1`, 0/248,320 diffs | `caught=1`, 0/248,320 diffs |
| Live Metal resources after `fb-close` | `bufs=0`, `grps=0` | `bufs=0`, `grps=0` |

> [!NOTE]
> On Qwen3.5-0.8B, blocks `1, 2, 3, 15, 23` have F16 FFN weights rather than Q8_0, so `mt-ffn-chain` cleanly declines them and falls back to CPU. The 0.8B intermediate `swiglu` check therefore targets block `22` (last Q8_0 FFN block), while 27B checks block `63` (all 64/64 trunk FFN blocks on 27B are Q8_0).

## 4. Ordering & Determinism Guarantee

Deferred command submission inside `gx-ctx` executes operations in identical topological order (`quant_q8(post) -> (ffn_up, ffn_gate) -> silu_mul -> quant_q8(swiglu) -> ffn_down`) with explicit `MTLBarrierScopeBuffers` memory barriers between every dependent stage (4 barriers per chain). No reduction order, rounding mode, or weight layout is altered.
