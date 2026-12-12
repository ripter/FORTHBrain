\ FORTHBrain 009I.6 — Forth-Authored ARM64 NEON Elementwise & Normalization Kernels
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Hardware requirements (verified on Apple M3 Max):
\   Baseline ARMv8.0-A AdvSIMD (fcvtl, fcvtl2, fcvtn, fcvtn2, fadd, fmul,
\   fdiv, fsqrt, dup, ext). No SVE, SME, FHM, dot-product, or BF16 extension.
\   `silu_mul_f32_forth_neon` and `sigmoid_mul_f32_forth_neon` call platform
\   binary64 `_exp` to match Gforth's `fexp` bit-for-bit; no other library call
\   is made.
\
\ Numerical contracts (100% bit-identical to src/nn-ops.fs portable words):
\   * rms_norm_f32_forth_neon:
\       Pass 1 widens x[i] to binary64 and accumulates x[i]^2 strictly
\       left-to-right (i = 0..n-1) into a single binary64 scalar accumulator.
\       inv_rms = 1.0 / sqrt(sum / n + eps) in exact IEEE-754 binary64.
\       Pass 2 computes (float)(((double)x[i] * inv_rms) * (double)w[i]).
\   * silu_mul_f32_forth_neon:
\       dst[i] = (float)((g / (exp(-g) + 1.0)) * u) in IEEE-754 binary64.
\   * sigmoid_mul_f32_forth_neon:
\       dst[i] = (float)(x * (1.0 / (exp(-g) + 1.0))) in IEEE-754 binary64.
\   * vec_add_f32_forth_neon:
\       dst[i] = (float)((double)a[i] + (double)b[i]) in IEEE-754 binary64.
\
\ Exports:
\   void rms_norm_f32_forth_neon    (const float *x, const float *w, float *y, size_t n, double eps)
\   void silu_mul_f32_forth_neon    (const float *gate, const float *up, float *dst, size_t n)
\   void sigmoid_mul_f32_forth_neon (const float *x, const float *gate, float *dst, size_t n)
\   void vec_add_f32_forth_neon     (const float *a, const float *b, float *dst, size_t n)

: line ( c-addr u -- ) type cr ;

\ ---------------------------------------------------------------------------
\ rms_norm_f32_forth_neon
\   x0=x, x1=w, x2=y, x3=n, d0=eps
\   Pass 1 preserves exact left-to-right binary64 sum-of-squares reduction.
\   Pass 2 processes 8 floats/iter with NEON binary64 (x*inv_rms)*w.
\   Safe in-place (x == y, w == y, or x == w == y).
\ ---------------------------------------------------------------------------
: emit-rmsnorm ( -- )
  s" .text" line
  s" .p2align 4" line
  s" .globl _rms_norm_f32_forth_neon" line
  s" _rms_norm_f32_forth_neon:" line
  s" cbz x3, Lrn_done" line
  s" fmov d1, d0" line                      \ d1 = eps
  s" movi d0, #0" line                      \ d0 = sum = 0.0
  s" mov x9, x0" line                       \ x cursor
  s" mov x10, x3" line                      \ remaining

  \ Pass 1: 4-wide load + binary64 square, strictly left-to-right scalar fadd
  s" cmp x10, #4" line
  s" b.lo Lrn_p1_tail" line
  s" Lrn_p1_4:" line
  s" ldr q2, [x9], #16" line
  s" fcvtl v3.2d, v2.2s" line
  s" fcvtl2 v4.2d, v2.4s" line
  s" fmul v3.2d, v3.2d, v3.2d" line
  s" fmul v4.2d, v4.2d, v4.2d" line
  s" fadd d0, d0, d3" line
  s" ext v5.16b, v3.16b, v3.16b, #8" line
  s" fadd d0, d0, d5" line
  s" fadd d0, d0, d4" line
  s" ext v5.16b, v4.16b, v4.16b, #8" line
  s" fadd d0, d0, d5" line
  s" sub x10, x10, #4" line
  s" cmp x10, #4" line
  s" b.hs Lrn_p1_4" line

  s" Lrn_p1_tail:" line
  s" cbz x10, Lrn_inv" line
  s" Lrn_p1_1:" line
  s" ldr s2, [x9], #4" line
  s" fcvt d2, s2" line
  s" fmul d2, d2, d2" line
  s" fadd d0, d0, d2" line
  s" subs x10, x10, #1" line
  s" b.ne Lrn_p1_1" line

  \ inv_rms = 1.0 / sqrt(sum / n + eps)
  s" Lrn_inv:" line
  s" scvtf d2, x3" line
  s" fdiv d0, d0, d2" line
  s" fadd d0, d0, d1" line
  s" fsqrt d0, d0" line
  s" fmov d2, #1.0" line
  s" fdiv d0, d2, d0" line
  s" dup v16.2d, v0.d[0]" line

  \ Pass 2: 8-wide NEON (x * inv_rms) * w
  s" mov x9, x0" line
  s" mov x10, x1" line
  s" mov x11, x2" line
  s" mov x12, x3" line
  s" cmp x12, #8" line
  s" b.lo Lrn_p2_4chk" line
  s" Lrn_p2_8:" line
  s" ldr q2, [x9], #16" line
  s" ldr q3, [x9], #16" line
  s" ldr q4, [x10], #16" line
  s" ldr q5, [x10], #16" line
  s" fcvtl v6.2d, v2.2s" line
  s" fcvtl2 v7.2d, v2.4s" line
  s" fcvtl v17.2d, v3.2s" line
  s" fcvtl2 v18.2d, v3.4s" line
  s" fmul v6.2d, v6.2d, v16.2d" line
  s" fmul v7.2d, v7.2d, v16.2d" line
  s" fmul v17.2d, v17.2d, v16.2d" line
  s" fmul v18.2d, v18.2d, v16.2d" line
  s" fcvtl v19.2d, v4.2s" line
  s" fcvtl2 v20.2d, v4.4s" line
  s" fcvtl v21.2d, v5.2s" line
  s" fcvtl2 v22.2d, v5.4s" line
  s" fmul v6.2d, v6.2d, v19.2d" line
  s" fmul v7.2d, v7.2d, v20.2d" line
  s" fmul v17.2d, v17.2d, v21.2d" line
  s" fmul v18.2d, v18.2d, v22.2d" line
  s" fcvtn v2.2s, v6.2d" line
  s" fcvtn2 v2.4s, v7.2d" line
  s" fcvtn v3.2s, v17.2d" line
  s" fcvtn2 v3.4s, v18.2d" line
  s" str q2, [x11], #16" line
  s" str q3, [x11], #16" line
  s" sub x12, x12, #8" line
  s" cmp x12, #8" line
  s" b.hs Lrn_p2_8" line

  s" Lrn_p2_4chk:" line
  s" cmp x12, #4" line
  s" b.lo Lrn_p2_1chk" line
  s" ldr q2, [x9], #16" line
  s" ldr q4, [x10], #16" line
  s" fcvtl v6.2d, v2.2s" line
  s" fcvtl2 v7.2d, v2.4s" line
  s" fmul v6.2d, v6.2d, v16.2d" line
  s" fmul v7.2d, v7.2d, v16.2d" line
  s" fcvtl v19.2d, v4.2s" line
  s" fcvtl2 v20.2d, v4.4s" line
  s" fmul v6.2d, v6.2d, v19.2d" line
  s" fmul v7.2d, v7.2d, v20.2d" line
  s" fcvtn v2.2s, v6.2d" line
  s" fcvtn2 v2.4s, v7.2d" line
  s" str q2, [x11], #16" line
  s" sub x12, x12, #4" line

  s" Lrn_p2_1chk:" line
  s" cbz x12, Lrn_done" line
  s" Lrn_p2_1:" line
  s" ldr s2, [x9], #4" line
  s" ldr s4, [x10], #4" line
  s" fcvt d2, s2" line
  s" fcvt d4, s4" line
  s" fmul d2, d2, d0" line
  s" fmul d2, d2, d4" line
  s" fcvt s2, d2" line
  s" str s2, [x11], #4" line
  s" subs x12, x12, #1" line
  s" b.ne Lrn_p2_1" line

  s" Lrn_done:" line
  s" ret" line ;

\ ---------------------------------------------------------------------------
\ silu_mul_f32_forth_neon
\   x0=gate, x1=up, x2=dst, x3=n
\   dst[i] = (float)((g / (exp(-g) + 1.0)) * u)
\ ---------------------------------------------------------------------------
: emit-silu-mul ( -- )
  s" .p2align 4" line
  s" .globl _silu_mul_f32_forth_neon" line
  s" _silu_mul_f32_forth_neon:" line
  s" cbz x3, Lsm_done" line
  s" stp x19, x20, [sp, #-16]!" line
  s" stp x21, x22, [sp, #-16]!" line
  s" stp d8, d9, [sp, #-16]!" line
  s" stp x29, x30, [sp, #-16]!" line
  s" mov x19, x0" line
  s" mov x20, x1" line
  s" mov x21, x2" line
  s" mov x22, x3" line

  s" Lsm_loop:" line
  s" ldr s8, [x19], #4" line
  s" fcvt d8, s8" line
  s" ldr s9, [x20], #4" line
  s" fcvt d9, s9" line
  s" fneg d0, d8" line
  s" bl _exp" line
  s" fmov d1, #1.0" line
  s" fadd d0, d0, d1" line
  s" fdiv d0, d8, d0" line
  s" fmul d0, d0, d9" line
  s" fcvt s0, d0" line
  s" str s0, [x21], #4" line
  s" subs x22, x22, #1" line
  s" b.ne Lsm_loop" line

  s" ldp x29, x30, [sp], #16" line
  s" ldp d8, d9, [sp], #16" line
  s" ldp x21, x22, [sp], #16" line
  s" ldp x19, x20, [sp], #16" line
  s" Lsm_done:" line
  s" ret" line ;

\ ---------------------------------------------------------------------------
\ sigmoid_mul_f32_forth_neon
\   x0=x, x1=gate, x2=dst, x3=n
\   dst[i] = (float)(x * (1.0 / (exp(-g) + 1.0)))
\ ---------------------------------------------------------------------------
: emit-sigmoid-mul ( -- )
  s" .p2align 4" line
  s" .globl _sigmoid_mul_f32_forth_neon" line
  s" _sigmoid_mul_f32_forth_neon:" line
  s" cbz x3, Lgm_done" line
  s" stp x19, x20, [sp, #-16]!" line
  s" stp x21, x22, [sp, #-16]!" line
  s" stp d8, d9, [sp, #-16]!" line
  s" stp x29, x30, [sp, #-16]!" line
  s" mov x19, x0" line
  s" mov x20, x1" line
  s" mov x21, x2" line
  s" mov x22, x3" line

  s" Lgm_loop:" line
  s" ldr s8, [x19], #4" line
  s" fcvt d8, s8" line
  s" ldr s9, [x20], #4" line
  s" fcvt d9, s9" line
  s" fneg d0, d9" line
  s" bl _exp" line
  s" fmov d1, #1.0" line
  s" fadd d0, d0, d1" line
  s" fdiv d0, d1, d0" line
  s" fmul d0, d8, d0" line
  s" fcvt s0, d0" line
  s" str s0, [x21], #4" line
  s" subs x22, x22, #1" line
  s" b.ne Lgm_loop" line

  s" ldp x29, x30, [sp], #16" line
  s" ldp d8, d9, [sp], #16" line
  s" ldp x21, x22, [sp], #16" line
  s" ldp x19, x20, [sp], #16" line
  s" Lgm_done:" line
  s" ret" line ;

\ ---------------------------------------------------------------------------
\ vec_add_f32_forth_neon
\   x0=a, x1=b, x2=dst, x3=n
\   dst[i] = (float)((double)a[i] + (double)b[i])
\   8-wide NEON loop + 4-wide tail + 1-wide tail. Safe in-place.
\ ---------------------------------------------------------------------------
: emit-vec-add ( -- )
  s" .p2align 4" line
  s" .globl _vec_add_f32_forth_neon" line
  s" _vec_add_f32_forth_neon:" line
  s" cbz x3, Lva_done" line
  s" cmp x3, #8" line
  s" b.lo Lva_4chk" line
  s" Lva_8:" line
  s" ldr q0, [x0], #16" line
  s" ldr q1, [x0], #16" line
  s" ldr q2, [x1], #16" line
  s" ldr q3, [x1], #16" line
  s" fcvtl v4.2d, v0.2s" line
  s" fcvtl2 v5.2d, v0.4s" line
  s" fcvtl v6.2d, v1.2s" line
  s" fcvtl2 v7.2d, v1.4s" line
  s" fcvtl v16.2d, v2.2s" line
  s" fcvtl2 v17.2d, v2.4s" line
  s" fcvtl v18.2d, v3.2s" line
  s" fcvtl2 v19.2d, v3.4s" line
  s" fadd v4.2d, v4.2d, v16.2d" line
  s" fadd v5.2d, v5.2d, v17.2d" line
  s" fadd v6.2d, v6.2d, v18.2d" line
  s" fadd v7.2d, v7.2d, v19.2d" line
  s" fcvtn v0.2s, v4.2d" line
  s" fcvtn2 v0.4s, v5.2d" line
  s" fcvtn v1.2s, v6.2d" line
  s" fcvtn2 v1.4s, v7.2d" line
  s" str q0, [x2], #16" line
  s" str q1, [x2], #16" line
  s" sub x3, x3, #8" line
  s" cmp x3, #8" line
  s" b.hs Lva_8" line

  s" Lva_4chk:" line
  s" cmp x3, #4" line
  s" b.lo Lva_1chk" line
  s" ldr q0, [x0], #16" line
  s" ldr q2, [x1], #16" line
  s" fcvtl v4.2d, v0.2s" line
  s" fcvtl2 v5.2d, v0.4s" line
  s" fcvtl v16.2d, v2.2s" line
  s" fcvtl2 v17.2d, v2.4s" line
  s" fadd v4.2d, v4.2d, v16.2d" line
  s" fadd v5.2d, v5.2d, v17.2d" line
  s" fcvtn v0.2s, v4.2d" line
  s" fcvtn2 v0.4s, v5.2d" line
  s" str q0, [x2], #16" line
  s" sub x3, x3, #4" line

  s" Lva_1chk:" line
  s" cbz x3, Lva_done" line
  s" Lva_1:" line
  s" ldr s0, [x0], #4" line
  s" ldr s1, [x1], #4" line
  s" fcvt d0, s0" line
  s" fcvt d1, s1" line
  s" fadd d0, d0, d1" line
  s" fcvt s0, d0" line
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne Lva_1" line

  s" Lva_done:" line
  s" ret" line ;

emit-rmsnorm
emit-silu-mul
emit-sigmoid-mul
emit-vec-add
bye
