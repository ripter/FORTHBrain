\ FORTHBrain Experiment 009I.4D — Forth-Authored ARM64 NEON+SDOT Batched GEMM Kernels
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Exports three Forth-authored native batched matrix-matrix implementations:
\   void gemm_q8_0_q8_0_forth_neon(const void *W, const void *X, float *Y,
\                                  size_t B, size_t M, size_t K, size_t ldy)
\   void gemm_bf16_f32_forth_neon (const void *W, const float *X, float *Y,
\                                  size_t B, size_t M, size_t K, size_t ldy)
\   void gemm_f16_f32_forth_neon  (const void *W, const float *X, float *Y,
\                                  size_t B, size_t M, size_t K, size_t ldy)
\
\ Layouts:
\   W : [M, K] contiguous row-major weights (Q8_0 blocks, BF16 u16, or FP16 u16)
\   X : [B, K] contiguous token-major activations (Q8_0 blocks or FP32)
\   Y : [B, ldy] token-major FP32 output slice (writes Y[b*ldy + r] for r in 0..M-1)
\
\ Numerical contract:
\   - Q8_0 uses MR=2 rows x NR=4 tokens in-register (with NR=2, NR=1, and MR=1 tails),
\     preserving the exact 2-block-unrolled v.4s FMA + pairwise faddp tree of
\     gemv_q8_0_q8_0_forth_fused2 (0-ULP / 0-byte difference for all B, M, K).
\   - BF16 and FP16 use MR=1 row x NR=4 tokens in-register (with NR=2 and NR=1 tails),
\     sharing widened IEEE binary64 weight vectors across 4 tokens and preserving the
\     exact 4x v.2d binary64 accumulation tree of gemv_{bf16,f16}_f32_forth_fused2.
\   - Saves/restores callee-saved x19..x26 and d8..d15 on a 16-byte-aligned stack frame.
\     Never touches platform-reserved x18. Supports unaligned addresses via ldur/str.

: line ( c-addr u -- ) type cr ;

: emit-save-frame ( -- )
  s" sub sp, sp, #128" line
  s" stp x19, x20, [sp, #0]" line
  s" stp x21, x22, [sp, #16]" line
  s" stp x23, x24, [sp, #32]" line
  s" stp x25, x26, [sp, #48]" line
  s" stp d8,  d9,  [sp, #64]" line
  s" stp d10, d11, [sp, #80]" line
  s" stp d12, d13, [sp, #96]" line
  s" stp d14, d15, [sp, #112]" line ;

: emit-restore-frame ( -- )
  s" ldp x19, x20, [sp, #0]" line
  s" ldp x21, x22, [sp, #16]" line
  s" ldp x23, x24, [sp, #32]" line
  s" ldp x25, x26, [sp, #48]" line
  s" ldp d8,  d9,  [sp, #64]" line
  s" ldp d10, d11, [sp, #80]" line
  s" ldp d12, d13, [sp, #96]" line
  s" ldp d14, d15, [sp, #112]" line
  s" add sp, sp, #128" line
  s" ret" line ;

\ Zero Y[b, 0..M-1] when K == 0: expects x2=Y, x3=B (>0), x4=M (>0), x6=ldy
: emit-zero-y-loop ( prefix$ -- )
  { pa pu }
  s" lsl x6, x6, #2" line
  pa pu type s" _zb:" line
  s" mov x9, x2" line
  s" mov x10, x4" line
  pa pu type s" _zm:" line
  s" str wzr, [x9], #4" line
  s" subs x10, x10, #1" line
  s" b.ne " type pa pu type s" _zm" line
  s" add x2, x2, x6" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _zb" line
  s" ret" line ;

\ ===========================================================================
\ 1. Q8_0 x Q8_0 Batched GEMM
\ ===========================================================================

\ Load shared weights for 2 rows (x6=w0, x7=w1) at block byte offsets (doff, qlo, qhi)
\ Row 0 -> q16, q17, s18; Row 1 -> q19, q20, s21
: emit-q8-load-w2 ( doff$ lo$ hi$ -- )
  { da du la lu ha hu }
  s" ldur q16, [x6, #" type la lu type s" ]" line
  s" ldur q17, [x6, #" type ha hu type s" ]" line
  s" ldur h18, [x6, #" type da du type s" ]" line
  s" ldur q19, [x7, #" type la lu type s" ]" line
  s" ldur q20, [x7, #" type ha hu type s" ]" line
  s" ldur h21, [x7, #" type da du type s" ]" line
  s" fcvt s18, h18" line
  s" fcvt s21, h21" line ;

\ Accumulate 1 token x_reg against preloaded 2 weight rows into (acc0, acc1)
: emit-q8-fma-tok ( xreg$ acc0$ acc1$ doff$ lo$ hi$ -- )
  { xra xru a0a a0u a1a a1u da du la lu ha hu }
  s" ldur q22, [" type xra xru type s" , #" type la lu type s" ]" line
  s" ldur q23, [" type xra xru type s" , #" type ha hu type s" ]" line
  s" ldur h24, [" type xra xru type s" , #" type da du type s" ]" line
  s" movi v25.4s, #0" line
  s" movi v27.4s, #0" line
  s" sdot v25.4s, v16.16b, v22.16b" line
  s" sdot v27.4s, v19.16b, v22.16b" line
  s" sdot v25.4s, v17.16b, v23.16b" line
  s" sdot v27.4s, v20.16b, v23.16b" line
  s" fcvt s24, h24" line
  s" scvtf v25.4s, v25.4s" line
  s" scvtf v27.4s, v27.4s" line
  s" fmul s26, s18, s24" line
  s" fmul s28, s21, s24" line
  s" fmla " type a0a a0u type s" .4s, v25.4s, v26.s[0]" line
  s" fmla " type a1a a1u type s" .4s, v27.4s, v28.s[0]" line ;

\ Reduce (a0, a1) -> 2 floats in d(a0) and store at [x10], advancing x10 += x26
: emit-q8-red-store2 ( a0$ a1$ dreg$ -- )
  { a0a a0u a1a a1u da du }
  s" faddp " type a0a a0u type s" .4s, " type a0a a0u type s" .4s, " type a1a a1u type s" .4s" line
  s" faddp " type a0a a0u type s" .4s, " type a0a a0u type s" .4s, " type a0a a0u type s" .4s" line
  s" str " type da du type s" , [x10]" line
  s" add x10, x10, x26" line ;

\ Exact 1-row 4-accumulator Q8_0 body for trailing odd row (matches Lf2t in generate-q8_0-q8_0.fs)
\ Expects x6=w_row, x12=x_ptr, x8=nb (>0); returns s0.
: emit-q8-odd-1row ( prefix$ -- )
  { pa pu }
  s" movi v0.4s, #0" line
  s" cmp x8, #4" line
  s" b.lo " type pa pu type s" _t2" line
  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line
  s" movi v3.4s, #0" line
  pa pu type s" _k4:" line
  \ blocks 0..3 into v0..v3
  s" ldur q16, [x6, #2]" line    s" ldur q17, [x6, #18]" line   s" ldur h18, [x6, #0]" line
  s" ldur q22, [x12, #2]" line   s" ldur q23, [x12, #18]" line  s" ldur h24, [x12, #0]" line
  s" movi v25.4s, #0" line
  s" sdot v25.4s, v16.16b, v22.16b" line  s" sdot v25.4s, v17.16b, v23.16b" line
  s" scvtf v25.4s, v25.4s" line  s" fcvt s18, h18" line  s" fcvt s24, h24" line
  s" fmul s26, s18, s24" line    s" fmla v0.4s, v25.4s, v26.s[0]" line

  s" ldur q16, [x6, #36]" line   s" ldur q17, [x6, #52]" line   s" ldur h18, [x6, #34]" line
  s" ldur q22, [x12, #36]" line  s" ldur q23, [x12, #52]" line  s" ldur h24, [x12, #34]" line
  s" movi v25.4s, #0" line
  s" sdot v25.4s, v16.16b, v22.16b" line  s" sdot v25.4s, v17.16b, v23.16b" line
  s" scvtf v25.4s, v25.4s" line  s" fcvt s18, h18" line  s" fcvt s24, h24" line
  s" fmul s26, s18, s24" line    s" fmla v1.4s, v25.4s, v26.s[0]" line

  s" ldur q16, [x6, #70]" line   s" ldur q17, [x6, #86]" line   s" ldur h18, [x6, #68]" line
  s" ldur q22, [x12, #70]" line  s" ldur q23, [x12, #86]" line  s" ldur h24, [x12, #68]" line
  s" movi v25.4s, #0" line
  s" sdot v25.4s, v16.16b, v22.16b" line  s" sdot v25.4s, v17.16b, v23.16b" line
  s" scvtf v25.4s, v25.4s" line  s" fcvt s18, h18" line  s" fcvt s24, h24" line
  s" fmul s26, s18, s24" line    s" fmla v2.4s, v25.4s, v26.s[0]" line

  s" ldur q16, [x6, #104]" line  s" ldur q17, [x6, #120]" line  s" ldur h18, [x6, #102]" line
  s" ldur q22, [x12, #104]" line s" ldur q23, [x12, #120]" line s" ldur h24, [x12, #102]" line
  s" movi v25.4s, #0" line
  s" sdot v25.4s, v16.16b, v22.16b" line  s" sdot v25.4s, v17.16b, v23.16b" line
  s" scvtf v25.4s, v25.4s" line  s" fcvt s18, h18" line  s" fcvt s24, h24" line
  s" fmul s26, s18, s24" line    s" fmla v3.4s, v25.4s, v26.s[0]" line

  s" add x6,  x6,  #136" line
  s" add x12, x12, #136" line
  s" sub x8,  x8,  #4" line
  s" cmp x8,  #4" line
  s" b.hs " type pa pu type s" _k4" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" cbz x8, " type pa pu type s" _red" line

  pa pu type s" _t2:" line
  s" cmp x8, #2" line
  s" b.lo " type pa pu type s" _t1" line
  s" movi v1.4s, #0" line
  s" ldur q16, [x6, #2]" line    s" ldur q17, [x6, #18]" line   s" ldur h18, [x6, #0]" line
  s" ldur q22, [x12, #2]" line   s" ldur q23, [x12, #18]" line  s" ldur h24, [x12, #0]" line
  s" movi v25.4s, #0" line
  s" sdot v25.4s, v16.16b, v22.16b" line  s" sdot v25.4s, v17.16b, v23.16b" line
  s" scvtf v25.4s, v25.4s" line  s" fcvt s18, h18" line  s" fcvt s24, h24" line
  s" fmul s26, s18, s24" line    s" fmla v0.4s, v25.4s, v26.s[0]" line

  s" ldur q16, [x6, #36]" line   s" ldur q17, [x6, #52]" line   s" ldur h18, [x6, #34]" line
  s" ldur q22, [x12, #36]" line  s" ldur q23, [x12, #52]" line  s" ldur h24, [x12, #34]" line
  s" movi v25.4s, #0" line
  s" sdot v25.4s, v16.16b, v22.16b" line  s" sdot v25.4s, v17.16b, v23.16b" line
  s" scvtf v25.4s, v25.4s" line  s" fcvt s18, h18" line  s" fcvt s24, h24" line
  s" fmul s26, s18, s24" line    s" fmla v1.4s, v25.4s, v26.s[0]" line

  s" fadd v0.4s, v0.4s, v1.4s" line
  s" add x6,  x6,  #68" line
  s" add x12, x12, #68" line
  s" sub x8,  x8,  #2" line
  s" cbz x8, " type pa pu type s" _red" line

  pa pu type s" _t1:" line
  s" ldur q16, [x6, #2]" line    s" ldur q17, [x6, #18]" line   s" ldur h18, [x6, #0]" line
  s" ldur q22, [x12, #2]" line   s" ldur q23, [x12, #18]" line  s" ldur h24, [x12, #0]" line
  s" movi v25.4s, #0" line
  s" sdot v25.4s, v16.16b, v22.16b" line  s" sdot v25.4s, v17.16b, v23.16b" line
  s" scvtf v25.4s, v25.4s" line  s" fcvt s18, h18" line  s" fcvt s24, h24" line
  s" fmul s26, s18, s24" line    s" fmla v0.4s, v25.4s, v26.s[0]" line

  pa pu type s" _red:" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" faddp s0, v0.2s" line ;

: emit-gemm-q8 ( -- )
  s" .p2align 4" line
  s" .globl _gemm_q8_0_q8_0_forth_neon" line
  s" _gemm_q8_0_q8_0_forth_neon:" line
  s" cbz x3, Lq8_ret" line
  s" cbz x4, Lq8_ret" line
  s" lsr x7, x5, #5" line
  s" cbz x7, Lq8_zero" line

  emit-save-frame
  s" mov x19, x0" line
  s" mov x20, x1" line
  s" mov x21, x2" line
  s" mov x22, x3" line
  s" mov x23, x4" line
  s" mov x24, x7" line
  s" lsl x25, x7, #5" line
  s" add x25, x25, x7, lsl #1" line
  s" lsl x26, x6, #2" line

  s" cmp x23, #2" line
  s" b.lo Lq8_odd" line

  \ --- Outer 2-row loop ---
  s" Lq8_row2:" line
  s" mov x0, x19" line
  s" add x1, x0, x25" line
  s" add x19, x1, x25" line
  s" mov x10, x21" line
  s" add x21, x21, #8" line
  s" sub x23, x23, #2" line
  s" mov x9, x20" line
  s" mov x11, x22" line

  \ NR = 4 tokens
  s" cmp x11, #4" line
  s" b.lo Lq8_b2" line
  s" Lq8_b4:" line
  s" mov x12, x9" line
  s" add x13, x12, x25" line
  s" add x14, x13, x25" line
  s" add x15, x14, x25" line
  s" add x9,  x15, x25" line
  s" mov x6, x0" line
  s" mov x7, x1" line
  s" mov x8, x24" line
  s" movi v0.4s,  #0" line  s" movi v1.4s,  #0" line  s" movi v2.4s,  #0" line  s" movi v3.4s,  #0" line
  s" movi v4.4s,  #0" line  s" movi v5.4s,  #0" line  s" movi v6.4s,  #0" line  s" movi v7.4s,  #0" line
  s" movi v8.4s,  #0" line  s" movi v9.4s,  #0" line  s" movi v10.4s, #0" line  s" movi v11.4s, #0" line
  s" movi v12.4s, #0" line  s" movi v13.4s, #0" line  s" movi v14.4s, #0" line  s" movi v15.4s, #0" line
  s" cmp x8, #2" line
  s" b.lo Lq8_b4_k1" line
  s" Lq8_b4_k2:" line
  s" 0" s" 2" s" 18" emit-q8-load-w2
  s" x12" s" v0"  s" v4"  s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" x13" s" v1"  s" v5"  s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" x14" s" v2"  s" v6"  s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" x15" s" v3"  s" v7"  s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" 34" s" 36" s" 52" emit-q8-load-w2
  s" x12" s" v8"  s" v12" s" 34" s" 36" s" 52" emit-q8-fma-tok
  s" x13" s" v9"  s" v13" s" 34" s" 36" s" 52" emit-q8-fma-tok
  s" x14" s" v10" s" v14" s" 34" s" 36" s" 52" emit-q8-fma-tok
  s" x15" s" v11" s" v15" s" 34" s" 36" s" 52" emit-q8-fma-tok
  s" add x6,  x6,  #68" line
  s" add x7,  x7,  #68" line
  s" add x12, x12, #68" line
  s" add x13, x13, #68" line
  s" add x14, x14, #68" line
  s" add x15, x15, #68" line
  s" sub x8,  x8,  #2" line
  s" cmp x8,  #2" line
  s" b.hs Lq8_b4_k2" line
  s" fadd v0.4s, v0.4s, v8.4s" line
  s" fadd v1.4s, v1.4s, v9.4s" line
  s" fadd v2.4s, v2.4s, v10.4s" line
  s" fadd v3.4s, v3.4s, v11.4s" line
  s" fadd v4.4s, v4.4s, v12.4s" line
  s" fadd v5.4s, v5.4s, v13.4s" line
  s" fadd v6.4s, v6.4s, v14.4s" line
  s" fadd v7.4s, v7.4s, v15.4s" line
  s" cbz x8, Lq8_b4_red" line
  s" Lq8_b4_k1:" line
  s" 0" s" 2" s" 18" emit-q8-load-w2
  s" x12" s" v0" s" v4" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" x13" s" v1" s" v5" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" x14" s" v2" s" v6" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" x15" s" v3" s" v7" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" Lq8_b4_red:" line
  s" v0" s" v4" s" d0" emit-q8-red-store2
  s" v1" s" v5" s" d1" emit-q8-red-store2
  s" v2" s" v6" s" d2" emit-q8-red-store2
  s" v3" s" v7" s" d3" emit-q8-red-store2
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs Lq8_b4" line

  \ NR = 2 tokens tail
  s" Lq8_b2:" line
  s" cmp x11, #2" line
  s" b.lo Lq8_b1" line
  s" mov x12, x9" line
  s" add x13, x12, x25" line
  s" add x9,  x13, x25" line
  s" mov x6, x0" line
  s" mov x7, x1" line
  s" mov x8, x24" line
  s" movi v0.4s, #0" line  s" movi v1.4s, #0" line
  s" movi v4.4s, #0" line  s" movi v5.4s, #0" line
  s" movi v8.4s, #0" line  s" movi v9.4s, #0" line
  s" movi v12.4s, #0" line s" movi v13.4s, #0" line
  s" cmp x8, #2" line
  s" b.lo Lq8_b2_k1" line
  s" Lq8_b2_k2:" line
  s" 0" s" 2" s" 18" emit-q8-load-w2
  s" x12" s" v0" s" v4" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" x13" s" v1" s" v5" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" 34" s" 36" s" 52" emit-q8-load-w2
  s" x12" s" v8" s" v12" s" 34" s" 36" s" 52" emit-q8-fma-tok
  s" x13" s" v9" s" v13" s" 34" s" 36" s" 52" emit-q8-fma-tok
  s" add x6,  x6,  #68" line
  s" add x7,  x7,  #68" line
  s" add x12, x12, #68" line
  s" add x13, x13, #68" line
  s" sub x8,  x8,  #2" line
  s" cmp x8,  #2" line
  s" b.hs Lq8_b2_k2" line
  s" fadd v0.4s, v0.4s, v8.4s" line
  s" fadd v1.4s, v1.4s, v9.4s" line
  s" fadd v4.4s, v4.4s, v12.4s" line
  s" fadd v5.4s, v5.4s, v13.4s" line
  s" cbz x8, Lq8_b2_red" line
  s" Lq8_b2_k1:" line
  s" 0" s" 2" s" 18" emit-q8-load-w2
  s" x12" s" v0" s" v4" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" x13" s" v1" s" v5" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" Lq8_b2_red:" line
  s" v0" s" v4" s" d0" emit-q8-red-store2
  s" v1" s" v5" s" d1" emit-q8-red-store2
  s" sub x11, x11, #2" line

  \ NR = 1 token tail
  s" Lq8_b1:" line
  s" cbz x11, Lq8_row2_next" line
  s" mov x12, x9" line
  s" mov x6, x0" line
  s" mov x7, x1" line
  s" mov x8, x24" line
  s" movi v0.4s, #0" line  s" movi v4.4s, #0" line
  s" movi v8.4s, #0" line  s" movi v12.4s, #0" line
  s" cmp x8, #2" line
  s" b.lo Lq8_b1_k1" line
  s" Lq8_b1_k2:" line
  s" 0" s" 2" s" 18" emit-q8-load-w2
  s" x12" s" v0" s" v4" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" 34" s" 36" s" 52" emit-q8-load-w2
  s" x12" s" v8" s" v12" s" 34" s" 36" s" 52" emit-q8-fma-tok
  s" add x6,  x6,  #68" line
  s" add x7,  x7,  #68" line
  s" add x12, x12, #68" line
  s" sub x8,  x8,  #2" line
  s" cmp x8,  #2" line
  s" b.hs Lq8_b1_k2" line
  s" fadd v0.4s, v0.4s, v8.4s" line
  s" fadd v4.4s, v4.4s, v12.4s" line
  s" cbz x8, Lq8_b1_red" line
  s" Lq8_b1_k1:" line
  s" 0" s" 2" s" 18" emit-q8-load-w2
  s" x12" s" v0" s" v4" s" 0" s" 2" s" 18" emit-q8-fma-tok
  s" Lq8_b1_red:" line
  s" v0" s" v4" s" d0" emit-q8-red-store2

  s" Lq8_row2_next:" line
  s" cmp x23, #2" line
  s" b.hs Lq8_row2" line

  \ --- Trailing odd row (M & 1 == 1) ---
  s" Lq8_odd:" line
  s" cbz x23, Lq8_done" line
  s" mov x9,  x20" line
  s" mov x10, x21" line
  s" mov x11, x22" line
  s" Lq8_odd_b:" line
  s" mov x6,  x19" line
  s" mov x12, x9" line
  s" mov x8,  x24" line
  s" Lq8o" emit-q8-odd-1row
  s" str s0, [x10]" line
  s" add x10, x10, x26" line
  s" add x9,  x9,  x25" line
  s" subs x11, x11, #1" line
  s" b.ne Lq8_odd_b" line

  s" Lq8_done:" line
  emit-restore-frame

  s" Lq8_ret:" line
  s" ret" line
  s" Lq8_zero:" line
  s" Lq8z" emit-zero-y-loop ;

\ ===========================================================================
\ 2. BF16 x F32 and FP16 x F32 Batched GEMM (IEEE binary64 accumulation)
\ ===========================================================================

\ Load 8 u16 weights from [x6, #woff] and widen once to v26.2d..v29.2d
: emit-u16-load-w8 ( bf16? woff$ -- )
  { bf16? wa wu }
  s" ldur q22, [x6, #" type wa wu type s" ]" line
  bf16? if
    s" shll   v24.4s, v22.4h, #16" line
    s" shll2  v25.4s, v22.8h, #16" line
  else
    s" fcvtl  v24.4s, v22.4h" line
    s" fcvtl2 v25.4s, v22.8h" line
  then
  s" fcvtl  v26.2d, v24.2s" line
  s" fcvtl2 v27.2d, v24.4s" line
  s" fcvtl  v28.2d, v25.2s" line
  s" fcvtl2 v29.2d, v25.4s" line ;

\ Load 8 f32 activations from [xreg, #x0, #x1], widen to v18..v21.2d, FMA into a0..a3.2d
: emit-u16-fma-tok8 ( xreg$ x0$ x1$ a0$ a1$ a2$ a3$ -- )
  { xra xru x0a x0u x1a x1u a0a a0u a1a a1u a2a a2u a3a a3u }
  s" ldur q16, [" type xra xru type s" , #" type x0a x0u type s" ]" line
  s" ldur q17, [" type xra xru type s" , #" type x1a x1u type s" ]" line
  s" fcvtl  v18.2d, v16.2s" line
  s" fcvtl2 v19.2d, v16.4s" line
  s" fcvtl  v20.2d, v17.2s" line
  s" fcvtl2 v21.2d, v17.4s" line
  s" fmla " type a0a a0u type s" .2d, v26.2d, v18.2d" line
  s" fmla " type a1a a1u type s" .2d, v27.2d, v19.2d" line
  s" fmla " type a2a a2u type s" .2d, v28.2d, v20.2d" line
  s" fmla " type a3a a3u type s" .2d, v29.2d, v21.2d" line ;

: emit-f64-tree4 ( a0$ a1$ a2$ a3$ -- )
  { a0a a0u a1a a1u a2a a2u a3a a3u }
  s" fadd " type a0a a0u type s" .2d, " type a0a a0u type s" .2d, " type a1a a1u type s" .2d" line
  s" fadd " type a2a a2u type s" .2d, " type a2a a2u type s" .2d, " type a3a a3u type s" .2d" line
  s" fadd " type a0a a0u type s" .2d, " type a0a a0u type s" .2d, " type a2a a2u type s" .2d" line ;

: emit-u16-load-w1-d26 ( bf16? -- )
  if
    s" ldrh w2,  [x6], #2" line
    s" lsl  w2,  w2,  #16" line
    s" fmov s26, w2" line
    s" fcvt d26, s26" line
  else
    s" ldr  h26, [x6], #2" line
    s" fcvt s26, h26" line
    s" fcvt d26, s26" line
  then ;

: emit-gemm-u16 ( bf16? sym$ prefix$ -- )
  { bf16? sa su pa pu }
  s" .p2align 4" line
  s" .globl " type sa su line
  sa su type s" :" line
  s" cbz x3, " type pa pu type s" _ret" line
  s" cbz x4, " type pa pu type s" _ret" line
  s" cbz x5, " type pa pu type s" _zero" line

  emit-save-frame
  s" mov x19, x0" line
  s" mov x20, x1" line
  s" mov x21, x2" line
  s" mov x22, x3" line
  s" bic x23, x4, #1" line   \ M_even = M & ~1 (paired rows)
  s" and x17, x4, #1" line   \ M_odd  = M & 1  (trailing odd row)
  s" mov x24, x5" line       \ K
  s" lsl x25, x5, #2" line   \ x_stride = K * 4 bytes (w_stride = x25 >> 1)
  s" lsl x26, x6, #2" line   \ y_stride = ldy * 4 bytes
  s" mov x16, #0" line       \ 0 = paired row, 1 = trailing odd row

  s" cbz x23, " type pa pu type s" _check_odd" line

  pa pu type s" _row:" line
  s" mov x0,  x19" line
  s" add x19, x19, x25, lsr #1" line
  s" mov x10, x21" line
  s" add x21, x21, #4" line
  s" mov x9,  x20" line
  s" mov x11, x22" line

  \ --- NR = 4 tokens ---
  s" cmp x11, #4" line
  s" b.lo " type pa pu type s" _b2" line
  pa pu type s" _b4:" line
  s" mov x12, x9" line
  s" add x13, x12, x25" line
  s" add x14, x13, x25" line
  s" add x15, x14, x25" line
  s" add x9,  x15, x25" line
  s" mov x6,  x0" line
  s" mov x8,  x24" line
  s" movi v0.2d,  #0" line  s" movi v1.2d,  #0" line  s" movi v2.2d,  #0" line  s" movi v3.2d,  #0" line
  s" movi v4.2d,  #0" line  s" movi v5.2d,  #0" line  s" movi v6.2d,  #0" line  s" movi v7.2d,  #0" line
  s" movi v8.2d,  #0" line  s" movi v9.2d,  #0" line  s" movi v10.2d, #0" line  s" movi v11.2d, #0" line
  s" movi v12.2d, #0" line  s" movi v13.2d, #0" line  s" movi v14.2d, #0" line  s" movi v15.2d, #0" line
  s" cmp x8, #16" line
  s" b.lo " type pa pu type s" _b4_lt16" line
  pa pu type s" _b4_k16:" line
  bf16? s" 0" emit-u16-load-w8
  s" x12" s" 0" s" 16" s" v0"  s" v1"  s" v2"  s" v3"  emit-u16-fma-tok8
  s" x13" s" 0" s" 16" s" v4"  s" v5"  s" v6"  s" v7"  emit-u16-fma-tok8
  s" x14" s" 0" s" 16" s" v8"  s" v9"  s" v10" s" v11" emit-u16-fma-tok8
  s" x15" s" 0" s" 16" s" v12" s" v13" s" v14" s" v15" emit-u16-fma-tok8
  bf16? s" 16" emit-u16-load-w8
  s" x12" s" 32" s" 48" s" v0"  s" v1"  s" v2"  s" v3"  emit-u16-fma-tok8
  s" x13" s" 32" s" 48" s" v4"  s" v5"  s" v6"  s" v7"  emit-u16-fma-tok8
  s" x14" s" 32" s" 48" s" v8"  s" v9"  s" v10" s" v11" emit-u16-fma-tok8
  s" x15" s" 32" s" 48" s" v12" s" v13" s" v14" s" v15" emit-u16-fma-tok8
  s" add x6,  x6,  #32" line
  s" add x12, x12, #64" line
  s" add x13, x13, #64" line
  s" add x14, x14, #64" line
  s" add x15, x15, #64" line
  s" sub x8,  x8,  #16" line
  s" cmp x8,  #16" line
  s" b.hs " type pa pu type s" _b4_k16" line

  pa pu type s" _b4_lt16:" line
  s" cbnz x16, " type pa pu type s" _b4_odd8" line
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b4_red" line
  bf16? s" 0" emit-u16-load-w8
  s" x12" s" 0" s" 16" s" v0"  s" v1"  s" v2"  s" v3"  emit-u16-fma-tok8
  s" x13" s" 0" s" 16" s" v4"  s" v5"  s" v6"  s" v7"  emit-u16-fma-tok8
  s" x14" s" 0" s" 16" s" v8"  s" v9"  s" v10" s" v11" emit-u16-fma-tok8
  s" x15" s" 0" s" 16" s" v12" s" v13" s" v14" s" v15" emit-u16-fma-tok8
  s" add x6,  x6,  #16" line
  s" add x12, x12, #32" line
  s" add x13, x13, #32" line
  s" add x14, x14, #32" line
  s" add x15, x15, #32" line
  s" sub x8,  x8,  #8" line
  pa pu type s" _b4_red:" line
  s" v0"  s" v1"  s" v2"  s" v3"  emit-f64-tree4
  s" v4"  s" v5"  s" v6"  s" v7"  emit-f64-tree4
  s" v8"  s" v9"  s" v10" s" v11" emit-f64-tree4
  s" v12" s" v13" s" v14" s" v15" emit-f64-tree4
  s" b " type pa pu type s" _b4_hadd" line

  pa pu type s" _b4_odd8:" line
  s" v0"  s" v1"  s" v2"  s" v3"  emit-f64-tree4
  s" v4"  s" v5"  s" v6"  s" v7"  emit-f64-tree4
  s" v8"  s" v9"  s" v10" s" v11" emit-f64-tree4
  s" v12" s" v13" s" v14" s" v15" emit-f64-tree4
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b4_hadd" line
  bf16? s" 0" emit-u16-load-w8
  s" x12" s" 0" s" 16" s" v0"  s" v0"  s" v0"  s" v0"  emit-u16-fma-tok8
  s" x13" s" 0" s" 16" s" v4"  s" v4"  s" v4"  s" v4"  emit-u16-fma-tok8
  s" x14" s" 0" s" 16" s" v8"  s" v8"  s" v8"  s" v8"  emit-u16-fma-tok8
  s" x15" s" 0" s" 16" s" v12" s" v12" s" v12" s" v12" emit-u16-fma-tok8
  s" add x6,  x6,  #16" line
  s" add x12, x12, #32" line
  s" add x13, x13, #32" line
  s" add x14, x14, #32" line
  s" add x15, x15, #32" line
  s" sub x8,  x8,  #8" line

  pa pu type s" _b4_hadd:" line
  s" faddp d0,  v0.2d" line
  s" faddp d4,  v4.2d" line
  s" faddp d8,  v8.2d" line
  s" faddp d12, v12.2d" line
  s" cbz x8, " type pa pu type s" _b4_st" line
  pa pu type s" _b4_k1:" line
  bf16? emit-u16-load-w1-d26
  s" ldr s18, [x12], #4" line  s" fcvt d18, s18" line  s" fmadd d0,  d26, d18, d0" line
  s" ldr s19, [x13], #4" line  s" fcvt d19, s19" line  s" fmadd d4,  d26, d19, d4" line
  s" ldr s20, [x14], #4" line  s" fcvt d20, s20" line  s" fmadd d8,  d26, d20, d8" line
  s" ldr s21, [x15], #4" line  s" fcvt d21, s21" line  s" fmadd d12, d26, d21, d12" line
  s" subs x8, x8, #1" line
  s" b.ne " type pa pu type s" _b4_k1" line
  pa pu type s" _b4_st:" line
  s" fcvt s0,  d0" line   s" str s0,  [x10]" line  s" add x10, x10, x26" line
  s" fcvt s4,  d4" line   s" str s4,  [x10]" line  s" add x10, x10, x26" line
  s" fcvt s8,  d8" line   s" str s8,  [x10]" line  s" add x10, x10, x26" line
  s" fcvt s12, d12" line  s" str s12, [x10]" line  s" add x10, x10, x26" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs " type pa pu type s" _b4" line

  \ --- NR = 2 tokens tail ---
  pa pu type s" _b2:" line
  s" cmp x11, #2" line
  s" b.lo " type pa pu type s" _b1" line
  s" mov x12, x9" line
  s" add x13, x12, x25" line
  s" add x9,  x13, x25" line
  s" mov x6,  x0" line
  s" mov x8,  x24" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  s" movi v4.2d, #0" line  s" movi v5.2d, #0" line  s" movi v6.2d, #0" line  s" movi v7.2d, #0" line
  s" cmp x8, #16" line
  s" b.lo " type pa pu type s" _b2_lt16" line
  pa pu type s" _b2_k16:" line
  bf16? s" 0" emit-u16-load-w8
  s" x12" s" 0" s" 16" s" v0" s" v1" s" v2" s" v3" emit-u16-fma-tok8
  s" x13" s" 0" s" 16" s" v4" s" v5" s" v6" s" v7" emit-u16-fma-tok8
  bf16? s" 16" emit-u16-load-w8
  s" x12" s" 32" s" 48" s" v0" s" v1" s" v2" s" v3" emit-u16-fma-tok8
  s" x13" s" 32" s" 48" s" v4" s" v5" s" v6" s" v7" emit-u16-fma-tok8
  s" add x6,  x6,  #32" line
  s" add x12, x12, #64" line
  s" add x13, x13, #64" line
  s" sub x8,  x8,  #16" line
  s" cmp x8,  #16" line
  s" b.hs " type pa pu type s" _b2_k16" line

  pa pu type s" _b2_lt16:" line
  s" cbnz x16, " type pa pu type s" _b2_odd8" line
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b2_red" line
  bf16? s" 0" emit-u16-load-w8
  s" x12" s" 0" s" 16" s" v0" s" v1" s" v2" s" v3" emit-u16-fma-tok8
  s" x13" s" 0" s" 16" s" v4" s" v5" s" v6" s" v7" emit-u16-fma-tok8
  s" add x6,  x6,  #16" line
  s" add x12, x12, #32" line
  s" add x13, x13, #32" line
  s" sub x8,  x8,  #8" line
  pa pu type s" _b2_red:" line
  s" v0" s" v1" s" v2" s" v3" emit-f64-tree4
  s" v4" s" v5" s" v6" s" v7" emit-f64-tree4
  s" b " type pa pu type s" _b2_hadd" line

  pa pu type s" _b2_odd8:" line
  s" v0" s" v1" s" v2" s" v3" emit-f64-tree4
  s" v4" s" v5" s" v6" s" v7" emit-f64-tree4
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b2_hadd" line
  bf16? s" 0" emit-u16-load-w8
  s" x12" s" 0" s" 16" s" v0" s" v0" s" v0" s" v0" emit-u16-fma-tok8
  s" x13" s" 0" s" 16" s" v4" s" v4" s" v4" s" v4" emit-u16-fma-tok8
  s" add x6,  x6,  #16" line
  s" add x12, x12, #32" line
  s" add x13, x13, #32" line
  s" sub x8,  x8,  #8" line

  pa pu type s" _b2_hadd:" line
  s" faddp d0, v0.2d" line
  s" faddp d4, v4.2d" line
  s" cbz x8, " type pa pu type s" _b2_st" line
  pa pu type s" _b2_k1:" line
  bf16? emit-u16-load-w1-d26
  s" ldr s18, [x12], #4" line  s" fcvt d18, s18" line  s" fmadd d0, d26, d18, d0" line
  s" ldr s19, [x13], #4" line  s" fcvt d19, s19" line  s" fmadd d4, d26, d19, d4" line
  s" subs x8, x8, #1" line
  s" b.ne " type pa pu type s" _b2_k1" line
  pa pu type s" _b2_st:" line
  s" fcvt s0, d0" line  s" str s0, [x10]" line  s" add x10, x10, x26" line
  s" fcvt s4, d4" line  s" str s4, [x10]" line  s" add x10, x10, x26" line
  s" sub x11, x11, #2" line

  \ --- NR = 1 token tail ---
  pa pu type s" _b1:" line
  s" cbz x11, " type pa pu type s" _row_next" line
  s" mov x12, x9" line
  s" mov x6,  x0" line
  s" mov x8,  x24" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  s" cmp x8, #16" line
  s" b.lo " type pa pu type s" _b1_lt16" line
  pa pu type s" _b1_k16:" line
  bf16? s" 0" emit-u16-load-w8
  s" x12" s" 0" s" 16" s" v0" s" v1" s" v2" s" v3" emit-u16-fma-tok8
  bf16? s" 16" emit-u16-load-w8
  s" x12" s" 32" s" 48" s" v0" s" v1" s" v2" s" v3" emit-u16-fma-tok8
  s" add x6,  x6,  #32" line
  s" add x12, x12, #64" line
  s" sub x8,  x8,  #16" line
  s" cmp x8,  #16" line
  s" b.hs " type pa pu type s" _b1_k16" line

  pa pu type s" _b1_lt16:" line
  s" cbnz x16, " type pa pu type s" _b1_odd8" line
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b1_red" line
  bf16? s" 0" emit-u16-load-w8
  s" x12" s" 0" s" 16" s" v0" s" v1" s" v2" s" v3" emit-u16-fma-tok8
  s" add x6,  x6,  #16" line
  s" add x12, x12, #32" line
  s" sub x8,  x8,  #8" line
  pa pu type s" _b1_red:" line
  s" v0" s" v1" s" v2" s" v3" emit-f64-tree4
  s" b " type pa pu type s" _b1_hadd" line

  pa pu type s" _b1_odd8:" line
  s" v0" s" v1" s" v2" s" v3" emit-f64-tree4
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b1_hadd" line
  bf16? s" 0" emit-u16-load-w8
  s" x12" s" 0" s" 16" s" v0" s" v0" s" v0" s" v0" emit-u16-fma-tok8
  s" add x6,  x6,  #16" line
  s" add x12, x12, #32" line
  s" sub x8,  x8,  #8" line

  pa pu type s" _b1_hadd:" line
  s" faddp d0, v0.2d" line
  s" cbz x8, " type pa pu type s" _b1_st" line
  pa pu type s" _b1_k1:" line
  bf16? emit-u16-load-w1-d26
  s" ldr s18, [x12], #4" line  s" fcvt d18, s18" line  s" fmadd d0, d26, d18, d0" line
  s" subs x8, x8, #1" line
  s" b.ne " type pa pu type s" _b1_k1" line
  pa pu type s" _b1_st:" line
  s" fcvt s0, d0" line  s" str s0, [x10]" line

  pa pu type s" _row_next:" line
  s" cbnz x16, " type pa pu type s" _done" line
  s" subs x23, x23, #1" line
  s" b.ne " type pa pu type s" _row" line

  pa pu type s" _check_odd:" line
  s" cbz x17, " type pa pu type s" _done" line
  s" mov x16, #1" line
  s" b " type pa pu type s" _row" line

  pa pu type s" _done:" line
  emit-restore-frame

  pa pu type s" _ret:" line
  s" ret" line
  pa pu type s" _zero:" line
  pa pu emit-zero-y-loop ;

: emit-all ( -- )
  s" .text" line
  emit-gemm-q8
  true  s" _gemm_bf16_f32_forth_neon" s" Lbf" emit-gemm-u16
  false s" _gemm_f16_f32_forth_neon"  s" Lf16" emit-gemm-u16 ;

emit-all bye
