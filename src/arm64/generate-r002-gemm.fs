\ FORTHBrain R002 — Experimental Forth-Authored ARM64 NEON BF16/FP16 Batched GEMM Kernels
\ Preserves exact 4-acc binary64 accumulation tree of gemm_{bf16,f16}_f32_forth_neon (0-byte diff).
\
\ Exports:
\   1. r002_f32_to_f64(const float *src, double *dst, size_t n)
\   2. r002_bf16_gemm_b4_pw(W, X_f32, Y, B, M, K, ldy)  -- drop-in ABI, b4-outer M-inner, stack X_f64
\   3. r002_f16_gemm_b4_pw (W, X_f32, Y, B, M, K, ldy)  -- drop-in ABI, b4-outer M-inner, stack X_f64
\   4. r002_bf16_gemm_f64x (W, X_f64, Y, B, M, K, ldy)  -- M-outer NR=4 with pre-widened X_f64 (1 pass over W)
\   5. r002_f16_gemm_f64x  (W, X_f64, Y, B, M, K, ldy)  -- M-outer NR=4 with pre-widened X_f64 (1 pass over W)

: line ( c-addr u -- ) type cr ;

: emit-save-frame-gemm ( -- )
  s" sub sp, sp, #160" line
  s" stp x19, x20, [sp, #0]" line
  s" stp x21, x22, [sp, #16]" line
  s" stp x23, x24, [sp, #32]" line
  s" stp x25, x26, [sp, #48]" line
  s" stp x27, x28, [sp, #64]" line
  s" stp d8,  d9,  [sp, #80]" line
  s" stp d10, d11, [sp, #96]" line
  s" stp d12, d13, [sp, #112]" line
  s" stp d14, d15, [sp, #128]" line
  s" stp x29, x30, [sp, #144]" line ;

: emit-restore-frame-gemm ( -- )
  s" ldp x29, x30, [sp, #144]" line
  s" ldp x19, x20, [sp, #0]" line
  s" ldp x21, x22, [sp, #16]" line
  s" ldp x23, x24, [sp, #32]" line
  s" ldp x25, x26, [sp, #48]" line
  s" ldp x27, x28, [sp, #64]" line
  s" ldp d8,  d9,  [sp, #80]" line
  s" ldp d10, d11, [sp, #96]" line
  s" ldp d12, d13, [sp, #112]" line
  s" ldp d14, d15, [sp, #128]" line
  s" add sp, sp, #160" line
  s" ret" line ;

: emit-zero-y ( pa pu -- )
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

\ Widen 8 u16 weights from wreg$ into dst0..dst3 (v.2d) using v30, v31 scratch
: emit-widen8-w ( bf16? wreg$ d0$ d1$ d2$ d3$ -- )
  { bf16? wa wu d0a d0u d1a d1u d2a d2u d3a d3u }
  bf16? if
    s" shll   v30.4s, " type wa wu type s" .4h, #16" line
    s" shll2  v31.4s, " type wa wu type s" .8h, #16" line
  else
    s" fcvtl  v30.4s, " type wa wu type s" .4h" line
    s" fcvtl2 v31.4s, " type wa wu type s" .8h" line
  then
  s" fcvtl  " type d0a d0u type s" .2d, v30.2s" line
  s" fcvtl2 " type d1a d1u type s" .2d, v30.4s" line
  s" fcvtl  " type d2a d2u type s" .2d, v31.2s" line
  s" fcvtl2 " type d3a d3u type s" .2d, v31.4s" line ;

\ Load 8 f64 activations from [xreg, #o0/#o1] into v16..v19 and FMA with w0..w3 into a0..a3
: emit-fma-tok8-f64 ( xreg$ o0$ o1$ w0$ w1$ w2$ w3$ a0$ a1$ a2$ a3$ -- )
  { xra xru o0a o0u o1a o1u w0a w0u w1a w1u w2a w2u w3a w3u a0a a0u a1a a1u a2a a2u a3a a3u }
  s" ldp q16, q17, [" type xra xru type s" , #" type o0a o0u type s" ]" line
  s" ldp q18, q19, [" type xra xru type s" , #" type o1a o1u type s" ]" line
  s" fmla " type a0a a0u type s" .2d, " type w0a w0u type s" .2d, v16.2d" line
  s" fmla " type a1a a1u type s" .2d, " type w1a w1u type s" .2d, v17.2d" line
  s" fmla " type a2a a2u type s" .2d, " type w2a w2u type s" .2d, v18.2d" line
  s" fmla " type a3a a3u type s" .2d, " type w3a w3u type s" .2d, v19.2d" line ;

: emit-f64-tree4 ( a0$ a1$ a2$ a3$ -- )
  { a0a a0u a1a a1u a2a a2u a3a a3u }
  s" fadd " type a0a a0u type s" .2d, " type a0a a0u type s" .2d, " type a1a a1u type s" .2d" line
  s" fadd " type a2a a2u type s" .2d, " type a2a a2u type s" .2d, " type a3a a3u type s" .2d" line
  s" fadd " type a0a a0u type s" .2d, " type a0a a0u type s" .2d, " type a2a a2u type s" .2d" line ;

: emit-load-w1-d26 ( bf16? -- )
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

\ Helper: pre-widen count=x4 elements from x10 (f32) -> x12 (f64) using x11, v16..v21
: emit-pw-vec ( pa pu -- )
  { pa pu }
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _pwt" line
  pa pu type s" _pw8:" line
  s" ldp q16, q17, [x10], #32" line
  s" fcvtl  v18.2d, v16.2s" line
  s" fcvtl2 v19.2d, v16.4s" line
  s" fcvtl  v20.2d, v17.2s" line
  s" fcvtl2 v21.2d, v17.4s" line
  s" stp q18, q19, [x12], #32" line
  s" stp q20, q21, [x12], #32" line
  s" sub x11, x11, #8" line
  s" cmp x11, #8" line
  s" b.hs " type pa pu type s" _pw8" line
  pa pu type s" _pwt:" line
  s" cbz x11, " type pa pu type s" _pwd" line
  pa pu type s" _pw1:" line
  s" ldr s16, [x10], #4" line
  s" fcvt d16, s16" line
  s" str d16, [x12], #8" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _pw1" line
  pa pu type s" _pwd:" line ;

\ ===========================================================================
\ 1. r002_f32_to_f64(const float *src, double *dst, size_t n)
\ ===========================================================================
: emit-f32-to-f64 ( -- )
  s" .p2align 4" line
  s" .globl _r002_f32_to_f64" line
  s" _r002_f32_to_f64:" line
  s" cbz x2, Lcv_done" line
  s" cmp x2, #8" line
  s" b.lo Lcv_tail" line
  s" Lcv_8:" line
  s" ldp q16, q17, [x0], #32" line
  s" fcvtl  v18.2d, v16.2s" line
  s" fcvtl2 v19.2d, v16.4s" line
  s" fcvtl  v20.2d, v17.2s" line
  s" fcvtl2 v21.2d, v17.4s" line
  s" stp q18, q19, [x1], #32" line
  s" stp q20, q21, [x1], #32" line
  s" sub x2, x2, #8" line
  s" cmp x2, #8" line
  s" b.hs Lcv_8" line
  s" Lcv_tail:" line
  s" cbz x2, Lcv_done" line
  s" Lcv_1:" line
  s" ldr s16, [x0], #4" line
  s" fcvt d16, s16" line
  s" str d16, [x1], #8" line
  s" subs x2, x2, #1" line
  s" b.ne Lcv_1" line
  s" Lcv_done:" line
  s" ret" line ;

\ ===========================================================================
\ 2. Variant G2: gemm_f64x (W, X_f64, Y, B, M, K, ldy) -- M-outer NR=4, 1 pass over W
\ Exact 4-acc binary64 tree matching gemm_{bf16,f16}_f32_forth_neon.
\ Registers: x19=W, x20=X_f64, x21=Y, x22=B, x23=M_even, x17=M_odd,
\            x24=K, x25=x_f64_stride(K*8), x26=y_stride(ldy*4), x16=odd_flag
\ ===========================================================================
: emit-gemm-f64x ( bf16? sym$ pa pu -- )
  { bf16? sa su pa pu }
  s" .p2align 4" line
  s" .globl " type sa su line
  sa su type s" :" line
  s" cbz x3, " type pa pu type s" _ret" line
  s" cbz x4, " type pa pu type s" _ret" line
  s" cbz x5, " type pa pu type s" _zero" line

  emit-save-frame-gemm
  s" mov x19, x0" line
  s" mov x20, x1" line
  s" mov x21, x2" line
  s" mov x22, x3" line
  s" bic x23, x4, #1" line
  s" and x17, x4, #1" line
  s" mov x24, x5" line
  s" lsl x25, x5, #3" line   \ x_f64 stride = K * 8
  s" lsl x26, x6, #2" line   \ y_stride = ldy * 4
  s" lsl x27, x5, #1" line   \ w_stride = K * 2
  s" mov x16, #0" line
  s" cbz x23, " type pa pu type s" _check_odd" line

  pa pu type s" _row:" line
  s" mov x0, x19" line
  s" add x19, x19, x27" line
  s" mov x10, x21" line
  s" add x21, x21, #4" line
  s" mov x9, x20" line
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
  s" mov x6, x0" line
  s" mov x8, x24" line
  s" movi v0.2d,  #0" line  s" movi v1.2d,  #0" line  s" movi v2.2d,  #0" line  s" movi v3.2d,  #0" line
  s" movi v4.2d,  #0" line  s" movi v5.2d,  #0" line  s" movi v6.2d,  #0" line  s" movi v7.2d,  #0" line
  s" movi v8.2d,  #0" line  s" movi v9.2d,  #0" line  s" movi v10.2d, #0" line  s" movi v11.2d, #0" line
  s" movi v12.2d, #0" line  s" movi v13.2d, #0" line  s" movi v14.2d, #0" line  s" movi v15.2d, #0" line
  s" cmp x8, #16" line
  s" b.lo " type pa pu type s" _b4_lt16" line
  pa pu type s" _b4_k16:" line
  s" ldnp q20, q21, [x6]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  bf16? s" v21" s" v26" s" v27" s" v28" s" v29" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0"  s" v1"  s" v2"  s" v3"  emit-fma-tok8-f64
  s" x13" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v4"  s" v5"  s" v6"  s" v7"  emit-fma-tok8-f64
  s" x14" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v8"  s" v9"  s" v10" s" v11" emit-fma-tok8-f64
  s" x15" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v12" s" v13" s" v14" s" v15" emit-fma-tok8-f64
  s" x12" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v0"  s" v1"  s" v2"  s" v3"  emit-fma-tok8-f64
  s" x13" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v4"  s" v5"  s" v6"  s" v7"  emit-fma-tok8-f64
  s" x14" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v8"  s" v9"  s" v10" s" v11" emit-fma-tok8-f64
  s" x15" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v12" s" v13" s" v14" s" v15" emit-fma-tok8-f64
  s" add x6,  x6,  #32" line
  s" add x12, x12, #128" line
  s" add x13, x13, #128" line
  s" add x14, x14, #128" line
  s" add x15, x15, #128" line
  s" sub x8,  x8,  #16" line
  s" cmp x8,  #16" line
  s" b.hs " type pa pu type s" _b4_k16" line

  pa pu type s" _b4_lt16:" line
  s" cbnz x16, " type pa pu type s" _b4_odd8" line
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b4_red" line
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0"  s" v1"  s" v2"  s" v3"  emit-fma-tok8-f64
  s" x13" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v4"  s" v5"  s" v6"  s" v7"  emit-fma-tok8-f64
  s" x14" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v8"  s" v9"  s" v10" s" v11" emit-fma-tok8-f64
  s" x15" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v12" s" v13" s" v14" s" v15" emit-fma-tok8-f64
  s" add x6,  x6,  #16" line
  s" add x12, x12, #64" line
  s" add x13, x13, #64" line
  s" add x14, x14, #64" line
  s" add x15, x15, #64" line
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
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0"  s" v0"  s" v0"  s" v0"  emit-fma-tok8-f64
  s" x13" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v4"  s" v4"  s" v4"  s" v4"  emit-fma-tok8-f64
  s" x14" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v8"  s" v8"  s" v8"  s" v8"  emit-fma-tok8-f64
  s" x15" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v12" s" v12" s" v12" s" v12" emit-fma-tok8-f64
  s" add x6,  x6,  #16" line
  s" add x12, x12, #64" line
  s" add x13, x13, #64" line
  s" add x14, x14, #64" line
  s" add x15, x15, #64" line
  s" sub x8,  x8,  #8" line

  pa pu type s" _b4_hadd:" line
  s" faddp d0,  v0.2d" line
  s" faddp d4,  v4.2d" line
  s" faddp d8,  v8.2d" line
  s" faddp d12, v12.2d" line
  s" cbz x8, " type pa pu type s" _b4_st" line
  pa pu type s" _b4_k1:" line
  bf16? emit-load-w1-d26
  s" ldr d18, [x12], #8" line  s" fmadd d0,  d26, d18, d0" line
  s" ldr d19, [x13], #8" line  s" fmadd d4,  d26, d19, d4" line
  s" ldr d20, [x14], #8" line  s" fmadd d8,  d26, d20, d8" line
  s" ldr d21, [x15], #8" line  s" fmadd d12, d26, d21, d12" line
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
  s" mov x6, x0" line
  s" mov x8, x24" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  s" movi v4.2d, #0" line  s" movi v5.2d, #0" line  s" movi v6.2d, #0" line  s" movi v7.2d, #0" line
  s" cmp x8, #16" line
  s" b.lo " type pa pu type s" _b2_lt16" line
  pa pu type s" _b2_k16:" line
  s" ldnp q20, q21, [x6]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  bf16? s" v21" s" v26" s" v27" s" v28" s" v29" emit-widen8-w
  s" x12" s" 0"  s" 32" s" v22" s" v23" s" v24" s" v25" s" v0" s" v1" s" v2" s" v3" emit-fma-tok8-f64
  s" x13" s" 0"  s" 32" s" v22" s" v23" s" v24" s" v25" s" v4" s" v5" s" v6" s" v7" emit-fma-tok8-f64
  s" x12" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v0" s" v1" s" v2" s" v3" emit-fma-tok8-f64
  s" x13" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v4" s" v5" s" v6" s" v7" emit-fma-tok8-f64
  s" add x6,  x6,  #32" line
  s" add x12, x12, #128" line
  s" add x13, x13, #128" line
  s" sub x8,  x8,  #16" line
  s" cmp x8,  #16" line
  s" b.hs " type pa pu type s" _b2_k16" line
  pa pu type s" _b2_lt16:" line
  s" cbnz x16, " type pa pu type s" _b2_odd8" line
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b2_red" line
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0" s" v1" s" v2" s" v3" emit-fma-tok8-f64
  s" x13" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v4" s" v5" s" v6" s" v7" emit-fma-tok8-f64
  s" add x6,  x6,  #16" line
  s" add x12, x12, #64" line
  s" add x13, x13, #64" line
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
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0" s" v0" s" v0" s" v0" emit-fma-tok8-f64
  s" x13" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v4" s" v4" s" v4" s" v4" emit-fma-tok8-f64
  s" add x6,  x6,  #16" line
  s" add x12, x12, #64" line
  s" add x13, x13, #64" line
  s" sub x8,  x8,  #8" line
  pa pu type s" _b2_hadd:" line
  s" faddp d0, v0.2d" line
  s" faddp d4, v4.2d" line
  s" cbz x8, " type pa pu type s" _b2_st" line
  pa pu type s" _b2_k1:" line
  bf16? emit-load-w1-d26
  s" ldr d18, [x12], #8" line  s" fmadd d0, d26, d18, d0" line
  s" ldr d19, [x13], #8" line  s" fmadd d4, d26, d19, d4" line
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
  s" mov x6, x0" line
  s" mov x8, x24" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  s" cmp x8, #16" line
  s" b.lo " type pa pu type s" _b1_lt16" line
  pa pu type s" _b1_k16:" line
  s" ldnp q20, q21, [x6]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  bf16? s" v21" s" v26" s" v27" s" v28" s" v29" emit-widen8-w
  s" x12" s" 0"  s" 32" s" v22" s" v23" s" v24" s" v25" s" v0" s" v1" s" v2" s" v3" emit-fma-tok8-f64
  s" x12" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v0" s" v1" s" v2" s" v3" emit-fma-tok8-f64
  s" add x6,  x6,  #32" line
  s" add x12, x12, #128" line
  s" sub x8,  x8,  #16" line
  s" cmp x8,  #16" line
  s" b.hs " type pa pu type s" _b1_k16" line
  pa pu type s" _b1_lt16:" line
  s" cbnz x16, " type pa pu type s" _b1_odd8" line
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b1_red" line
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0" s" v1" s" v2" s" v3" emit-fma-tok8-f64
  s" add x6,  x6,  #16" line
  s" add x12, x12, #64" line
  s" sub x8,  x8,  #8" line
  pa pu type s" _b1_red:" line
  s" v0" s" v1" s" v2" s" v3" emit-f64-tree4
  s" b " type pa pu type s" _b1_hadd" line
  pa pu type s" _b1_odd8:" line
  s" v0" s" v1" s" v2" s" v3" emit-f64-tree4
  s" cmp x8, #8" line
  s" b.lo " type pa pu type s" _b1_hadd" line
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0" s" v0" s" v0" s" v0" emit-fma-tok8-f64
  s" add x6,  x6,  #16" line
  s" add x12, x12, #64" line
  s" sub x8,  x8,  #8" line
  pa pu type s" _b1_hadd:" line
  s" faddp d0, v0.2d" line
  s" cbz x8, " type pa pu type s" _b1_st" line
  pa pu type s" _b1_k1:" line
  bf16? emit-load-w1-d26
  s" ldr d18, [x12], #8" line  s" fmadd d0, d26, d18, d0" line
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
  emit-restore-frame-gemm
  pa pu type s" _ret:" line
  s" ret" line
  pa pu type s" _zero:" line
  pa pu emit-zero-y ;

\ ===========================================================================
\ 3. Variant G1: gemm_b4_pw (W, X_f32, Y, B, M, K, ldy)
\ Drop-in ABI! When K <= 5120, loops b4 outer -> pre-widens 4 tokens onto stack
\ (<= 160 KiB, probed per 16 KiB page), then loops M inner via _gemm_f64x!
\ For K > 5120, falls back to incumbent _gemm_{bf16,f16}_f32_forth_neon?
\ Better: standalone b2/b1 or inline fallback without external symbol dependency!
\ Actually, let's do K <= 5120 b4-outer calling `bl _r002_{bf16,f16}_gemm_f64x`?
\ Wait: calling `bl` with B=4 (or B=2, B=1) on the stack-widened X_f64 means ZERO
\ duplicated inner-loop code!! Let's check:
\   X_f64 on stack has stride K*8 bytes (contiguous 4*K*8), Y pointer advances
\   by b_step * y_stride (4 * ldy * 4 bytes)!
\   And for K > 5120, we can pre-widen 1 token at a time (if K <= 16384 -> 128 KiB)
\   with B=1!
\ ===========================================================================
: emit-gemm-b4-pw-wrapper ( sym$ f64x-sym$ pa pu -- )
  { sa su fsa fsu pa pu }
  s" .p2align 4" line
  s" .globl " type sa su line
  sa su type s" :" line
  s" cbz x3, " type pa pu type s" _ret" line
  s" cbz x4, " type pa pu type s" _ret" line
  s" cbz x5, " type pa pu type s" _zero" line

  emit-save-frame-gemm
  s" mov x19, x0" line  \ W
  s" mov x20, x1" line  \ X_f32
  s" mov x21, x2" line  \ Y
  s" mov x22, x3" line  \ B
  s" mov x23, x4" line  \ M
  s" mov x24, x5" line  \ K
  s" mov x25, x6" line  \ ldy
  s" lsl x26, x5, #2" line  \ x_f32_stride = K * 4
  s" lsl x27, x6, #2" line  \ y_stride = ldy * 4
  s" mov x28, sp" line      \ saved sp

  \ Check K <= 5120 (max 4*K*8 = 163840 B <= 10 pages) vs K <= 16384 (B=1 chunk)
  s" mov x10, #5120" line
  s" cmp x24, x10" line
  s" b.hi " type pa pu type s" _kbig" line

  \ Probe stack for min(B, 4) * K * 8 bytes, rounded up to 16 KiB
  s" mov x9, #4" line
  s" cmp x22, #4" line
  s" csel x9, x22, x9, lo" line   \ chunks = min(B, 4)
  s" mul x9, x9, x24" line
  s" lsl x9, x9, #3" line         \ bytes = chunks * K * 8
  s" mov x10, #16383" line
  s" add x9, x9, x10" line
  s" and x9, x9, #-16384" line
  pa pu type s" _probe:" line
  s" sub sp, sp, #16384" line
  s" str xzr, [sp]" line
  s" subs x9, x9, #16384" line
  s" b.gt " type pa pu type s" _probe" line

  \ Loop over B in steps of min(B, 4)
  pa pu type s" _bloop:" line
  s" mov x9, #4" line
  s" cmp x22, #4" line
  s" csel x9, x22, x9, lo" line   \ b_cur = min(B_rem, 4)
  s" mul x11, x9, x24" line       \ total floats to convert = b_cur * K
  s" mov x10, x20" line           \ src = X_f32 cur
  s" mov x12, sp" line            \ dst = stack X_f64
  \ Save x9 (b_cur) across convert in x13? emit-pw-vec only touches x10, x11, x12!
  pa pu emit-pw-vec
  \ Call f64x(W=x19, X_f64=sp, Y=x21, B=x9, M=x23, K=x24, ldy=x25)
  s" mov x0, x19" line
  s" mov x1, sp" line
  s" mov x2, x21" line
  s" mov x3, x9" line
  s" mov x4, x23" line
  s" mov x5, x24" line
  s" mov x6, x25" line
  \ Note: save x9 in x14? No, x0..x15 are caller-saved so callee clobbers x9!
  \ Advance x20, x21, x22 BEFORE bl!
  s" madd x20, x9, x26, x20" line \ X += b_cur * K * 4
  s" madd x21, x9, x27, x21" line \ Y += b_cur * ldy * 4
  s" sub  x22, x22, x9" line      \ B -= b_cur
  s" bl " type fsa fsu line
  s" cbnz x22, " type pa pu type s" _bloop" line
  s" mov sp, x28" line
  emit-restore-frame-gemm

  \ K > 5120 path: 1 token at a time up to K <= 16384 (128 KiB stack)
  pa pu type s" _kbig:" line
  s" cmp x24, #16384" line
  s" b.hi " type pa pu type s" _ret_restore" line \ safety guard; real models max K=17408 (Q8_0 only)
  s" lsl x9, x24, #3" line
  s" mov x10, #16383" line
  s" add x9, x9, x10" line
  s" and x9, x9, #-16384" line
  pa pu type s" _probe1:" line
  s" sub sp, sp, #16384" line
  s" str xzr, [sp]" line
  s" subs x9, x9, #16384" line
  s" b.gt " type pa pu type s" _probe1" line
  pa pu type s" _b1loop:" line
  s" mov x10, x20" line
  s" mov x11, x24" line
  s" mov x12, sp" line
  pa pu type s" _kb_pw:" line
  s" ldp q16, q17, [x10], #32" line
  s" fcvtl  v18.2d, v16.2s" line
  s" fcvtl2 v19.2d, v16.4s" line
  s" fcvtl  v20.2d, v17.2s" line
  s" fcvtl2 v21.2d, v17.4s" line
  s" stp q18, q19, [x12], #32" line
  s" stp q20, q21, [x12], #32" line
  s" sub x11, x11, #8" line
  s" cmp x11, #8" line
  s" b.hs " type pa pu type s" _kb_pw" line
  s" cbz x11, " type pa pu type s" _kb_call" line
  pa pu type s" _kb_pw1:" line
  s" ldr s16, [x10], #4" line  s" fcvt d16, s16" line  s" str d16, [x12], #8" line
  s" subs x11, x11, #1" line   s" b.ne " type pa pu type s" _kb_pw1" line
  pa pu type s" _kb_call:" line
  s" mov x0, x19" line
  s" mov x1, sp" line
  s" mov x2, x21" line
  s" mov x3, #1" line
  s" mov x4, x23" line
  s" mov x5, x24" line
  s" mov x6, x25" line
  s" add x20, x20, x26" line
  s" add x21, x21, x27" line
  s" sub x22, x22, #1" line
  s" bl " type fsa fsu line
  s" cbnz x22, " type pa pu type s" _b1loop" line
  s" mov sp, x28" line
  pa pu type s" _ret_restore:" line
  emit-restore-frame-gemm

  pa pu type s" _ret:" line
  s" ret" line
  pa pu type s" _zero:" line
  pa pu emit-zero-y ;

\ ===========================================================================
\ 4. Variant G3: gemm_l1tile (W, X_f32, Y, B, M, K, ldy)
\ L1D-tiled (M_STRIP=32, K_TILE=1024) for B >= 4 and K > 1024:
\   X_f64 tile = 4*1024*8 = 32 KiB, acc_buf = 32*256 = 8 KiB (40 KiB < 128 KiB L1D).
\ Falls back to gemm_b4_pw for K <= 1024 or trailing B % 4 < 4.
\ Exact 4-acc binary64 tree (0-byte diff vs gemm.raw).
\ ===========================================================================
: emit-accbuf-load ( reg$ -- )
  { ra ru }
  s" ldp q0,  q1,  [" type ra ru type s" , #0]" line
  s" ldp q2,  q3,  [" type ra ru type s" , #32]" line
  s" ldp q4,  q5,  [" type ra ru type s" , #64]" line
  s" ldp q6,  q7,  [" type ra ru type s" , #96]" line
  s" ldp q8,  q9,  [" type ra ru type s" , #128]" line
  s" ldp q10, q11, [" type ra ru type s" , #160]" line
  s" ldp q12, q13, [" type ra ru type s" , #192]" line
  s" ldp q14, q15, [" type ra ru type s" , #224]" line ;

: emit-accbuf-store ( reg$ -- )
  { ra ru }
  s" stp q0,  q1,  [" type ra ru type s" , #0]" line
  s" stp q2,  q3,  [" type ra ru type s" , #32]" line
  s" stp q4,  q5,  [" type ra ru type s" , #64]" line
  s" stp q6,  q7,  [" type ra ru type s" , #96]" line
  s" stp q8,  q9,  [" type ra ru type s" , #128]" line
  s" stp q10, q11, [" type ra ru type s" , #160]" line
  s" stp q12, q13, [" type ra ru type s" , #192]" line
  s" stp q14, q15, [" type ra ru type s" , #224]" line ;

: emit-gemm-l1tile ( bf16? sym$ b4pw-sym$ pa pu -- )
  { bf16? sa su bsa bsu pa pu }
  s" .p2align 4" line
  s" .globl " type sa su line
  sa su type s" :" line
  s" cbz x3, " type pa pu type s" _ret" line
  s" cbz x4, " type pa pu type s" _ret" line
  s" cbz x5, " type pa pu type s" _zero" line
  s" cmp x3, #4" line
  s" b.lo " type bsa bsu line
  s" cmp x5, #1024" line
  s" b.ls " type bsa bsu line

  emit-save-frame-gemm
  s" mov x28, sp" line
  s" sub sp, sp, #16384" line  s" str xzr, [sp]" line
  s" sub sp, sp, #16384" line  s" str xzr, [sp]" line
  s" sub sp, sp, #16384" line  s" str xzr, [sp]" line
  \ x27 = acc_buf (sp + 32768), [x27 + #8192..] = outer state slots
  s" add x27, sp, #8, lsl #12" line
  s" str x28, [x27, #8192]" line   \ saved_sp
  s" str x0,  [x27, #8200]" line   \ W_orig
  s" str x1,  [x27, #8208]" line   \ X_orig
  s" str x2,  [x27, #8216]" line   \ Y_orig
  s" str x3,  [x27, #8224]" line   \ B_rem
  s" str x4,  [x27, #8232]" line   \ M_orig
  s" str x5,  [x27, #8240]" line   \ K_orig
  s" str x6,  [x27, #8248]" line   \ ldy_orig

  s" mov x19, x0" line  \ W_strip_base (starts at W_orig, stays constant across B groups -> reload)
  s" mov x20, x1" line  \ X_b_base
  s" mov x21, x2" line  \ Y_b_base
  s" mov x22, x3" line  \ B_rem
  s" mov x24, x5" line  \ K_total
  s" lsl x25, x5, #2" line  \ X_tok_stride = K * 4
  s" lsl x26, x6, #2" line  \ Y_tok_stride = ldy * 4

  \ --- Outer B=4 group loop ---
  pa pu type s" _bloop:" line
  s" ldr x19, [x27, #8200]" line  \ W_strip = W_orig
  s" ldr x23, [x27, #8232]" line  \ M_rem = M_orig
  s" mov x28, x21" line           \ Y_strip = Y_b_base (reuse x28 as Y_strip; saved_sp is at [x27,#8192])

  \ --- M_STRIP = 32 rows loop ---
  pa pu type s" _mstrip:" line
  s" mov x9, #32" line
  s" cmp x23, #32" line
  s" csel x9, x23, x9, lo" line   \ m_cnt = min(M_rem, 32)
  s" str x9,  [x27, #8256]" line  \ save m_cnt
  s" mov x0, #0" line             \ k_off = 0 (elements)

  \ --- K_TILE = 1024 elements loop ---
  pa pu type s" _ktile:" line
  s" sub x1, x24, x0" line        \ k_rem_total = K_total - k_off
  s" mov x8, #1024" line
  s" cmp x1, #1024" line
  s" csel x8, x1, x8, lo" line    \ k_len = min(k_rem_total, 1024)
  s" sub x2, x1, x8" line         \ k_rem_after = k_rem_total - k_len (0 => final tile!)
  s" str x0, [x27, #8264]" line   \ save k_off
  s" str x2, [x27, #8272]" line   \ save k_rem_after

  \ Pre-widen 4 tokens x k_len floats at X_b_base + tok*K*4 + k_off*4 into sp (stride 8192 B = 1024*8)
  s" lsl x10, x0, #2" line
  s" add x10, x20, x10" line      \ src tok 0
  s" mov x12, sp" line            \ dst = sp
  s" mov x13, #4" line            \ 4 tokens
  pa pu type s" _pwtok:" line
  s" mov x14, x10" line           \ cur src
  s" mov x15, x12" line           \ cur dst
  s" mov x11, x8" line            \ count = k_len
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _pwt" line
  pa pu type s" _pw8:" line
  s" ldp q16, q17, [x14], #32" line
  s" fcvtl  v18.2d, v16.2s" line
  s" fcvtl2 v19.2d, v16.4s" line
  s" fcvtl  v20.2d, v17.2s" line
  s" fcvtl2 v21.2d, v17.4s" line
  s" stp q18, q19, [x15], #32" line
  s" stp q20, q21, [x15], #32" line
  s" sub x11, x11, #8" line
  s" cmp x11, #8" line
  s" b.hs " type pa pu type s" _pw8" line
  pa pu type s" _pwt:" line
  s" cbz x11, " type pa pu type s" _pwnext" line
  pa pu type s" _pw1:" line
  s" ldr s16, [x14], #4" line
  s" fcvt d16, s16" line
  s" str d16, [x15], #8" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _pw1" line
  pa pu type s" _pwnext:" line
  s" add x10, x10, x25" line      \ next token src (+ K*4)
  s" add x12, x12, #2, lsl #12" line  \ next token dst (+ 8192 B = 1024*8)
  s" subs x13, x13, #1" line
  s" b.ne " type pa pu type s" _pwtok" line

  \ Row loop inside M_STRIP for this K_TILE
  s" ldr x9,  [x27, #8256]" line  \ r_rem = m_cnt
  s" ldr x0,  [x27, #8264]" line  \ k_off
  s" add x6,  x19, x0, lsl #1" line \ w_row = W_strip + k_off * 2
  s" mov x7,  x27" line           \ acc_ptr = acc_buf
  s" mov x10, x28" line           \ y_ptr = Y_strip
  s" mov x11, x23" line           \ m_global_rem = M_rem (for trailing odd row check)
  s" ldr x3,  [x27, #8232]" line  \ M_orig
  s" and x3,  x3, #1" line        \ M_orig_odd? (0 or 1)

  pa pu type s" _rloop:" line
  s" mov x4, x6" line             \ w_cur = w_row
  s" add x6, x6, x24, lsl #1" line \ next w_row (+ K*2)
  s" mov x12, sp" line            \ X0_f64
  s" add x13, x12, #2, lsl #12" line \ X1_f64 (+8192)
  s" add x14, x13, #2, lsl #12" line \ X2_f64 (+8192)
  s" add x15, x14, #2, lsl #12" line \ X3_f64 (+8192)

  \ If k_off == 0 -> zero accs; else load from [x7]
  s" cbnz x0, " type pa pu type s" _load_acc" line
  s" movi v0.2d,  #0" line  s" movi v1.2d,  #0" line  s" movi v2.2d,  #0" line  s" movi v3.2d,  #0" line
  s" movi v4.2d,  #0" line  s" movi v5.2d,  #0" line  s" movi v6.2d,  #0" line  s" movi v7.2d,  #0" line
  s" movi v8.2d,  #0" line  s" movi v9.2d,  #0" line  s" movi v10.2d, #0" line  s" movi v11.2d, #0" line
  s" movi v12.2d, #0" line  s" movi v13.2d, #0" line  s" movi v14.2d, #0" line  s" movi v15.2d, #0" line
  s" b " type pa pu type s" _acc_ready" line
  pa pu type s" _load_acc:" line
  s" x7" emit-accbuf-load
  pa pu type s" _acc_ready:" line

  s" mov x5, x8" line             \ k_cur = k_len
  s" cmp x5, #16" line
  s" b.lo " type pa pu type s" _lt16" line
  pa pu type s" _k16:" line
  s" ldnp q20, q21, [x4]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  bf16? s" v21" s" v26" s" v27" s" v28" s" v29" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0"  s" v1"  s" v2"  s" v3"  emit-fma-tok8-f64
  s" x13" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v4"  s" v5"  s" v6"  s" v7"  emit-fma-tok8-f64
  s" x14" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v8"  s" v9"  s" v10" s" v11" emit-fma-tok8-f64
  s" x15" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v12" s" v13" s" v14" s" v15" emit-fma-tok8-f64
  s" x12" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v0"  s" v1"  s" v2"  s" v3"  emit-fma-tok8-f64
  s" x13" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v4"  s" v5"  s" v6"  s" v7"  emit-fma-tok8-f64
  s" x14" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v8"  s" v9"  s" v10" s" v11" emit-fma-tok8-f64
  s" x15" s" 64" s" 96" s" v26" s" v27" s" v28" s" v29" s" v12" s" v13" s" v14" s" v15" emit-fma-tok8-f64
  s" add x4,  x4,  #32" line
  s" add x12, x12, #128" line
  s" add x13, x13, #128" line
  s" add x14, x14, #128" line
  s" add x15, x15, #128" line
  s" sub x5,  x5,  #16" line
  s" cmp x5,  #16" line
  s" b.hs " type pa pu type s" _k16" line

  pa pu type s" _lt16:" line
  \ If k_rem_after != 0, save accs to [x7] and go to next row
  s" cbnz x2, " type pa pu type s" _save_acc" line

  \ Final tile: check if last odd row (m_global_rem == 1 && M_orig_odd == 1)
  s" cmp x11, #1" line
  s" cset x16, eq" line
  s" and x16, x16, x3" line
  s" cbnz x16, " type pa pu type s" _odd8" line
  s" cmp x5, #8" line
  s" b.lo " type pa pu type s" _red" line
  s" ldur q20, [x4, #0]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0"  s" v1"  s" v2"  s" v3"  emit-fma-tok8-f64
  s" x13" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v4"  s" v5"  s" v6"  s" v7"  emit-fma-tok8-f64
  s" x14" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v8"  s" v9"  s" v10" s" v11" emit-fma-tok8-f64
  s" x15" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v12" s" v13" s" v14" s" v15" emit-fma-tok8-f64
  s" add x4,  x4,  #16" line
  s" add x12, x12, #64" line
  s" add x13, x13, #64" line
  s" add x14, x14, #64" line
  s" add x15, x15, #64" line
  s" sub x5,  x5,  #8" line
  pa pu type s" _red:" line
  s" v0"  s" v1"  s" v2"  s" v3"  emit-f64-tree4
  s" v4"  s" v5"  s" v6"  s" v7"  emit-f64-tree4
  s" v8"  s" v9"  s" v10" s" v11" emit-f64-tree4
  s" v12" s" v13" s" v14" s" v15" emit-f64-tree4
  s" b " type pa pu type s" _hadd" line

  pa pu type s" _odd8:" line
  s" v0"  s" v1"  s" v2"  s" v3"  emit-f64-tree4
  s" v4"  s" v5"  s" v6"  s" v7"  emit-f64-tree4
  s" v8"  s" v9"  s" v10" s" v11" emit-f64-tree4
  s" v12" s" v13" s" v14" s" v15" emit-f64-tree4
  s" cmp x5, #8" line
  s" b.lo " type pa pu type s" _hadd" line
  s" ldur q20, [x4, #0]" line
  bf16? s" v20" s" v22" s" v23" s" v24" s" v25" emit-widen8-w
  s" x12" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v0"  s" v0"  s" v0"  s" v0"  emit-fma-tok8-f64
  s" x13" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v4"  s" v4"  s" v4"  s" v4"  emit-fma-tok8-f64
  s" x14" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v8"  s" v8"  s" v8"  s" v8"  emit-fma-tok8-f64
  s" x15" s" 0" s" 32" s" v22" s" v23" s" v24" s" v25" s" v12" s" v12" s" v12" s" v12" emit-fma-tok8-f64
  s" add x4,  x4,  #16" line
  s" add x12, x12, #64" line
  s" add x13, x13, #64" line
  s" add x14, x14, #64" line
  s" add x15, x15, #64" line
  s" sub x5,  x5,  #8" line

  pa pu type s" _hadd:" line
  s" faddp d0,  v0.2d" line
  s" faddp d4,  v4.2d" line
  s" faddp d8,  v8.2d" line
  s" faddp d12, v12.2d" line
  s" cbz x5, " type pa pu type s" _st" line
  pa pu type s" _k1:" line
  bf16? if
    s" ldrh w16, [x4], #2" line  s" lsl w16, w16, #16" line  s" fmov s26, w16" line  s" fcvt d26, s26" line
  else
    s" ldr h26, [x4], #2" line  s" fcvt s26, h26" line  s" fcvt d26, s26" line
  then
  s" ldr d18, [x12], #8" line  s" fmadd d0,  d26, d18, d0" line
  s" ldr d19, [x13], #8" line  s" fmadd d4,  d26, d19, d4" line
  s" ldr d20, [x14], #8" line  s" fmadd d8,  d26, d20, d8" line
  s" ldr d21, [x15], #8" line  s" fmadd d12, d26, d21, d12" line
  s" subs x5, x5, #1" line
  s" b.ne " type pa pu type s" _k1" line
  pa pu type s" _st:" line
  s" mov x16, x10" line
  s" fcvt s0,  d0" line   s" str s0,  [x16]" line  s" add x16, x16, x26" line
  s" fcvt s4,  d4" line   s" str s4,  [x16]" line  s" add x16, x16, x26" line
  s" fcvt s8,  d8" line   s" str s8,  [x16]" line  s" add x16, x16, x26" line
  s" fcvt s12, d12" line  s" str s12, [x16]" line
  s" add x10, x10, #4" line
  s" b " type pa pu type s" _rnext" line

  pa pu type s" _save_acc:" line
  s" x7" emit-accbuf-store

  pa pu type s" _rnext:" line
  s" add x7, x7, #256" line
  s" sub x11, x11, #1" line
  s" subs x9, x9, #1" line
  s" b.ne " type pa pu type s" _rloop" line

  \ Next K_TILE if k_rem_after > 0
  s" cbz x2, " type pa pu type s" _mnext" line
  s" add x0, x0, x8" line         \ k_off += k_len
  s" b " type pa pu type s" _ktile" line

  pa pu type s" _mnext:" line
  s" ldr x9, [x27, #8256]" line   \ m_cnt
  s" sub x23, x23, x9" line       \ M_rem -= m_cnt
  s" add x28, x28, x9, lsl #2" line \ Y_strip += m_cnt * 4
  s" mul x10, x9, x24" line       \ m_cnt * K
  s" add x19, x19, x10, lsl #1" line \ W_strip += m_cnt * K * 2
  s" cbnz x23, " type pa pu type s" _mstrip" line

  \ Next B=4 group
  s" add x20, x20, x25, lsl #2" line  \ X_b_base += 4 * K * 4
  s" add x21, x21, x26, lsl #2" line  \ Y_b_base += 4 * ldy * 4
  s" sub x22, x22, #4" line
  s" cmp x22, #4" line
  s" b.hs " type pa pu type s" _bloop" line

  \ If B_rem > 0 (1..3), tail-call b4_pw wrapper after restoring stack & frame!
  s" cbz x22, " type pa pu type s" _done" line
  s" ldr x0, [x27, #8200]" line   \ W_orig
  s" mov x1, x20" line            \ X_b_base
  s" mov x2, x21" line            \ Y_b_base
  s" mov x3, x22" line            \ B_rem
  s" ldr x4, [x27, #8232]" line   \ M_orig
  s" mov x5, x24" line            \ K_orig
  s" ldr x6, [x27, #8248]" line   \ ldy_orig
  s" ldr x28, [x27, #8192]" line
  s" mov sp, x28" line
  \ Restore frame manually and branch to b4pw
  s" ldp x29, x30, [sp, #144]" line
  s" ldp x19, x20, [sp, #0]" line
  s" ldp x21, x22, [sp, #16]" line
  s" ldp x23, x24, [sp, #32]" line
  s" ldp x25, x26, [sp, #48]" line
  s" ldp x27, x28, [sp, #64]" line
  s" ldp d8,  d9,  [sp, #80]" line
  s" ldp d10, d11, [sp, #96]" line
  s" ldp d12, d13, [sp, #112]" line
  s" ldp d14, d15, [sp, #128]" line
  s" add sp, sp, #160" line
  s" b " type bsa bsu line

  pa pu type s" _done:" line
  s" ldr x28, [x27, #8192]" line
  s" mov sp, x28" line
  emit-restore-frame-gemm
  pa pu type s" _ret:" line
  s" ret" line
  pa pu type s" _zero:" line
  pa pu emit-zero-y ;

: emit-all-gemm ( -- )
  s" .text" line
  emit-f32-to-f64
  true  s" _r002_bf16_gemm_f64x" s" Lbgx" emit-gemm-f64x
  false s" _r002_f16_gemm_f64x"  s" Lfgx" emit-gemm-f64x
  s" _r002_bf16_gemm_b4_pw" s" _r002_bf16_gemm_f64x" s" Lbgw" emit-gemm-b4-pw-wrapper
  s" _r002_f16_gemm_b4_pw"  s" _r002_f16_gemm_f64x"  s" Lfgw" emit-gemm-b4-pw-wrapper
  true  s" _r002_bf16_gemm_l1tile" s" _r002_bf16_gemm_b4_pw" s" Lbgl" emit-gemm-l1tile
  false s" _r002_f16_gemm_l1tile"  s" _r002_f16_gemm_b4_pw"  s" Lfgl" emit-gemm-l1tile ;

[defined] R002-GEMM-LIB-ONLY 0= [IF] emit-all-gemm bye [THEN]
