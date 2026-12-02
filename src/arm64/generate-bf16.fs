\ FORTHBrain Experiment 009H — Forth-Authored ARM64 NEON BF16 Numerical Kernels
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Hardware analysis (Apple M3 Max):
\   Baseline ARMv8.0-A AdvSIMD `shll`/`shll2` widen 8 BF16 weights to exact IEEE
\   binary32 (`uint32(u16)<<16`), then widen both weights and FP32 activations to
\   exact IEEE binary64 (`float64x2_t`) and accumulate in `v.2d` NEON FMA registers,
\   rounding once to binary32 (`fcvtn`) at row completion — matching FORTHBrain's
\   portable binary64 BF16 contract even at 27B widths (`K=5120`, `K=10240`).
\   Uses ONLY caller-saved registers: x0-x15, v0-v7, v16-v31. Zero stack spills.
\
\ Exports five Forth-authored native implementations:
\   void  bf16_row_to_f32_forth_neon  (const void *src, float *dst, size_t n)
\   float dot_bf16_f32_forth_neon     (const void *w, const float *x, size_t n)
\   void  gemv_bf16_f32_forth_rowloop (const void *W, const float *x, float *y, size_t M, size_t K)
\   void  gemv_bf16_f32_forth_fused2  (const void *W, const float *x, float *y, size_t M, size_t K)
\   void  gemv_bf16_f32_forth_fused4  (const void *W, const float *x, float *y, size_t M, size_t K)

: line ( c-addr u -- ) type cr ;

: emit-bf16-widen8-fma4 ( wreg$ a0$ a1$ a2$ a3$ -- )
  { wa wu a0a a0u a1a a1u a2a a2u a3a a3u }
  s" shll   v24.4s, " type wa wu type s" .4h, #16" line
  s" shll2  v25.4s, " type wa wu type s" .8h, #16" line
  s" fcvtl  v26.2d, v24.2s" line
  s" fcvtl2 v27.2d, v24.4s" line
  s" fcvtl  v28.2d, v25.2s" line
  s" fcvtl2 v29.2d, v25.4s" line
  s" fmla " type a0a a0u type s" .2d, v26.2d, v18.2d" line
  s" fmla " type a1a a1u type s" .2d, v27.2d, v19.2d" line
  s" fmla " type a2a a2u type s" .2d, v28.2d, v20.2d" line
  s" fmla " type a3a a3u type s" .2d, v29.2d, v21.2d" line ;

: emit-bf16-widen8-fma2 ( wreg$ a0$ a1$ -- )
  { wa wu a0a a0u a1a a1u }
  s" shll   v24.4s, " type wa wu type s" .4h, #16" line
  s" shll2  v25.4s, " type wa wu type s" .8h, #16" line
  s" fcvtl  v26.2d, v24.2s" line
  s" fcvtl2 v27.2d, v24.4s" line
  s" fcvtl  v28.2d, v25.2s" line
  s" fcvtl2 v29.2d, v25.4s" line
  s" fmla " type a0a a0u type s" .2d, v26.2d, v18.2d" line
  s" fmla " type a1a a1u type s" .2d, v27.2d, v19.2d" line
  s" fmla " type a0a a0u type s" .2d, v28.2d, v20.2d" line
  s" fmla " type a1a a1u type s" .2d, v29.2d, v21.2d" line ;

: emit-load-x8-f64 ( xoff0$ xoff1$ -- )
  { x0a x0u x1a x1u }
  s" ldur q16, [x10, #" type x0a x0u type s" ]" line
  s" ldur q17, [x10, #" type x1a x1u type s" ]" line
  s" fcvtl  v18.2d, v16.2s" line
  s" fcvtl2 v19.2d, v16.4s" line
  s" fcvtl  v20.2d, v17.2s" line
  s" fcvtl2 v21.2d, v17.4s" line ;

: emit-bf16-1row-body ( prefix$ -- )
  { pa pu }
  s" movi v0.2d, #0" line
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _lt16" line
  s" movi v1.2d, #0" line
  s" movi v2.2d, #0" line
  s" movi v3.2d, #0" line
  pa pu type s" _k16:" line
  s" 0" s" 16" emit-load-x8-f64
  s" ldur q22, [x6, #0]" line
  s" v22" s" v0" s" v1" s" v2" s" v3" emit-bf16-widen8-fma4
  s" 32" s" 48" emit-load-x8-f64
  s" ldur q22, [x6, #16]" line
  s" v22" s" v0" s" v1" s" v2" s" v3" emit-bf16-widen8-fma4
  s" add x6,  x6,  #32" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _k16" line
  s" fadd v0.2d, v0.2d, v1.2d" line
  s" fadd v2.2d, v2.2d, v3.2d" line
  s" fadd v0.2d, v0.2d, v2.2d" line
  pa pu type s" _lt16:" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _red" line
  s" 0" s" 16" emit-load-x8-f64
  s" ldur q22, [x6, #0]" line
  s" v22" s" v0" s" v0" s" v0" s" v0" emit-bf16-widen8-fma4
  s" add x6,  x6,  #16" line
  s" add x10, x10, #32" line
  s" sub x11, x11, #8" line
  pa pu type s" _red:" line
  s" faddp d0, v0.2d" line
  s" cbz x11, " type pa pu type s" _fin" line
  pa pu type s" _k1:" line
  s" ldrh w12, [x6], #2" line
  s" ldr  s5,  [x10], #4" line
  s" lsl  w12, w12, #16" line
  s" fmov s4,  w12" line
  s" fcvt d4,  s4" line
  s" fcvt d5,  s5" line
  s" fmadd d0, d4, d5, d0" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _k1" line
  pa pu type s" _fin:" line
  s" fcvt s0, d0" line ;

: emit-bf16-1row-loop ( prefix$ -- )
  { pa pu }
  pa pu type s" _row1:" line
  s" mov x6, x0" line
  s" add x0, x0, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  pa pu emit-bf16-1row-body
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _row1" line ;

: emit-bf16-prologue ( sym$ prefix$ -- )
  { sa su pa pu }
  s" .p2align 4" line
  s" .globl " type sa su line
  sa su type s" :" line
  s" cbz x3, " type pa pu type s" _done" line
  s" cbz x4, " type pa pu type s" _zero" line
  s" lsl x5, x4, #1" line ;

: emit-bf16-epilogue ( prefix$ -- )
  { pa pu }
  pa pu type s" _done:" line
  s" ret" line
  pa pu type s" _zero:" line
  s" str wzr, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _zero" line
  s" ret" line ;

: emit-all ( -- )
  s" .text" line

  \ 1. bf16_row_to_f32_forth_neon
  s" .p2align 4" line
  s" .globl _bf16_row_to_f32_forth_neon" line
  s" _bf16_row_to_f32_forth_neon:" line
  s" cbz x2, Ldec_done" line
  s" cmp x2, #16" line
  s" b.lo Ldec_lt16" line
  s" Ldec_16:" line
  s" ldur q0, [x0, #0]" line
  s" ldur q1, [x0, #16]" line
  s" shll  v2.4s, v0.4h, #16" line
  s" shll2 v3.4s, v0.8h, #16" line
  s" shll  v4.4s, v1.4h, #16" line
  s" shll2 v5.4s, v1.8h, #16" line
  s" stur q2, [x1, #0]" line
  s" stur q3, [x1, #16]" line
  s" stur q4, [x1, #32]" line
  s" stur q5, [x1, #48]" line
  s" add x0, x0, #32" line
  s" add x1, x1, #64" line
  s" sub x2, x2, #16" line
  s" cmp x2, #16" line
  s" b.hs Ldec_16" line
  s" Ldec_lt16:" line
  s" cmp x2, #4" line
  s" b.lo Ldec_lt4" line
  s" Ldec_4:" line
  s" ldr d0, [x0], #8" line
  s" shll v2.4s, v0.4h, #16" line
  s" stur q2, [x1]" line
  s" add x1, x1, #16" line
  s" sub x2, x2, #4" line
  s" cmp x2, #4" line
  s" b.hs Ldec_4" line
  s" Ldec_lt4:" line
  s" cbz x2, Ldec_done" line
  s" Ldec_1:" line
  s" ldrh w12, [x0], #2" line
  s" lsl  w12, w12, #16" line
  s" str  w12, [x1], #4" line
  s" subs x2, x2, #1" line
  s" b.ne Ldec_1" line
  s" Ldec_done:" line
  s" ret" line

  \ 2. dot_bf16_f32_forth_neon
  s" .p2align 4" line
  s" .globl _dot_bf16_f32_forth_neon" line
  s" _dot_bf16_f32_forth_neon:" line
  s" movi v0.4s, #0" line
  s" cbz x2, Ldot_done" line
  s" mov x6, x0" line
  s" mov x10, x1" line
  s" mov x11, x2" line
  s" Ldot" emit-bf16-1row-body
  s" Ldot_done:" line
  s" ret" line

  \ 3. gemv_bf16_f32_forth_rowloop
  s" _gemv_bf16_f32_forth_rowloop" s" Lrl" emit-bf16-prologue
  s" Lrl" emit-bf16-1row-loop
  s" Lrl" emit-bf16-epilogue

  \ 4. gemv_bf16_f32_forth_fused2 (IEEE binary64 v0..v3.2d & v4..v7.2d accumulators)
  s" _gemv_bf16_f32_forth_fused2" s" Lf2" emit-bf16-prologue
  s" cmp x3, #2" line
  s" b.lo Lf2_tail" line
  s" Lf2_rows:" line
  s" mov x6, x0" line
  s" add x7, x6, x5" line
  s" add x0, x7, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line
  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  s" movi v4.2d, #0" line  s" movi v5.2d, #0" line
  s" movi v6.2d, #0" line  s" movi v7.2d, #0" line
  s" cmp x11, #16" line
  s" b.lo Lf2_lt16" line
  s" Lf2_k16:" line
  s" 0" s" 16" emit-load-x8-f64
  s" ldur q22, [x6, #0]" line
  s" ldur q23, [x7, #0]" line
  s" v22" s" v0" s" v1" s" v2" s" v3" emit-bf16-widen8-fma4
  s" v23" s" v4" s" v5" s" v6" s" v7" emit-bf16-widen8-fma4
  s" 32" s" 48" emit-load-x8-f64
  s" ldur q22, [x6, #16]" line
  s" ldur q23, [x7, #16]" line
  s" v22" s" v0" s" v1" s" v2" s" v3" emit-bf16-widen8-fma4
  s" v23" s" v4" s" v5" s" v6" s" v7" emit-bf16-widen8-fma4
  s" add x6,  x6,  #32" line
  s" add x7,  x7,  #32" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs Lf2_k16" line
  s" Lf2_lt16:" line
  s" cmp x11, #8" line
  s" b.lo Lf2_red" line
  s" 0" s" 16" emit-load-x8-f64
  s" ldur q22, [x6, #0]" line
  s" ldur q23, [x7, #0]" line
  s" v22" s" v0" s" v1" s" v2" s" v3" emit-bf16-widen8-fma4
  s" v23" s" v4" s" v5" s" v6" s" v7" emit-bf16-widen8-fma4
  s" add x6,  x6,  #16" line
  s" add x7,  x7,  #16" line
  s" add x10, x10, #32" line
  s" sub x11, x11, #8" line
  s" Lf2_red:" line
  s" fadd v0.2d, v0.2d, v1.2d" line
  s" fadd v2.2d, v2.2d, v3.2d" line
  s" fadd v0.2d, v0.2d, v2.2d" line
  s" fadd v4.2d, v4.2d, v5.2d" line
  s" fadd v6.2d, v6.2d, v7.2d" line
  s" fadd v4.2d, v4.2d, v6.2d" line
  s" faddp v0.2d, v0.2d, v4.2d" line
  s" cbz x11, Lf2_store" line
  s" Lf2_k1:" line
  s" ldr  s16, [x10], #4" line
  s" fcvt d16, s16" line
  s" ldrh w12, [x6], #2" line
  s" ldrh w13, [x7], #2" line
  s" lsl  w12, w12, #16" line
  s" lsl  w13, w13, #16" line
  s" fmov s20, w12" line
  s" fmov s22, w13" line
  s" ins  v20.s[1], v22.s[0]" line
  s" fcvtl v20.2d, v20.2s" line
  s" fmla  v0.2d, v20.2d, v16.d[0]" line
  s" subs x11, x11, #1" line
  s" b.ne Lf2_k1" line
  s" Lf2_store:" line
  s" fcvtn v0.2s, v0.2d" line
  s" str d0, [x2], #8" line
  s" sub x3, x3, #2" line
  s" cmp x3, #2" line
  s" b.hs Lf2_rows" line
  s" Lf2_tail:" line
  s" cbz x3, Lf2_done" line
  s" Lf2t" emit-bf16-1row-loop
  s" Lf2" emit-bf16-epilogue

  \ 5. gemv_bf16_f32_forth_fused4 (IEEE binary64 (v0,v1)..(v6,v7) accumulators)
  s" _gemv_bf16_f32_forth_fused4" s" Lf4" emit-bf16-prologue
  s" cmp x3, #4" line
  s" b.lo Lf4_tail" line
  s" Lf4_rows:" line
  s" mov x6, x0" line
  s" add x7, x6, x5" line
  s" add x8, x7, x5" line
  s" add x9, x8, x5" line
  s" add x0, x9, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line
  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  s" movi v4.2d, #0" line  s" movi v5.2d, #0" line
  s" movi v6.2d, #0" line  s" movi v7.2d, #0" line
  s" cmp x11, #8" line
  s" b.lo Lf4_red" line
  s" Lf4_k8:" line
  s" 0" s" 16" emit-load-x8-f64
  s" ldur q22, [x6, #0]" line
  s" ldur q23, [x7, #0]" line
  s" ldur q30, [x8, #0]" line
  s" ldur q31, [x9, #0]" line
  s" v22" s" v0" s" v1" emit-bf16-widen8-fma2
  s" v23" s" v2" s" v3" emit-bf16-widen8-fma2
  s" v30" s" v4" s" v5" emit-bf16-widen8-fma2
  s" v31" s" v6" s" v7" emit-bf16-widen8-fma2
  s" add x6,  x6,  #16" line
  s" add x7,  x7,  #16" line
  s" add x8,  x8,  #16" line
  s" add x9,  x9,  #16" line
  s" add x10, x10, #32" line
  s" sub x11, x11, #8" line
  s" cmp x11, #8" line
  s" b.hs Lf4_k8" line
  s" Lf4_red:" line
  s" fadd v0.2d, v0.2d, v1.2d" line
  s" fadd v2.2d, v2.2d, v3.2d" line
  s" fadd v4.2d, v4.2d, v5.2d" line
  s" fadd v6.2d, v6.2d, v7.2d" line
  s" faddp v0.2d, v0.2d, v2.2d" line
  s" faddp v4.2d, v4.2d, v6.2d" line
  s" cbz x11, Lf4_store" line
  s" Lf4_k1:" line
  s" ldr  s16, [x10], #4" line
  s" fcvt d16, s16" line
  s" ldrh w12, [x6], #2" line
  s" ldrh w13, [x7], #2" line
  s" ldrh w14, [x8], #2" line
  s" ldrh w15, [x9], #2" line
  s" lsl  w12, w12, #16" line
  s" lsl  w13, w13, #16" line
  s" lsl  w14, w14, #16" line
  s" lsl  w15, w15, #16" line
  s" fmov s20, w12" line
  s" fmov s21, w13" line
  s" fmov s22, w14" line
  s" fmov s23, w15" line
  s" ins  v20.s[1], v21.s[0]" line
  s" ins  v22.s[1], v23.s[0]" line
  s" fcvtl v20.2d, v20.2s" line
  s" fcvtl v22.2d, v22.2s" line
  s" fmla v0.2d, v20.2d, v16.d[0]" line
  s" fmla v4.2d, v22.2d, v16.d[0]" line
  s" subs x11, x11, #1" line
  s" b.ne Lf4_k1" line
  s" Lf4_store:" line
  s" fcvtn  v0.2s, v0.2d" line
  s" fcvtn2 v0.4s, v4.2d" line
  s" stur q0, [x2]" line
  s" add  x2, x2, #16" line
  s" sub x3, x3, #4" line
  s" cmp x3, #4" line
  s" b.hs Lf4_rows" line
  s" Lf4_tail:" line
  s" cbz x3, Lf4_done" line
  s" Lf4t" emit-bf16-1row-loop
  s" Lf4" emit-bf16-epilogue ;

emit-all bye
