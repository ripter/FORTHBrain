\ FORTHBrain Experiment 009H — Forth-Authored ARM64 NEON BF16 Numerical Kernels
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Hardware analysis (Apple M3 Max):
\   Although Apple M3 Max advertises FEAT_BF16 (bfdot/bfmlalb), those instructions
\   require truncating the FP32 activation vector x to BF16 (7 mantissa bits),
\   introducing ~1e-3 activation truncation error relative to FORTHBrain's
\   portable `dot-bf16-f32` / `gemv-bf16-f32` contract (exact BF16 weight decode
\   multiplied by full-precision FP32 x).
\   Instead, baseline ARMv8.0-A AdvSIMD `shll <Vd>.4s, <Vn>.4h, #16` and
\   `shll2 <Vd>.4s, <Vn>.8h, #16` widen 8 BF16 weights in-register to two exact
\   IEEE binary32 vectors (`uint32(u16) << 16`) in 1 cycle/half and accumulate
\   with full-precision IEEE binary32 `fmla`.
\   Uses ONLY caller-saved registers: x0-x15, v0-v7, v16-v31. Zero stack spills.
\
\ Exports five Forth-authored native implementations:
\   void  bf16_row_to_f32_forth_neon  (const void *src, float *dst, size_t n)
\   float dot_bf16_f32_forth_neon     (const void *w, const float *x, size_t n)
\   void  gemv_bf16_f32_forth_rowloop (const void *W, const float *x, float *y, size_t M, size_t K)
\   void  gemv_bf16_f32_forth_fused2  (const void *W, const float *x, float *y, size_t M, size_t K)
\   void  gemv_bf16_f32_forth_fused4  (const void *W, const float *x, float *y, size_t M, size_t K)

: line ( c-addr u -- ) type cr ;

\ ---------------------------------------------------------------------------
\ Single-row dot body: expects x6=w_ptr (u16*), x10=x_ptr (f32*), x11=K (>0).
\ Accumulates in 4 independent float32x4 vectors (v0..v3 = 16 FP32 lanes),
\ reduces pairwise to s0, and processes any (K mod 16) tail via shll/lsl+fmadd.
\ ---------------------------------------------------------------------------
: emit-bf16-1row-body ( prefix$ -- )
  { pa pu }
  s" movi v0.4s, #0" line
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _lt16" line
  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line
  s" movi v3.4s, #0" line
  pa pu type s" _k16:" line
  s" ldur q4,  [x6, #0]" line
  s" ldur q5,  [x6, #16]" line
  s" ldur q16, [x10, #0]" line
  s" ldur q17, [x10, #16]" line
  s" ldur q18, [x10, #32]" line
  s" ldur q19, [x10, #48]" line
  s" shll  v6.4s,  v4.4h, #16" line
  s" shll2 v7.4s,  v4.8h, #16" line
  s" shll  v20.4s, v5.4h, #16" line
  s" shll2 v21.4s, v5.8h, #16" line
  s" fmla v0.4s, v6.4s,  v16.4s" line
  s" fmla v1.4s, v7.4s,  v17.4s" line
  s" fmla v2.4s, v20.4s, v18.4s" line
  s" fmla v3.4s, v21.4s, v19.4s" line
  s" add x6,  x6,  #32" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _k16" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  pa pu type s" _lt16:" line
  s" cmp x11, #4" line
  s" b.lo " type pa pu type s" _red" line
  pa pu type s" _k4:" line
  s" ldr  d4,  [x6], #8" line
  s" ldur q16, [x10]" line
  s" add  x10, x10, #16" line
  s" shll v4.4s, v4.4h, #16" line
  s" fmla v0.4s, v4.4s, v16.4s" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs " type pa pu type s" _k4" line
  pa pu type s" _red:" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" faddp s0, v0.2s" line
  s" cbz x11, " type pa pu type s" _end" line
  pa pu type s" _k1:" line
  s" ldrh w12, [x6], #2" line
  s" ldr  s5,  [x10], #4" line
  s" lsl  w12, w12, #16" line
  s" fmov s4,  w12" line
  s" fmadd s0, s4, s5, s0" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _k1" line
  pa pu type s" _end:" line ;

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

\ GEMV prologue: x0=W, x1=x, x2=y, x3=M, x4=K -> x5 = K*2 (row_bytes)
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

  \ =========================================================================
  \ 1. bf16_row_to_f32_forth_neon(const void *src, float *dst, size_t n)
  \    x0=src (u16*), x1=dst (f32*), x2=n
  \ =========================================================================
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

  \ =========================================================================
  \ 2. dot_bf16_f32_forth_neon(const void *w, const float *x, size_t n) -> float
  \    x0=w, x1=x, x2=n
  \ =========================================================================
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

  \ =========================================================================
  \ 3. gemv_bf16_f32_forth_rowloop
  \ =========================================================================
  s" _gemv_bf16_f32_forth_rowloop" s" Lrl" emit-bf16-prologue
  s" Lrl" emit-bf16-1row-loop
  s" Lrl" emit-bf16-epilogue

  \ =========================================================================
  \ 4. gemv_bf16_f32_forth_fused2 (2 rows share x loads; 4 accumulators/row)
  \    Row 0 accumulators: v0..v3; Row 1 accumulators: v4..v7
  \ =========================================================================
  s" _gemv_bf16_f32_forth_fused2" s" Lf2" emit-bf16-prologue
  s" cmp x3, #2" line
  s" b.lo Lf2_tail" line
  s" Lf2_rows:" line
  s" mov x6, x0" line
  s" add x7, x6, x5" line
  s" add x0, x7, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.4s, #0" line  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line  s" movi v3.4s, #0" line
  s" movi v4.4s, #0" line  s" movi v5.4s, #0" line
  s" movi v6.4s, #0" line  s" movi v7.4s, #0" line
  s" cmp x11, #16" line
  s" b.lo Lf2_lt16" line
  s" Lf2_k16:" line
  s" ldur q16, [x10, #0]" line
  s" ldur q17, [x10, #16]" line
  s" ldur q18, [x10, #32]" line
  s" ldur q19, [x10, #48]" line
  s" ldur q20, [x6, #0]" line
  s" ldur q21, [x6, #16]" line
  s" ldur q22, [x7, #0]" line
  s" ldur q23, [x7, #16]" line
  s" shll  v24.4s, v20.4h, #16" line
  s" shll2 v25.4s, v20.8h, #16" line
  s" shll  v26.4s, v21.4h, #16" line
  s" shll2 v27.4s, v21.8h, #16" line
  s" shll  v28.4s, v22.4h, #16" line
  s" shll2 v29.4s, v22.8h, #16" line
  s" shll  v30.4s, v23.4h, #16" line
  s" shll2 v31.4s, v23.8h, #16" line
  s" fmla v0.4s, v24.4s, v16.4s" line
  s" fmla v4.4s, v28.4s, v16.4s" line
  s" fmla v1.4s, v25.4s, v17.4s" line
  s" fmla v5.4s, v29.4s, v17.4s" line
  s" fmla v2.4s, v26.4s, v18.4s" line
  s" fmla v6.4s, v30.4s, v18.4s" line
  s" fmla v3.4s, v27.4s, v19.4s" line
  s" fmla v7.4s, v31.4s, v19.4s" line
  s" add x6,  x6,  #32" line
  s" add x7,  x7,  #32" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs Lf2_k16" line
  s" Lf2_lt16:" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" fadd v4.4s, v4.4s, v5.4s" line
  s" fadd v6.4s, v6.4s, v7.4s" line
  s" fadd v4.4s, v4.4s, v6.4s" line
  s" cmp x11, #4" line
  s" b.lo Lf2_red" line
  s" Lf2_k4:" line
  s" ldur q16, [x10]" line
  s" add  x10, x10, #16" line
  s" ldr  d20, [x6], #8" line
  s" ldr  d22, [x7], #8" line
  s" shll v24.4s, v20.4h, #16" line
  s" shll v28.4s, v22.4h, #16" line
  s" fmla v0.4s, v24.4s, v16.4s" line
  s" fmla v4.4s, v28.4s, v16.4s" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs Lf2_k4" line
  s" Lf2_red:" line
  s" faddp v0.4s, v0.4s, v4.4s" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" cbz x11, Lf2_store" line
  s" mov s4, v0.s[1]" line
  s" Lf2_k1:" line
  s" ldr  s16, [x10], #4" line
  s" ldrh w12, [x6], #2" line
  s" ldrh w13, [x7], #2" line
  s" lsl  w12, w12, #16" line
  s" lsl  w13, w13, #16" line
  s" fmov s20, w12" line
  s" fmov s22, w13" line
  s" fmadd s0, s20, s16, s0" line
  s" fmadd s4, s22, s16, s4" line
  s" subs x11, x11, #1" line
  s" b.ne Lf2_k1" line
  s" ins v0.s[1], v4.s[0]" line
  s" Lf2_store:" line
  s" str d0, [x2], #8" line
  s" sub x3, x3, #2" line
  s" cmp x3, #2" line
  s" b.hs Lf2_rows" line
  s" Lf2_tail:" line
  s" cbz x3, Lf2_done" line
  s" Lf2t" emit-bf16-1row-loop
  s" Lf2" emit-bf16-epilogue

  \ =========================================================================
  \ 5. gemv_bf16_f32_forth_fused4 (4 rows share x loads; 2 accumulators/row)
  \    Row 0: (v0,v1), Row 1: (v2,v3), Row 2: (v4,v5), Row 3: (v6,v7)
  \ =========================================================================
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
  s" movi v0.4s, #0" line  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line  s" movi v3.4s, #0" line
  s" movi v4.4s, #0" line  s" movi v5.4s, #0" line
  s" movi v6.4s, #0" line  s" movi v7.4s, #0" line
  s" cmp x11, #16" line
  s" b.lo Lf4_lt16" line
  s" Lf4_k16:" line
  s" ldur q16, [x10, #0]" line
  s" ldur q17, [x10, #16]" line
  s" ldur q18, [x10, #32]" line
  s" ldur q19, [x10, #48]" line
  s" ldur q20, [x6, #0]" line
  s" ldur q21, [x7, #0]" line
  s" ldur q22, [x8, #0]" line
  s" ldur q23, [x9, #0]" line
  s" shll  v24.4s, v20.4h, #16" line
  s" shll2 v25.4s, v20.8h, #16" line
  s" shll  v26.4s, v21.4h, #16" line
  s" shll2 v27.4s, v21.8h, #16" line
  s" shll  v28.4s, v22.4h, #16" line
  s" shll2 v29.4s, v22.8h, #16" line
  s" shll  v30.4s, v23.4h, #16" line
  s" shll2 v31.4s, v23.8h, #16" line
  s" fmla v0.4s, v24.4s, v16.4s" line
  s" fmla v1.4s, v25.4s, v17.4s" line
  s" fmla v2.4s, v26.4s, v16.4s" line
  s" fmla v3.4s, v27.4s, v17.4s" line
  s" fmla v4.4s, v28.4s, v16.4s" line
  s" fmla v5.4s, v29.4s, v17.4s" line
  s" fmla v6.4s, v30.4s, v16.4s" line
  s" fmla v7.4s, v31.4s, v17.4s" line
  s" ldur q20, [x6, #16]" line
  s" ldur q21, [x7, #16]" line
  s" ldur q22, [x8, #16]" line
  s" ldur q23, [x9, #16]" line
  s" shll  v24.4s, v20.4h, #16" line
  s" shll2 v25.4s, v20.8h, #16" line
  s" shll  v26.4s, v21.4h, #16" line
  s" shll2 v27.4s, v21.8h, #16" line
  s" shll  v28.4s, v22.4h, #16" line
  s" shll2 v29.4s, v22.8h, #16" line
  s" shll  v30.4s, v23.4h, #16" line
  s" shll2 v31.4s, v23.8h, #16" line
  s" fmla v0.4s, v24.4s, v18.4s" line
  s" fmla v1.4s, v25.4s, v19.4s" line
  s" fmla v2.4s, v26.4s, v18.4s" line
  s" fmla v3.4s, v27.4s, v19.4s" line
  s" fmla v4.4s, v28.4s, v18.4s" line
  s" fmla v5.4s, v29.4s, v19.4s" line
  s" fmla v6.4s, v30.4s, v18.4s" line
  s" fmla v7.4s, v31.4s, v19.4s" line
  s" add x6,  x6,  #32" line
  s" add x7,  x7,  #32" line
  s" add x8,  x8,  #32" line
  s" add x9,  x9,  #32" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs Lf4_k16" line
  s" Lf4_lt16:" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v4.4s, v4.4s, v5.4s" line
  s" fadd v6.4s, v6.4s, v7.4s" line
  s" cmp x11, #4" line
  s" b.lo Lf4_red" line
  s" Lf4_k4:" line
  s" ldur q16, [x10]" line
  s" add  x10, x10, #16" line
  s" ldr  d20, [x6], #8" line
  s" ldr  d21, [x7], #8" line
  s" ldr  d22, [x8], #8" line
  s" ldr  d23, [x9], #8" line
  s" shll v24.4s, v20.4h, #16" line
  s" shll v26.4s, v21.4h, #16" line
  s" shll v28.4s, v22.4h, #16" line
  s" shll v30.4s, v23.4h, #16" line
  s" fmla v0.4s, v24.4s, v16.4s" line
  s" fmla v2.4s, v26.4s, v16.4s" line
  s" fmla v4.4s, v28.4s, v16.4s" line
  s" fmla v6.4s, v30.4s, v16.4s" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs Lf4_k4" line
  s" Lf4_red:" line
  s" faddp v0.4s, v0.4s, v2.4s" line
  s" faddp v4.4s, v4.4s, v6.4s" line
  s" faddp v0.4s, v0.4s, v4.4s" line
  s" cbz x11, Lf4_store" line
  s" mov s1, v0.s[1]" line
  s" mov s2, v0.s[2]" line
  s" mov s3, v0.s[3]" line
  s" Lf4_k1:" line
  s" ldr  s16, [x10], #4" line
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
  s" fmadd s0, s20, s16, s0" line
  s" fmadd s1, s21, s16, s1" line
  s" fmadd s2, s22, s16, s2" line
  s" fmadd s3, s23, s16, s3" line
  s" subs x11, x11, #1" line
  s" b.ne Lf4_k1" line
  s" ins v0.s[1], v1.s[0]" line
  s" ins v0.s[2], v2.s[0]" line
  s" ins v0.s[3], v3.s[0]" line
  s" Lf4_store:" line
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
