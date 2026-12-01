\ FORTHBrain Experiment 007A — Forth-Authored ARM64 NEON Activation Quantizers
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Exports:
\   void quantize_f32_q8_0_forth_neon(const float *src, void *dst, size_t n)
\   int  quantize_f32_q8_1_forth_neon(const float *src, void *dst, size_t n)
\        Returns status code matching portable Forth `quantize-f32>q8_1-scalar-checked`:
\          0 = OK (all blocks finite and both fp16(d) and fp16(s) finite)
\          1 = non-finite FP32 input (NaN or +-Inf)
\          2 = finite input whose derived fp16(d) overflows binary16
\          3 = finite input whose derived fp16(s) overflows binary16
\
\ Arithmetic contract (bit-identical to Experiment 006 portable Forth & ARM64 GGML
\ on all representable blocks):
\   - 32 FP32 elements per block (n must be a multiple of 32; n = 0 is a no-op returning 0).
\   - amax = max_j |x_j| via IEEE FP32 fmax tree (propagates NaN and +Inf).
\   - d = amax / 127.0f (FP32), id = (d != 0.0f) ? (1.0f / d) : 0.0f (FP32).
\   - qs[j] = clamp(fcvtns(x[j] * id), -127, 127) (round-half-to-even).
\   - Q8_0 stores fp16(d) at off 0, int8 qs[32] at off 2..33 (34 B/blk).
\   - Q8_1 validates finite fp16(d) and finite fp16(s = d * sum(qs)) before storing
\     fp16(d) at off 0, fp16(s) at off 2, int8 qs[32] at off 4..35 (36 B/blk).
\   - Uses ldur/stur for safe unaligned access; caller-saved registers only (zero stack spills).

: line ( c-addr u -- ) type cr ;

: emit-q-body ( is-q81? prefix$ -- )
  { is81 pa pu }
  s" lsr x3, x2, #5" line
  s" cbz x3, " type pa pu type s" _done" line
  s" mov w9, #127" line
  is81 if
    s" mov w10, #0x7c00" line
    s" movz w13, #0x0003" line
    s" movk w13, #0x02fe, lsl #16" line
    s" fmov s30, w13" line
  then
  s" scvtf s25, w9" line
  s" fmov s26, #1.0" line
  s" movi v27.4s, #0" line
  s" dup v28.4s, w9" line
  s" neg v29.4s, v28.4s" line
  pa pu type s" _loop:" line
  s" ldur q0, [x0, #0]" line
  s" ldur q1, [x0, #16]" line
  s" ldur q2, [x0, #32]" line
  s" ldur q3, [x0, #48]" line
  s" ldur q4, [x0, #64]" line
  s" ldur q5, [x0, #80]" line
  s" ldur q6, [x0, #96]" line
  s" ldur q7, [x0, #112]" line
  s" fabs v16.4s, v0.4s" line
  s" fabs v17.4s, v1.4s" line
  s" fabs v18.4s, v2.4s" line
  s" fabs v19.4s, v3.4s" line
  s" fabs v20.4s, v4.4s" line
  s" fabs v21.4s, v5.4s" line
  s" fabs v22.4s, v6.4s" line
  s" fabs v23.4s, v7.4s" line
  s" fmax v16.4s, v16.4s, v17.4s" line
  s" fmax v18.4s, v18.4s, v19.4s" line
  s" fmax v20.4s, v20.4s, v21.4s" line
  s" fmax v22.4s, v22.4s, v23.4s" line
  s" fmax v16.4s, v16.4s, v18.4s" line
  s" fmax v20.4s, v20.4s, v22.4s" line
  s" fmax v16.4s, v16.4s, v20.4s" line
  s" fmaxv s16, v16.4s" line
  s" fdiv s17, s16, s25" line
  s" fcvt h19, s17" line
  is81 if
    s" umov w11, v19.h[0]" line
    s" and w11, w11, w10" line
    s" cmp w11, w10" line
    s" b.eq " type pa pu type s" _err_d" line
  else
    s" stur h19, [x1, #0]" line
  then
  is81 if
    \ Require normal amax > 0x02fe0003 (3.732195236e-37) so d = amax/127 > 2^-128
    \ and 1.0f/d is strictly finite in FP32 without subnormal fcmp assist;
    \ otherwise zero inv_d to emit canonical zero block (d=0, s=0, qs=0) without Inf/NaN.
    s" fcmp s16, s30" line
    s" fdiv s18, s26, s17" line
    s" fcsel s18, s18, s27, gt" line
  else
    s" fcmp s17, #0.0" line
    s" fdiv s18, s26, s17" line
    s" fcsel s18, s18, s27, ne" line
  then
  \ Scale, round-half-to-even (fcvtns), clamp [-127, 127]
  s" fmul v0.4s, v0.4s, v18.s[0]" line  s" fcvtns v0.4s, v0.4s" line  s" smax v0.4s, v0.4s, v29.4s" line  s" smin v0.4s, v0.4s, v28.4s" line
  s" fmul v1.4s, v1.4s, v18.s[0]" line  s" fcvtns v1.4s, v1.4s" line  s" smax v1.4s, v1.4s, v29.4s" line  s" smin v1.4s, v1.4s, v28.4s" line
  s" fmul v2.4s, v2.4s, v18.s[0]" line  s" fcvtns v2.4s, v2.4s" line  s" smax v2.4s, v2.4s, v29.4s" line  s" smin v2.4s, v2.4s, v28.4s" line
  s" fmul v3.4s, v3.4s, v18.s[0]" line  s" fcvtns v3.4s, v3.4s" line  s" smax v3.4s, v3.4s, v29.4s" line  s" smin v3.4s, v3.4s, v28.4s" line
  s" fmul v4.4s, v4.4s, v18.s[0]" line  s" fcvtns v4.4s, v4.4s" line  s" smax v4.4s, v4.4s, v29.4s" line  s" smin v4.4s, v4.4s, v28.4s" line
  s" fmul v5.4s, v5.4s, v18.s[0]" line  s" fcvtns v5.4s, v5.4s" line  s" smax v5.4s, v5.4s, v29.4s" line  s" smin v5.4s, v5.4s, v28.4s" line
  s" fmul v6.4s, v6.4s, v18.s[0]" line  s" fcvtns v6.4s, v6.4s" line  s" smax v6.4s, v6.4s, v29.4s" line  s" smin v6.4s, v6.4s, v28.4s" line
  s" fmul v7.4s, v7.4s, v18.s[0]" line  s" fcvtns v7.4s, v7.4s" line  s" smax v7.4s, v7.4s, v29.4s" line  s" smin v7.4s, v7.4s, v28.4s" line
  is81 if
    s" add v20.4s, v0.4s, v1.4s" line
    s" add v21.4s, v2.4s, v3.4s" line
    s" add v22.4s, v4.4s, v5.4s" line
    s" add v23.4s, v6.4s, v7.4s" line
    s" add v20.4s, v20.4s, v21.4s" line
    s" add v22.4s, v22.4s, v23.4s" line
    s" add v20.4s, v20.4s, v22.4s" line
    s" addv s20, v20.4s" line
    s" scvtf s20, s20" line
    s" fmul s20, s20, s17" line
    s" fcvt h20, s20" line
    s" umov w12, v20.h[0]" line
    s" and w12, w12, w10" line
    s" cmp w12, w10" line
    s" b.eq " type pa pu type s" _err_s" line
  then
  \ Narrow 32 x int32 -> 32 x int8
  s" xtn  v0.4h, v0.4s" line   s" xtn2 v0.8h,  v1.4s" line
  s" xtn  v2.4h, v2.4s" line   s" xtn2 v2.8h,  v3.4s" line
  s" xtn  v4.4h, v4.4s" line   s" xtn2 v4.8h,  v5.4s" line
  s" xtn  v6.4h, v6.4s" line   s" xtn2 v6.8h,  v7.4s" line
  s" xtn  v0.8b, v0.8h" line   s" xtn2 v0.16b, v2.8h" line
  s" xtn  v4.8b, v4.8h" line   s" xtn2 v4.16b, v6.8h" line
  is81 if
    s" stur h19, [x1, #0]" line
    s" stur h20, [x1, #2]" line
    s" stur q0, [x1, #4]" line
    s" stur q4, [x1, #20]" line
    s" add x1, x1, #36" line
  else
    s" stur q0, [x1, #2]" line
    s" stur q4, [x1, #18]" line
    s" add x1, x1, #34" line
  then
  s" add x0, x0, #128" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _loop" line
  pa pu type s" _done:" line
  is81 if
    s" mov w0, #0" line
    s" ret" line
    pa pu type s" _err_d:" line
    s" movz w12, #0x7f80, lsl #16" line
    s" fmov w11, s16" line
    s" and w11, w11, w12" line
    s" cmp w11, w12" line
    s" mov w0, #1" line
    s" b.eq " type pa pu type s" _ret" line
    s" mov w0, #2" line
    pa pu type s" _ret:" line
    s" ret" line
    pa pu type s" _err_s:" line
    s" mov w0, #3" line
    s" ret" line
  else
    s" ret" line
  then ;

: emit-all ( -- )
  s" .text" line
  s" .p2align 4" line
  s" .globl _quantize_f32_q8_0_forth_neon" line
  s" _quantize_f32_q8_0_forth_neon:" line
  0 s" Lq80" emit-q-body

  s" .p2align 4" line
  s" .globl _quantize_f32_q8_1_forth_neon" line
  s" _quantize_f32_q8_1_forth_neon:" line
  1 s" Lq81" emit-q-body ;

emit-all bye
