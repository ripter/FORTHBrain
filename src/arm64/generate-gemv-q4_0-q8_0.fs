\ FORTHBrain Experiment 003 — Forth-Authored ARM64 NEON+SDOT Quantized GEMV Kernels
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Exports three Forth-authored native implementations with identical C ABI:
\   void gemv_q4_0_q8_0_forth_rowloop(const void *W, const void *x, float *y, size_t M, size_t K)
\   void gemv_q4_0_q8_0_forth_fused2 (const void *W, const void *x, float *y, size_t M, size_t K)
\   void gemv_q4_0_q8_0_forth_fused4 (const void *W, const void *x, float *y, size_t M, size_t K)
\
\ ABI registers: x0=W, x1=x, x2=y, x3=M, x4=K.
\ Uses ONLY caller-saved registers: x0-x15, v0-v7, v16-v31. Zero stack spills.

: line ( c-addr u -- ) type cr ;

\ ---------------------------------------------------------------------------
\ Shared single-row building blocks (reusing Experiment 002's verified SDOT schedule)
\ Uses x6=W_row, x10=x_ptr, x11=nb_rem, v4=0x0f, v5=0xf8, v0..v3 accumulators.
\ ---------------------------------------------------------------------------

: emit-1row-block ( acc$ woff$ wdoff$ xlo$ xhi$ xdoff$ -- )
  { acc-a acc-u woff-a woff-u wdoff-a wdoff-u xlo-a xlo-u xhi-a xhi-u xdoff-a xdoff-u }
  s" ldur q6, [x6, #" type woff-a woff-u type s" ]" line
  s" movi v17.16b, #0xf8" line
  s" ldur q18, [x10, #" type xlo-a xlo-u type s" ]" line
  s" ldur q19, [x10, #" type xhi-a xhi-u type s" ]" line
  s" and v16.16b, v6.16b, v4.16b" line
  s" usra v17.16b, v6.16b, #4" line
  s" add v16.16b, v16.16b, v5.16b" line
  s" movi v20.4s, #0" line
  s" sdot v20.4s, v16.16b, v18.16b" line
  s" sdot v20.4s, v17.16b, v19.16b" line
  s" ldur h21, [x6, #" type wdoff-a wdoff-u type s" ]" line
  s" ldur h22, [x10, #" type xdoff-a xdoff-u type s" ]" line
  s" scvtf v20.4s, v20.4s" line
  s" fcvt s21, h21" line
  s" fcvt s22, h22" line
  s" fmul s21, s21, s22" line
  s" fmla " type acc-a acc-u type s" .4s, v20.4s, v21.s[0]" line ;

: emit-1row-pair ( accA$ accB$ wA$ wdA$ xAlo$ xAhi$ xdA$ wB$ wdB$ xBlo$ xBhi$ xdB$ -- )
  { accA-a accA-u accB-a accB-u
    wA-a wA-u wdA-a wdA-u xAlo-a xAlo-u xAhi-a xAhi-u xdA-a xdA-u
    wB-a wB-u wdB-a wdB-u xBlo-a xBlo-u xBhi-a xBhi-u xdB-a xdB-u }
  s" ldur q6, [x6, #" type wA-a wA-u type s" ]" line
  s" ldur q7, [x6, #" type wB-a wB-u type s" ]" line
  s" movi v17.16b, #0xf8" line
  s" movi v25.16b, #0xf8" line
  s" ldur q18, [x10, #" type xAlo-a xAlo-u type s" ]" line
  s" ldur q19, [x10, #" type xAhi-a xAhi-u type s" ]" line
  s" ldur q26, [x10, #" type xBlo-a xBlo-u type s" ]" line
  s" ldur q27, [x10, #" type xBhi-a xBhi-u type s" ]" line
  s" and v16.16b, v6.16b, v4.16b" line
  s" usra v17.16b, v6.16b, #4" line
  s" and v24.16b, v7.16b, v4.16b" line
  s" usra v25.16b, v7.16b, #4" line
  s" add v16.16b, v16.16b, v5.16b" line
  s" add v24.16b, v24.16b, v5.16b" line
  s" movi v20.4s, #0" line
  s" movi v28.4s, #0" line
  s" sdot v20.4s, v16.16b, v18.16b" line
  s" sdot v28.4s, v24.16b, v26.16b" line
  s" sdot v20.4s, v17.16b, v19.16b" line
  s" sdot v28.4s, v25.16b, v27.16b" line
  s" ldur h21, [x6, #" type wdA-a wdA-u type s" ]" line
  s" ldur h22, [x10, #" type xdA-a xdA-u type s" ]" line
  s" ldur h29, [x6, #" type wdB-a wdB-u type s" ]" line
  s" ldur h30, [x10, #" type xdB-a xdB-u type s" ]" line
  s" scvtf v20.4s, v20.4s" line
  s" scvtf v28.4s, v28.4s" line
  s" fcvt s21, h21" line
  s" fcvt s22, h22" line
  s" fcvt s29, h29" line
  s" fcvt s30, h30" line
  s" fmul s21, s21, s22" line
  s" fmul s29, s29, s30" line
  s" fmla " type accA-a accA-u type s" .4s, v20.4s, v21.s[0]" line
  s" fmla " type accB-a accB-u type s" .4s, v28.4s, v29.s[0]" line ;

\ Emit a complete single-row loop processing x3 remaining rows (prefix$ disambiguates labels).
\ Expects x0=W, x1=x, x2=y, x3=rem_rows (>0), x4=nb (>0), x5=row_bytes, v4=0x0f, v5=0xf8.
: emit-1row-loop ( prefix$ -- )
  { p-a p-u }
  p-a p-u type s" _row1:" line
  s" mov x6, x0" line
  s" add x0, x0, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.4s, #0" line
  s" cmp x11, #4" line
  s" b.lo " type p-a p-u type s" _t2" line
  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line
  s" movi v3.4s, #0" line
  p-a p-u type s" _k4:" line
  s" v0" s" v1"
  s" 2"  s" 0"  s" 2"  s" 18" s" 0"
  s" 20" s" 18" s" 36" s" 52" s" 34"
  emit-1row-pair
  s" v2" s" v3"
  s" 38" s" 36" s" 70"  s" 86"  s" 68"
  s" 56" s" 54" s" 104" s" 120" s" 102"
  emit-1row-pair
  s" add x6, x6, #72" line
  s" add x10, x10, #136" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs " type p-a p-u type s" _k4" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" cbz x11, " type p-a p-u type s" _red" line
  p-a p-u type s" _t2:" line
  s" cmp x11, #2" line
  s" b.lo " type p-a p-u type s" _t1" line
  s" movi v1.4s, #0" line
  s" v0" s" v1"
  s" 2"  s" 0"  s" 2"  s" 18" s" 0"
  s" 20" s" 18" s" 36" s" 52" s" 34"
  emit-1row-pair
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" add x6, x6, #36" line
  s" add x10, x10, #68" line
  s" sub x11, x11, #2" line
  s" cbz x11, " type p-a p-u type s" _red" line
  p-a p-u type s" _t1:" line
  s" v0" s" 2" s" 0" s" 2" s" 18" s" 0" emit-1row-block
  p-a p-u type s" _red:" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" faddp s0, v0.2s" line
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type p-a p-u type s" _row1" line ;

\ Emit common prologue: handle M==0 and K==0 (write zeros), compute x4=nb, x5=nb*18, v4=0x0f, v5=0xf8.
: emit-prologue ( sym$ prefix$ -- )
  { sym-a sym-u p-a p-u }
  s" .p2align 4" line
  s" .globl " type sym-a sym-u line
  sym-a sym-u type s" :" line
  s" cbz x3, " type p-a p-u type s" _done" line
  s" lsr x4, x4, #5" line
  s" cbz x4, " type p-a p-u type s" _zero" line
  s" lsl x5, x4, #4" line
  s" add x5, x5, x4, lsl #1" line
  s" movi v4.16b, #0x0f" line
  s" movi v5.16b, #0xf8" line ;

: emit-epilogue ( prefix$ -- )
  { p-a p-u }
  p-a p-u type s" _done:" line
  s" ret" line
  p-a p-u type s" _zero:" line
  s" str wzr, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type p-a p-u type s" _zero" line
  s" ret" line ;

\ ---------------------------------------------------------------------------
\ Candidate B: Forth-authored native single-row whole-matrix loop
\ Preserves the exact Experiment 002 single-row computation and reduction order.
\ ---------------------------------------------------------------------------
: emit-gemv-rowloop ( -- )
  s" _gemv_q4_0_q8_0_forth_rowloop" s" Lrl" emit-prologue
  s" Lrl" emit-1row-loop
  s" Lrl" emit-epilogue ;

\ ---------------------------------------------------------------------------
\ Candidate C (2-row fused): share activation x across 2 weight rows (x6, x7).
\ Accumulators: v0, v1 for row 0 (even/odd blocks); v2, v3 for row 1 (even/odd blocks).
\ ---------------------------------------------------------------------------
: emit-fused2-block ( acc0$ acc1$ wqs$ wd$ xlo$ xhi$ xd$ -- )
  { a0-a a0-u a1-a a1-u wq-a wq-u wd-a wd-u xl-a xl-u xh-a xh-u xd-a xd-u }
  \ Load shared activation block x once
  s" ldur q6, [x10, #" type xl-a xl-u type s" ]" line
  s" ldur q7, [x10, #" type xh-a xh-u type s" ]" line
  s" ldur h31, [x10, #" type xd-a xd-u type s" ]" line
  \ Load both weight rows
  s" ldur q16, [x6, #" type wq-a wq-u type s" ]" line
  s" ldur q17, [x7, #" type wq-a wq-u type s" ]" line
  s" movi v19.16b, #0xf8" line
  s" movi v21.16b, #0xf8" line
  s" and v18.16b, v16.16b, v4.16b" line
  s" usra v19.16b, v16.16b, #4" line
  s" and v20.16b, v17.16b, v4.16b" line
  s" usra v21.16b, v17.16b, #4" line
  s" add v18.16b, v18.16b, v5.16b" line
  s" add v20.16b, v20.16b, v5.16b" line
  s" movi v22.4s, #0" line
  s" movi v23.4s, #0" line
  s" sdot v22.4s, v18.16b, v6.16b" line
  s" sdot v23.4s, v20.16b, v6.16b" line
  s" sdot v22.4s, v19.16b, v7.16b" line
  s" sdot v23.4s, v21.16b, v7.16b" line
  \ Convert shared d_x once and per-row d_w
  s" ldur h24, [x6, #" type wd-a wd-u type s" ]" line
  s" ldur h25, [x7, #" type wd-a wd-u type s" ]" line
  s" scvtf v22.4s, v22.4s" line
  s" scvtf v23.4s, v23.4s" line
  s" fcvt s31, h31" line
  s" fcvt s24, h24" line
  s" fcvt s25, h25" line
  s" fmul s24, s24, s31" line
  s" fmul s25, s25, s31" line
  s" fmla " type a0-a a0-u type s" .4s, v22.4s, v24.s[0]" line
  s" fmla " type a1-a a1-u type s" .4s, v23.4s, v25.s[0]" line ;

: emit-gemv-fused2 ( -- )
  s" _gemv_q4_0_q8_0_forth_fused2" s" Lf2" emit-prologue
  s" cmp x3, #2" line
  s" b.lo Lf2_rem" line
  s" Lf2_row2:" line
  s" mov x6, x0" line
  s" add x7, x6, x5" line
  s" add x0, x7, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.4s, #0" line
  s" movi v2.4s, #0" line
  s" cmp x11, #2" line
  s" b.lo Lf2_k1" line
  s" movi v1.4s, #0" line
  s" movi v3.4s, #0" line
  s" Lf2_k2:" line
  s" v0" s" v2" s" 2"  s" 0"  s" 2"  s" 18" s" 0"  emit-fused2-block
  s" v1" s" v3" s" 20" s" 18" s" 36" s" 52" s" 34" emit-fused2-block
  s" add x6, x6, #36" line
  s" add x7, x7, #36" line
  s" add x10, x10, #68" line
  s" sub x11, x11, #2" line
  s" cmp x11, #2" line
  s" b.hs Lf2_k2" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" cbz x11, Lf2_store" line
  s" Lf2_k1:" line
  s" v0" s" v2" s" 2" s" 0" s" 2" s" 18" s" 0" emit-fused2-block
  s" Lf2_store:" line
  s" faddp v0.4s, v0.4s, v2.4s" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" str d0, [x2], #8" line
  s" sub x3, x3, #2" line
  s" cmp x3, #2" line
  s" b.hs Lf2_row2" line
  s" Lf2_rem:" line
  s" cbz x3, Lf2_done" line
  s" Lf2" emit-1row-loop
  s" Lf2" emit-epilogue ;

\ ---------------------------------------------------------------------------
\ Candidate C (4-row fused): share activation x across 4 weight rows (x6..x9).
\ Uses horizontal int32 addp.4s across the 4 rows -> single scvtf.4s,
\ parallel 4x ldur h + zip1.4h/2s + single fcvtl.4s + single fmul.4s + single fmla.4s!
\ Unrolled 2 blocks across K using two independent [y0,y1,y2,y3] accumulators (v0, v1).
\ ---------------------------------------------------------------------------
: emit-fused4-block ( acc$ wqs$ wd$ xlo$ xhi$ xd$ -- )
  { acc-a acc-u wq-a wq-u wd-a wd-u xl-a xl-u xh-a xh-u xd-a xd-u }
  \ Load shared activation block x once for all 4 rows
  s" ldur q6, [x10, #" type xl-a xl-u type s" ]" line
  s" ldur q7, [x10, #" type xh-a xh-u type s" ]" line
  s" ldur h31, [x10, #" type xd-a xd-u type s" ]" line
  \ Load 4 weight rows' packed nibbles
  s" ldur q16, [x6, #" type wq-a wq-u type s" ]" line
  s" ldur q17, [x7, #" type wq-a wq-u type s" ]" line
  s" ldur q18, [x8, #" type wq-a wq-u type s" ]" line
  s" ldur q19, [x9, #" type wq-a wq-u type s" ]" line
  \ Unpack & SDOT rows 0 and 1 -> v20, v21
  s" movi v25.16b, #0xf8" line
  s" movi v27.16b, #0xf8" line
  s" and v24.16b, v16.16b, v4.16b" line
  s" usra v25.16b, v16.16b, #4" line
  s" and v26.16b, v17.16b, v4.16b" line
  s" usra v27.16b, v17.16b, #4" line
  s" add v24.16b, v24.16b, v5.16b" line
  s" add v26.16b, v26.16b, v5.16b" line
  s" movi v20.4s, #0" line
  s" movi v21.4s, #0" line
  s" sdot v20.4s, v24.16b, v6.16b" line
  s" sdot v21.4s, v26.16b, v6.16b" line
  s" sdot v20.4s, v25.16b, v7.16b" line
  s" sdot v21.4s, v27.16b, v7.16b" line
  \ Unpack & SDOT rows 2 and 3 -> v22, v23
  s" movi v25.16b, #0xf8" line
  s" movi v27.16b, #0xf8" line
  s" and v24.16b, v18.16b, v4.16b" line
  s" usra v25.16b, v18.16b, #4" line
  s" and v26.16b, v19.16b, v4.16b" line
  s" usra v27.16b, v19.16b, #4" line
  s" add v24.16b, v24.16b, v5.16b" line
  s" add v26.16b, v26.16b, v5.16b" line
  s" movi v22.4s, #0" line
  s" movi v23.4s, #0" line
  s" sdot v22.4s, v24.16b, v6.16b" line
  s" sdot v23.4s, v26.16b, v6.16b" line
  s" sdot v22.4s, v25.16b, v7.16b" line
  s" sdot v23.4s, v27.16b, v7.16b" line
  \ Load all 4 weight FP16 scales in parallel (no serial lane-insert chain)
  s" ldur h28, [x6, #" type wd-a wd-u type s" ]" line
  s" ldur h29, [x7, #" type wd-a wd-u type s" ]" line
  s" ldur h30, [x8, #" type wd-a wd-u type s" ]" line
  s" ldur h24, [x9, #" type wd-a wd-u type s" ]" line
  \ Reduce 4 rows' int32 dot products into v20.4s = [sumi0, sumi1, sumi2, sumi3]
  s" addp v20.4s, v20.4s, v21.4s" line
  s" addp v22.4s, v22.4s, v23.4s" line
  s" addp v20.4s, v20.4s, v22.4s" line
  s" scvtf v20.4s, v20.4s" line
  \ Pack [d0, d1, d2, d3] -> fcvtl -> multiply by d_x -> single fmla across 4 rows
  s" zip1 v28.4h, v28.4h, v29.4h" line
  s" zip1 v30.4h, v30.4h, v24.4h" line
  s" zip1 v28.2s, v28.2s, v30.2s" line
  s" fcvtl v28.4s, v28.4h" line
  s" fcvt s31, h31" line
  s" fmul v28.4s, v28.4s, v31.s[0]" line
  s" fmla " type acc-a acc-u type s" .4s, v20.4s, v28.4s" line ;

: emit-gemv-fused4 ( -- )
  s" _gemv_q4_0_q8_0_forth_fused4" s" Lf4" emit-prologue
  s" cmp x3, #4" line
  s" b.lo Lf4_rem" line
  s" Lf4_row4:" line
  s" mov x6, x0" line
  s" add x7, x6, x5" line
  s" add x8, x7, x5" line
  s" add x9, x8, x5" line
  s" add x0, x9, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.4s, #0" line
  s" cmp x11, #2" line
  s" b.lo Lf4_k1" line
  s" movi v1.4s, #0" line
  s" Lf4_k2:" line
  s" v0" s" 2"  s" 0"  s" 2"  s" 18" s" 0"  emit-fused4-block
  s" v1" s" 20" s" 18" s" 36" s" 52" s" 34" emit-fused4-block
  s" add x6, x6, #36" line
  s" add x7, x7, #36" line
  s" add x8, x8, #36" line
  s" add x9, x9, #36" line
  s" add x10, x10, #68" line
  s" sub x11, x11, #2" line
  s" cmp x11, #2" line
  s" b.hs Lf4_k2" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" cbz x11, Lf4_store" line
  s" Lf4_k1:" line
  s" v0" s" 2" s" 0" s" 2" s" 18" s" 0" emit-fused4-block
  s" Lf4_store:" line
  s" str q0, [x2], #16" line
  s" sub x3, x3, #4" line
  s" cmp x3, #4" line
  s" b.hs Lf4_row4" line
  s" Lf4_rem:" line
  s" cbz x3, Lf4_done" line
  s" Lf4" emit-1row-loop
  s" Lf4" emit-epilogue ;

: emit-all ( -- )
  s" .text" line
  emit-gemv-rowloop
  emit-gemv-fused2
  emit-gemv-fused4 ;

emit-all bye
