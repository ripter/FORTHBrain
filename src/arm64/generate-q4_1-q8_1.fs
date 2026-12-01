\ FORTHBrain Experiment 007A — Forth-Authored ARM64 NEON+SDOT Q4_1 x Q8_1 Kernels
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Block layouts (verified against pinned GGML fe14cad5):
\   block_q4_1 (20 bytes): fp16 d (off 0), fp16 m (off 2), uint8 qs[16] (off 4..19)
\     low nibble (qs & 0x0f) = elements 0..15; high nibble (qs >> 4) = elements 16..31 (unsigned 0..15)
\   block_q8_1 (36 bytes): fp16 d (off 0), fp16 s (off 2), int8 qs[32] (off 4..35)
\     s = fp16(d * sum(qs))
\   Per-block contribution: (d_w * d_x) * sum_j(q4_j * q8_j) + (m_w * s_x)
\
\ Exports four Forth-authored native implementations:
\   float dot_q4_1_q8_1_forth_neon    (const void *w, const void *x, size_t n)
\   void  gemv_q4_1_q8_1_forth_rowloop(const void *W, const void *x, float *y, size_t M, size_t K)
\   void  gemv_q4_1_q8_1_forth_fused2 (const void *W, const void *x, float *y, size_t M, size_t K)
\   void  gemv_q4_1_q8_1_forth_fused4 (const void *W, const void *x, float *y, size_t M, size_t K)
\
\ Uses ONLY caller-saved registers: x0-x15, v0-v7, v16-v31. Zero stack spills.

: line ( c-addr u -- ) type cr ;

\ ---------------------------------------------------------------------------
\ Single-row building blocks (x6=w_ptr, x10=x_ptr, v4=0x0f)
\ v0..v3 = d*d*sdot vector accumulators; s28/s29 = m_w*s_x scalar accumulators
\ ---------------------------------------------------------------------------

: emit-q41-1blk ( acc$ smreg$ wdoff$ wmoff$ wqoff$ xdoff$ xsoff$ xlo$ xhi$ -- )
  { aa au sma smu wda wdu wma wmu wqa wqu xda xdu xsa xsu xla xlu xha xhu }
  s" ldur q6,  [x6, #"  type wqa wqu type s" ]" line
  s" ldur q18, [x10, #" type xla xlu type s" ]" line
  s" ldur q19, [x10, #" type xha xhu type s" ]" line
  s" and  v16.16b, v6.16b, v4.16b" line
  s" ushr v17.16b, v6.16b, #4" line
  s" movi v20.4s, #0" line
  s" sdot v20.4s, v16.16b, v18.16b" line
  s" sdot v20.4s, v17.16b, v19.16b" line
  s" ldur h21, [x6, #"  type wda wdu type s" ]" line
  s" ldur h22, [x10, #" type xda xdu type s" ]" line
  s" ldur h23, [x6, #"  type wma wmu type s" ]" line
  s" ldur h24, [x10, #" type xsa xsu type s" ]" line
  s" scvtf v20.4s, v20.4s" line
  s" fcvt s21, h21" line
  s" fcvt s22, h22" line
  s" fcvt s23, h23" line
  s" fcvt s24, h24" line
  s" fmul s21, s21, s22" line
  s" fmla " type aa au type s" .4s, v20.4s, v21.s[0]" line
  s" fmadd " type sma smu type s" , s23, s24, " type sma smu line ;

: emit-q41-1row-body ( prefix$ -- )
  { pa pu }
  s" movi v0.4s, #0" line
  s" movi v28.4s, #0" line
  s" cmp x11, #4" line
  s" b.lo " type pa pu type s" _t2" line
  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line
  s" movi v3.4s, #0" line
  s" movi v29.4s, #0" line
  pa pu type s" _k4:" line
  s" v0" s" s28" s" 0"  s" 2"  s" 4"  s" 0"   s" 2"   s" 4"   s" 20"  emit-q41-1blk
  s" v1" s" s29" s" 20" s" 22" s" 24" s" 36"  s" 38"  s" 40"  s" 56"  emit-q41-1blk
  s" v2" s" s28" s" 40" s" 42" s" 44" s" 72"  s" 74"  s" 76"  s" 92"  emit-q41-1blk
  s" v3" s" s29" s" 60" s" 62" s" 64" s" 108" s" 110" s" 112" s" 128" emit-q41-1blk
  s" add x6,  x6,  #80" line
  s" add x10, x10, #144" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs " type pa pu type s" _k4" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" fadd s28, s28, s29" line
  s" cbz x11, " type pa pu type s" _red" line
  pa pu type s" _t2:" line
  s" cmp x11, #2" line
  s" b.lo " type pa pu type s" _t1" line
  s" movi v1.4s, #0" line
  s" movi v29.4s, #0" line
  s" v0" s" s28" s" 0"  s" 2"  s" 4"  s" 0"  s" 2"  s" 4"  s" 20" emit-q41-1blk
  s" v1" s" s29" s" 20" s" 22" s" 24" s" 36" s" 38" s" 40" s" 56" emit-q41-1blk
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd s28, s28, s29" line
  s" add x6,  x6,  #40" line
  s" add x10, x10, #72" line
  s" sub x11, x11, #2" line
  s" cbz x11, " type pa pu type s" _red" line
  pa pu type s" _t1:" line
  s" v0" s" s28" s" 0" s" 2" s" 4" s" 0" s" 2" s" 4" s" 20" emit-q41-1blk
  pa pu type s" _red:" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" faddp s0, v0.2s" line
  s" fadd s0, s0, s28" line ;

: emit-q41-1row-loop ( prefix$ -- )
  { pa pu }
  pa pu type s" _row1:" line
  s" mov x6, x0" line
  s" add x0, x0, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  pa pu emit-q41-1row-body
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _row1" line ;

\ GEMV prologue: x0=W, x1=x, x2=y, x3=M, x4=K -> x4=nb, x5=nb*20, v4=0x0f
: emit-q41-prologue ( sym$ prefix$ -- )
  { sa su pa pu }
  s" .p2align 4" line
  s" .globl " type sa su line
  sa su type s" :" line
  s" cbz x3, " type pa pu type s" _done" line
  s" lsr x4, x4, #5" line
  s" cbz x4, " type pa pu type s" _zero" line
  s" lsl x5, x4, #4" line
  s" add x5, x5, x4, lsl #2" line
  s" movi v4.16b, #0x0f" line ;

: emit-q41-epilogue ( prefix$ -- )
  { pa pu }
  pa pu type s" _done:" line
  s" ret" line
  pa pu type s" _zero:" line
  s" str wzr, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _zero" line
  s" ret" line ;

\ ---------------------------------------------------------------------------
\ Shared-x fused multi-row building blocks (v16=x_lo, v17=x_hi, s18=d_x, s19=s_x)
\ ---------------------------------------------------------------------------

: emit-q41-load-x ( xdoff$ xsoff$ xlo$ xhi$ -- )
  { xda xdu xsa xsu xla xlu xha xhu }
  s" ldur h18, [x10, #" type xda xdu type s" ]" line
  s" ldur h19, [x10, #" type xsa xsu type s" ]" line
  s" ldur q16, [x10, #" type xla xlu type s" ]" line
  s" ldur q17, [x10, #" type xha xhu type s" ]" line
  s" fcvt s18, h18" line
  s" fcvt s19, h19" line ;

: emit-q41-shared-row ( rowreg$ acc$ smreg$ wdoff$ wmoff$ wqoff$ -- )
  { ra ru aa au sma smu wda wdu wma wmu wqa wqu }
  s" ldur q6, [" type ra ru type s" , #" type wqa wqu type s" ]" line
  s" and  v20.16b, v6.16b, v4.16b" line
  s" ushr v21.16b, v6.16b, #4" line
  s" movi v22.4s, #0" line
  s" sdot v22.4s, v20.16b, v16.16b" line
  s" sdot v22.4s, v21.16b, v17.16b" line
  s" ldur h23, [" type ra ru type s" , #" type wda wdu type s" ]" line
  s" ldur h24, [" type ra ru type s" , #" type wma wmu type s" ]" line
  s" scvtf v22.4s, v22.4s" line
  s" fcvt s23, h23" line
  s" fcvt s24, h24" line
  s" fmul s23, s23, s18" line
  s" fmla " type aa au type s" .4s, v22.4s, v23.s[0]" line
  s" fmadd " type sma smu type s" , s24, s19, " type sma smu line ;

\ ---------------------------------------------------------------------------
\ Emit complete assembly file
\ ---------------------------------------------------------------------------

: emit-all ( -- )
  s" .text" line

  \ 1. Single-vector dot product: float dot_q4_1_q8_1_forth_neon(w, x, n)
  s" .p2align 4" line
  s" .globl _dot_q4_1_q8_1_forth_neon" line
  s" _dot_q4_1_q8_1_forth_neon:" line
  s" lsr x11, x2, #5" line
  s" movi v0.4s, #0" line
  s" cbz x11, Ldot_done" line
  s" movi v4.16b, #0x0f" line
  s" mov x6, x0" line
  s" mov x10, x1" line
  s" Ldot" emit-q41-1row-body
  s" Ldot_done:" line
  s" ret" line

  \ 2. GEMV rowloop
  s" _gemv_q4_1_q8_1_forth_rowloop" s" Lrl" emit-q41-prologue
  s" Lrl" emit-q41-1row-loop
  s" Lrl" emit-q41-epilogue

  \ 3. GEMV fused2 (2 rows sharing x; 2-block inner unroll)
  s" _gemv_q4_1_q8_1_forth_fused2" s" Lf2" emit-q41-prologue
  s" cmp x3, #2" line
  s" b.lo Lf2_tail" line
  s" Lf2_rows:" line
  s" mov x6, x0" line
  s" add x7, x6, x5" line
  s" add x0, x7, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.4s, #0" line
  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line
  s" movi v3.4s, #0" line
  s" movi v28.4s, #0" line
  s" movi v29.4s, #0" line
  s" cmp x11, #2" line
  s" b.lo Lf2_k1" line
  s" Lf2_k2:" line
  s" 0" s" 2" s" 4" s" 20" emit-q41-load-x
  s" x6" s" v0" s" s28" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" x7" s" v1" s" s29" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" 36" s" 38" s" 40" s" 56" emit-q41-load-x
  s" x6" s" v2" s" s28" s" 20" s" 22" s" 24" emit-q41-shared-row
  s" x7" s" v3" s" s29" s" 20" s" 22" s" 24" emit-q41-shared-row
  s" add x6,  x6,  #40" line
  s" add x7,  x7,  #40" line
  s" add x10, x10, #72" line
  s" sub x11, x11, #2" line
  s" cmp x11, #2" line
  s" b.hs Lf2_k2" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" fadd v1.4s, v1.4s, v3.4s" line
  s" cbz x11, Lf2_red" line
  s" Lf2_k1:" line
  s" 0" s" 2" s" 4" s" 20" emit-q41-load-x
  s" x6" s" v0" s" s28" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" x7" s" v1" s" s29" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" Lf2_red:" line
  s" faddp v0.4s, v0.4s, v1.4s" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" ins v28.s[1], v29.s[0]" line
  s" fadd v0.2s, v0.2s, v28.2s" line
  s" str d0, [x2], #8" line
  s" sub x3, x3, #2" line
  s" cmp x3, #2" line
  s" b.hs Lf2_rows" line
  s" Lf2_tail:" line
  s" cbz x3, Lf2_done" line
  s" Lf2t" emit-q41-1row-loop
  s" Lf2" emit-q41-epilogue

  \ 4. GEMV fused4 (4 rows sharing x; 2-block inner unroll)
  s" _gemv_q4_1_q8_1_forth_fused4" s" Lf4" emit-q41-prologue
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
  s" movi v0.4s, #0" line
  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line
  s" movi v3.4s, #0" line
  s" movi v28.4s, #0" line
  s" movi v29.4s, #0" line
  s" movi v30.4s, #0" line
  s" movi v31.4s, #0" line
  s" cmp x11, #2" line
  s" b.lo Lf4_k1" line
  s" Lf4_k2:" line
  s" 0" s" 2" s" 4" s" 20" emit-q41-load-x
  s" x6" s" v0" s" s28" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" x7" s" v1" s" s29" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" x8" s" v2" s" s30" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" x9" s" v3" s" s31" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" 36" s" 38" s" 40" s" 56" emit-q41-load-x
  s" x6" s" v0" s" s28" s" 20" s" 22" s" 24" emit-q41-shared-row
  s" x7" s" v1" s" s29" s" 20" s" 22" s" 24" emit-q41-shared-row
  s" x8" s" v2" s" s30" s" 20" s" 22" s" 24" emit-q41-shared-row
  s" x9" s" v3" s" s31" s" 20" s" 22" s" 24" emit-q41-shared-row
  s" add x6,  x6,  #40" line
  s" add x7,  x7,  #40" line
  s" add x8,  x8,  #40" line
  s" add x9,  x9,  #40" line
  s" add x10, x10, #72" line
  s" sub x11, x11, #2" line
  s" cmp x11, #2" line
  s" b.hs Lf4_k2" line
  s" cbz x11, Lf4_red" line
  s" Lf4_k1:" line
  s" 0" s" 2" s" 4" s" 20" emit-q41-load-x
  s" x6" s" v0" s" s28" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" x7" s" v1" s" s29" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" x8" s" v2" s" s30" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" x9" s" v3" s" s31" s" 0" s" 2" s" 4" emit-q41-shared-row
  s" Lf4_red:" line
  s" faddp v0.4s, v0.4s, v1.4s" line
  s" faddp v2.4s, v2.4s, v3.4s" line
  s" faddp v0.4s, v0.4s, v2.4s" line
  s" ins v28.s[1], v29.s[0]" line
  s" ins v28.s[2], v30.s[0]" line
  s" ins v28.s[3], v31.s[0]" line
  s" fadd v0.4s, v0.4s, v28.4s" line
  s" str q0, [x2], #16" line
  s" sub x3, x3, #4" line
  s" cmp x3, #4" line
  s" b.hs Lf4_rows" line
  s" Lf4_tail:" line
  s" cbz x3, Lf4_done" line
  s" Lf4t" emit-q41-1row-loop
  s" Lf4" emit-q41-epilogue ;

emit-all bye
