\ FORTHBrain Experiment 007A — Forth-Authored ARM64 NEON+SDOT Q8_0 x Q8_0 Kernels
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Block layout (GGML block_q8_0, 34 bytes = 32 logical elements):
\   offset  0.. 1: fp16 d
\   offset  2..17: int8 qs[0..15]
\   offset 18..33: int8 qs[16..31]
\
\ Exports four Forth-authored native implementations:
\   float dot_q8_0_q8_0_forth_neon    (const void *w, const void *x, size_t n)
\   void  gemv_q8_0_q8_0_forth_rowloop(const void *W, const void *x, float *y, size_t M, size_t K)
\   void  gemv_q8_0_q8_0_forth_fused2 (const void *W, const void *x, float *y, size_t M, size_t K)
\   void  gemv_q8_0_q8_0_forth_fused4 (const void *W, const void *x, float *y, size_t M, size_t K)
\
\ Uses ONLY caller-saved registers: x0-x15, v0-v7, v16-v31. Zero stack spills.
\ All memory accesses use ldur/str so valid unaligned addresses are supported safely.

: line ( c-addr u -- ) type cr ;

\ ---------------------------------------------------------------------------
\ Single-row building blocks (x6=w_ptr, x10=x_ptr, v0..v3 accumulators)
\ ---------------------------------------------------------------------------

: emit-q8-1blk ( acc$ wdoff$ wlo$ whi$ xdoff$ xlo$ xhi$ -- )
  { aa au wda wdu wla wlu wha whu xda xdu xla xlu xha xhu }
  s" ldur q6,  [x6, #"  type wla wlu type s" ]" line
  s" ldur q7,  [x6, #"  type wha whu type s" ]" line
  s" ldur q18, [x10, #" type xla xlu type s" ]" line
  s" ldur q19, [x10, #" type xha xhu type s" ]" line
  s" movi v20.4s, #0" line
  s" sdot v20.4s, v6.16b, v18.16b" line
  s" sdot v20.4s, v7.16b, v19.16b" line
  s" ldur h21, [x6, #"  type wda wdu type s" ]" line
  s" ldur h22, [x10, #" type xda xdu type s" ]" line
  s" scvtf v20.4s, v20.4s" line
  s" fcvt s21, h21" line
  s" fcvt s22, h22" line
  s" fmul s21, s21, s22" line
  s" fmla " type aa au type s" .4s, v20.4s, v21.s[0]" line ;

: emit-q8-pair ( accA$ accB$ wdA$ wlA$ whA$ xdA$ xlA$ xhA$ wdB$ wlB$ whB$ xdB$ xlB$ xhB$ -- )
  { aAa aAu aBa aBu
    wdAa wdAu wlAa wlAu whAa whAu xdAa xdAu xlAa xlAu xhAa xhAu
    wdBa wdBu wlBa wlBu whBa whBu xdBa xdBu xlBa xlBu xhBa xhBu }
  s" ldur q6,  [x6, #"  type wlAa wlAu type s" ]" line
  s" ldur q7,  [x6, #"  type whAa whAu type s" ]" line
  s" ldur q16, [x6, #"  type wlBa wlBu type s" ]" line
  s" ldur q17, [x6, #"  type whBa whBu type s" ]" line
  s" ldur q18, [x10, #" type xlAa xlAu type s" ]" line
  s" ldur q19, [x10, #" type xhAa xhAu type s" ]" line
  s" ldur q26, [x10, #" type xlBa xlBu type s" ]" line
  s" ldur q27, [x10, #" type xhBa xhBu type s" ]" line
  s" movi v20.4s, #0" line
  s" movi v28.4s, #0" line
  s" sdot v20.4s, v6.16b,  v18.16b" line
  s" sdot v28.4s, v16.16b, v26.16b" line
  s" sdot v20.4s, v7.16b,  v19.16b" line
  s" sdot v28.4s, v17.16b, v27.16b" line
  s" ldur h21, [x6, #"  type wdAa wdAu type s" ]" line
  s" ldur h22, [x10, #" type xdAa xdAu type s" ]" line
  s" ldur h29, [x6, #"  type wdBa wdBu type s" ]" line
  s" ldur h30, [x10, #" type xdBa xdBu type s" ]" line
  s" scvtf v20.4s, v20.4s" line
  s" scvtf v28.4s, v28.4s" line
  s" fcvt s21, h21" line
  s" fcvt s22, h22" line
  s" fcvt s29, h29" line
  s" fcvt s30, h30" line
  s" fmul s21, s21, s22" line
  s" fmul s29, s29, s30" line
  s" fmla " type aAa aAu type s" .4s, v20.4s, v21.s[0]" line
  s" fmla " type aBa aBu type s" .4s, v28.4s, v29.s[0]" line ;

\ Emit single-row body: expects x6=w_row, x10=x_ptr, x11=nb (>0). Returns float in s0.
: emit-q8-1row-body ( prefix$ -- )
  { pa pu }
  s" movi v0.4s, #0" line
  s" cmp x11, #4" line
  s" b.lo " type pa pu type s" _t2" line
  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line
  s" movi v3.4s, #0" line
  pa pu type s" _k4:" line
  s" v0" s" v1"
  s" 0"  s" 2"  s" 18" s" 0"  s" 2"  s" 18"
  s" 34" s" 36" s" 52" s" 34" s" 36" s" 52"
  emit-q8-pair
  s" v2" s" v3"
  s" 68"  s" 70"  s" 86"  s" 68"  s" 70"  s" 86"
  s" 102" s" 104" s" 120" s" 102" s" 104" s" 120"
  emit-q8-pair
  s" add x6,  x6,  #136" line
  s" add x10, x10, #136" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs " type pa pu type s" _k4" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" cbz x11, " type pa pu type s" _red" line
  pa pu type s" _t2:" line
  s" cmp x11, #2" line
  s" b.lo " type pa pu type s" _t1" line
  s" movi v1.4s, #0" line
  s" v0" s" v1"
  s" 0"  s" 2"  s" 18" s" 0"  s" 2"  s" 18"
  s" 34" s" 36" s" 52" s" 34" s" 36" s" 52"
  emit-q8-pair
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" add x6,  x6,  #68" line
  s" add x10, x10, #68" line
  s" sub x11, x11, #2" line
  s" cbz x11, " type pa pu type s" _red" line
  pa pu type s" _t1:" line
  s" v0" s" 0" s" 2" s" 18" s" 0" s" 2" s" 18" emit-q8-1blk
  pa pu type s" _red:" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" faddp s0, v0.2s" line ;

: emit-q8-1row-loop ( prefix$ -- )
  { pa pu }
  pa pu type s" _row1:" line
  s" mov x6, x0" line
  s" add x0, x0, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  pa pu emit-q8-1row-body
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _row1" line ;

\ GEMV prologue: x0=W, x1=x, x2=y, x3=M, x4=K -> x4=nb, x5=nb*34
: emit-q8-prologue ( sym$ prefix$ -- )
  { sa su pa pu }
  s" .p2align 4" line
  s" .globl " type sa su line
  sa su type s" :" line
  s" cbz x3, " type pa pu type s" _done" line
  s" lsr x4, x4, #5" line
  s" cbz x4, " type pa pu type s" _zero" line
  s" lsl x5, x4, #5" line
  s" add x5, x5, x4, lsl #1" line ;

: emit-q8-epilogue ( prefix$ -- )
  { pa pu }
  pa pu type s" _done:" line
  s" ret" line
  pa pu type s" _zero:" line
  s" str wzr, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _zero" line
  s" ret" line ;

\ ---------------------------------------------------------------------------
\ Shared-x fused multi-row building block (for fused2 and fused4)
\ Assumes shared x block already loaded: v16=x_lo, v17=x_hi, s18=d_x
\ ---------------------------------------------------------------------------

: emit-q8-shared-row ( rowreg$ acc$ wdoff$ wlo$ whi$ -- )
  { ra ru aa au wda wdu wla wlu wha whu }
  s" ldur q6, [" type ra ru type s" , #" type wla wlu type s" ]" line
  s" ldur q7, [" type ra ru type s" , #" type wha whu type s" ]" line
  s" movi v20.4s, #0" line
  s" sdot v20.4s, v6.16b, v16.16b" line
  s" sdot v20.4s, v7.16b, v17.16b" line
  s" ldur h21, [" type ra ru type s" , #" type wda wdu type s" ]" line
  s" scvtf v20.4s, v20.4s" line
  s" fcvt s21, h21" line
  s" fmul s21, s21, s18" line
  s" fmla " type aa au type s" .4s, v20.4s, v21.s[0]" line ;

: emit-q8-load-x ( xdoff$ xlo$ xhi$ -- )
  { xda xdu xla xlu xha xhu }
  s" ldur h18, [x10, #" type xda xdu type s" ]" line
  s" ldur q16, [x10, #" type xla xlu type s" ]" line
  s" ldur q17, [x10, #" type xha xhu type s" ]" line
  s" fcvt s18, h18" line ;

\ ---------------------------------------------------------------------------
\ Emit complete assembly file
\ ---------------------------------------------------------------------------

: emit-all ( -- )
  s" .text" line

  \ 1. Single-vector dot product: float dot_q8_0_q8_0_forth_neon(w, x, n)
  s" .p2align 4" line
  s" .globl _dot_q8_0_q8_0_forth_neon" line
  s" _dot_q8_0_q8_0_forth_neon:" line
  s" lsr x11, x2, #5" line
  s" movi v0.4s, #0" line
  s" cbz x11, Ldot_done" line
  s" mov x6, x0" line
  s" mov x10, x1" line
  s" Ldot" emit-q8-1row-body
  s" Ldot_done:" line
  s" ret" line

  \ 2. GEMV rowloop
  s" _gemv_q8_0_q8_0_forth_rowloop" s" Lrl" emit-q8-prologue
  s" Lrl" emit-q8-1row-loop
  s" Lrl" emit-q8-epilogue

  \ 3. GEMV fused2 (2 rows share x loads; 2-block inner unroll with independent accumulators)
  s" _gemv_q8_0_q8_0_forth_fused2" s" Lf2" emit-q8-prologue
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
  s" cmp x11, #2" line
  s" b.lo Lf2_k1" line
  s" Lf2_k2:" line
  s" 0" s" 2" s" 18" emit-q8-load-x
  s" x6" s" v0" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" x7" s" v1" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" 34" s" 36" s" 52" emit-q8-load-x
  s" x6" s" v2" s" 34" s" 36" s" 52" emit-q8-shared-row
  s" x7" s" v3" s" 34" s" 36" s" 52" emit-q8-shared-row
  s" add x6,  x6,  #68" line
  s" add x7,  x7,  #68" line
  s" add x10, x10, #68" line
  s" sub x11, x11, #2" line
  s" cmp x11, #2" line
  s" b.hs Lf2_k2" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" fadd v1.4s, v1.4s, v3.4s" line
  s" cbz x11, Lf2_red" line
  s" Lf2_k1:" line
  s" 0" s" 2" s" 18" emit-q8-load-x
  s" x6" s" v0" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" x7" s" v1" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" Lf2_red:" line
  s" faddp v0.4s, v0.4s, v1.4s" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" str d0, [x2], #8" line
  s" sub x3, x3, #2" line
  s" cmp x3, #2" line
  s" b.hs Lf2_rows" line
  s" Lf2_tail:" line
  s" cbz x3, Lf2_done" line
  s" Lf2t" emit-q8-1row-loop
  s" Lf2" emit-q8-epilogue

  \ 4. GEMV fused4 (4 rows share x loads; 2-block inner unroll + 1-block tail)
  s" _gemv_q8_0_q8_0_forth_fused4" s" Lf4" emit-q8-prologue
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
  s" cmp x11, #2" line
  s" b.lo Lf4_k1" line
  s" Lf4_k2:" line
  s" 0" s" 2" s" 18" emit-q8-load-x
  s" x6" s" v0" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" x7" s" v1" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" x8" s" v2" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" x9" s" v3" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" 34" s" 36" s" 52" emit-q8-load-x
  s" x6" s" v0" s" 34" s" 36" s" 52" emit-q8-shared-row
  s" x7" s" v1" s" 34" s" 36" s" 52" emit-q8-shared-row
  s" x8" s" v2" s" 34" s" 36" s" 52" emit-q8-shared-row
  s" x9" s" v3" s" 34" s" 36" s" 52" emit-q8-shared-row
  s" add x6,  x6,  #68" line
  s" add x7,  x7,  #68" line
  s" add x8,  x8,  #68" line
  s" add x9,  x9,  #68" line
  s" add x10, x10, #68" line
  s" sub x11, x11, #2" line
  s" cmp x11, #2" line
  s" b.hs Lf4_k2" line
  s" cbz x11, Lf4_red" line
  s" Lf4_k1:" line
  s" 0" s" 2" s" 18" emit-q8-load-x
  s" x6" s" v0" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" x7" s" v1" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" x8" s" v2" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" x9" s" v3" s" 0" s" 2" s" 18" emit-q8-shared-row
  s" Lf4_red:" line
  s" faddp v0.4s, v0.4s, v1.4s" line
  s" faddp v2.4s, v2.4s, v3.4s" line
  s" faddp v0.4s, v0.4s, v2.4s" line
  s" str q0, [x2], #16" line
  s" sub x3, x3, #4" line
  s" cmp x3, #4" line
  s" b.hs Lf4_rows" line
  s" Lf4_tail:" line
  s" cbz x3, Lf4_done" line
  s" Lf4t" emit-q8-1row-loop
  s" Lf4" emit-q8-epilogue ;

emit-all bye
