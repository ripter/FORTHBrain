\ FORTHBrain Experiment 009H.1 — Forth-Authored ARM64 NEON Gated DeltaNet + Conv
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Hardware requirements (verified on Apple M3 Max):
\   Baseline ARMv8.0-A AdvSIMD (fcvtl, fcvtl2, fcvtn, fcvtn2, fmla, faddp, fmadd,
\   fdiv, fsqrt, dup).  No SVE, SME, FHM, dot-product, or BF16 extension is used.
\   The convolution kernel calls the platform binary64 `exp` only to reproduce the
\   established portable SiLU contract; no other library call is made.
\
\ Numerical contract:
\   * Per-head state decay and the two matrix-vector reductions accumulate in IEEE
\     binary64, rounding once to binary32 at each state/output store.  Decay values
\     arrive as binary64 (`exp(g[h])`) so the portable reference is reproduced.
\   * The convolution accumulator and SiLU are binary64, rounded once to binary32.
\   * Dimensions, strides and buffers are explicit; no model names or 0.8B constants
\     appear in this file.
\
\ Exports:
\   void ssm_delta_f32_forth_neon(const float *state, const float *q,
\                                 const float *k, const float *v,
\                                 const double *decay, const float *beta,
\                                 float *out, const size_t *dims)
\     dims = { n_v, n_k, s_k }
\   void ssm_conv_f32_forth_neon (const float *x, const float *hist,
\                                 float *out, float *newhist,
\                                 const float *w, size_t conv_dim, size_t kernel)

: line ( c-addr u -- ) type cr ;

\ ---------------------------------------------------------------------------
\ ssm_delta_f32_forth_neon
\   x0=state x1=q x2=k x3=v x4=decay(f64) x5=beta x6=out x7=dims
\   dims[0]=n_v dims[1]=n_k dims[2]=s_k
\ ---------------------------------------------------------------------------
: emit-delta ( -- )
  s" .text" line

  \ --- prologue: capture dimensions before callee-saved spills ---
  s" .p2align 4" line
  s" .globl _ssm_delta_f32_forth_neon" line
  s" _ssm_delta_f32_forth_neon:" line
  s" stp x19, x20, [sp, #-16]!" line
  s" stp x21, x22, [sp, #-16]!" line
  s" stp x23, x24, [sp, #-16]!" line
  s" stp x25, x26, [sp, #-16]!" line
  s" stp x27, x28, [sp, #-16]!" line
  s" ldr x27, [x7, #0]" line            \ n_v
  s" ldr x26, [x7, #8]" line            \ n_k
  s" ldr x25, [x7, #16]" line           \ s_k

  \ scale = 1.0 / sqrt((double)s_k)
  s" scvtf d6, x25" line
  s" fsqrt d6, d6" line
  s" fmov d7, #1.0" line
  s" fdiv d6, d7, d6" line

  \ x0=state base, x1=q base, x2=k base, x3=v base, x4=decay, x5=beta, x6=out
  s" mov x19, #0" line                  \ head
  s" mov x28, #0" line                  \ hk = head mod n_k
  s" cmp x27, #0" line
  s" b.eq Ld_done" line
  s" cmp x25, #0" line
  s" b.eq Ld_done" line

  s" Ld_head:" line
  s" cmp x19, x27" line
  s" b.hs Ld_done" line

  \ sh = state + head * s_k*s_k*4
  s" mul x8, x25, x25" line
  s" lsl x8, x8, #2" line
  s" mul x9, x19, x8" line
  s" add x20, x0, x9" line
  \ vh = v + head*s_k*4 ; oh = out + head*s_k*4
  s" lsl x9, x25, #2" line
  s" mul x8, x19, x9" line
  s" add x23, x3, x8" line
  s" add x24, x6, x8" line
  \ qh/kh = q/k + hk*s_k*4
  s" mul x8, x28, x9" line
  s" add x21, x1, x8" line
  s" add x22, x2, x8" line
  \ decay broadcast, beta broadcast
  s" ldr d24, [x4, x19, lsl #3]" line
  s" dup v24.2d, v24.d[0]" line
  s" ldr s25, [x5, x19, lsl #2]" line
  s" fcvt d25, s25" line
  s" dup v25.2d, v25.d[0]" line

  \ ---------------- pass 1: decay + prediction ----------------
  s" mul x8, x25, x25" line
  s" lsl x8, x8, #2" line
  s" add x8, x20, x8" line               \ row_end
  s" mov x9, x20" line                   \ row ptr
  s" Ld_row1:" line
  s" cmp x9, x8" line
  s" b.hs Ld_row1_done" line
  s" movi v0.2d, #0" line
  s" movi v1.2d, #0" line
  s" movi v2.2d, #0" line                \ scalar tail accumulator (d2)
  s" mov x10, x22" line                  \ k cursor
  s" mov x11, x25" line                  \ remaining
  s" cmp x11, #4" line
  s" b.lo Ld_row1_tail" line
  s" Ld_row1_chunk:" line
  s" ldr q16, [x9]" line
  s" fcvtl v17.2d, v16.2s" line
  s" fcvtl2 v18.2d, v16.4s" line
  s" fmul v17.2d, v17.2d, v24.2d" line
  s" fmul v18.2d, v18.2d, v24.2d" line
  s" fcvtn v19.2s, v17.2d" line
  s" fcvtn2 v19.4s, v18.2d" line
  s" str q19, [x9], #16" line
  s" fcvtl v17.2d, v19.2s" line
  s" fcvtl2 v18.2d, v19.4s" line
  s" ldr q20, [x10], #16" line
  s" fcvtl v21.2d, v20.2s" line
  s" fcvtl2 v22.2d, v20.4s" line
  s" fmla v0.2d, v17.2d, v21.2d" line
  s" fmla v1.2d, v18.2d, v22.2d" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs Ld_row1_chunk" line
  s" Ld_row1_tail:" line
  s" cbz x11, Ld_row1_reduce" line
  s" Ld_row1_k1:" line
  s" ldr s16, [x9]" line
  s" fcvt d16, s16" line
  s" fmul d16, d16, d24" line
  s" fcvt s16, d16" line
  s" str s16, [x9], #4" line
  s" fcvt d16, s16" line
  s" ldr s17, [x10], #4" line
  s" fcvt d17, s17" line
  s" fmadd d2, d16, d17, d2" line
  s" subs x11, x11, #1" line
  s" b.ne Ld_row1_k1" line
  s" Ld_row1_reduce:" line
  s" fadd v0.2d, v0.2d, v1.2d" line
  s" faddp d0, v0.2d" line
  s" fadd d0, d0, d2" line
  \ delta = (v[row] - acc) * beta
  s" ldr s3, [x23], #4" line
  s" fcvt d3, s3" line
  s" fsub d0, d3, d0" line
  s" fmul d0, d0, d25" line
  s" fcvt s0, d0" line
  s" str s0, [x24], #4" line
  s" b Ld_row1" line
  s" Ld_row1_done:" line

  \ ---------------- pass 2: correction + output ----------------
  \ recompute oh base (x24 was advanced)
  s" lsl x9, x25, #2" line
  s" mul x8, x19, x9" line
  s" add x24, x6, x8" line
  s" mul x8, x25, x25" line
  s" lsl x8, x8, #2" line
  s" add x8, x20, x8" line
  s" mov x9, x20" line
  s" Ld_row2:" line
  s" cmp x9, x8" line
  s" b.hs Ld_row2_done" line
  s" ldr s26, [x24]" line
  s" fcvt d26, s26" line
  s" dup v26.2d, v26.d[0]" line
  s" movi v0.2d, #0" line
  s" movi v2.2d, #0" line
  s" movi v3.2d, #0" line                \ scalar tail accumulator (d3)
  s" mov x10, x22" line                  \ k cursor
  s" mov x11, x21" line                  \ q cursor
  s" mov x12, x25" line                  \ remaining
  s" cmp x12, #4" line
  s" b.lo Ld_row2_tail" line
  s" Ld_row2_chunk:" line
  s" ldr q16, [x9]" line
  s" fcvtl v17.2d, v16.2s" line
  s" fcvtl2 v18.2d, v16.4s" line
  s" ldr q20, [x10], #16" line
  s" fcvtl v21.2d, v20.2s" line
  s" fcvtl2 v22.2d, v20.4s" line
  s" fmla v17.2d, v26.2d, v21.2d" line
  s" fmla v18.2d, v26.2d, v22.2d" line
  s" fcvtn v19.2s, v17.2d" line
  s" fcvtn2 v19.4s, v18.2d" line
  s" str q19, [x9], #16" line
  s" fcvtl v17.2d, v19.2s" line
  s" fcvtl2 v18.2d, v19.4s" line
  s" ldr q30, [x11], #16" line
  s" fcvtl v31.2d, v30.2s" line
  s" fcvtl2 v27.2d, v30.4s" line
  s" fmla v0.2d, v17.2d, v31.2d" line
  s" fmla v2.2d, v18.2d, v27.2d" line
  s" sub x12, x12, #4" line
  s" cmp x12, #4" line
  s" b.hs Ld_row2_chunk" line
  s" Ld_row2_tail:" line
  s" cbz x12, Ld_row2_reduce" line
  s" Ld_row2_k1:" line
  s" ldr s16, [x9]" line
  s" fcvt d16, s16" line
  s" ldr s17, [x10], #4" line
  s" fcvt d17, s17" line
  s" fmadd d16, d26, d17, d16" line       \ corrected = row + delta*k
  s" fcvt s16, d16" line
  s" str s16, [x9], #4" line
  s" fcvt d16, s16" line
  s" ldr s17, [x11], #4" line
  s" fcvt d17, s17" line
  s" fmadd d3, d16, d17, d3" line
  s" subs x12, x12, #1" line
  s" b.ne Ld_row2_k1" line
  s" Ld_row2_reduce:" line
  s" fadd v0.2d, v0.2d, v2.2d" line
  s" faddp d0, v0.2d" line
  s" fadd d0, d0, d3" line
  s" fmul d0, d0, d6" line
  s" fcvt s0, d0" line
  s" str s0, [x24], #4" line
  s" b Ld_row2" line
  s" Ld_row2_done:" line

  \ advance head and hk (wrap)
  s" add x19, x19, #1" line
  s" add x28, x28, #1" line
  s" cmp x28, x26" line
  s" b.lo Ld_head" line
  s" mov x28, #0" line
  s" b Ld_head" line

  s" Ld_done:" line
  s" ldp x27, x28, [sp], #16" line
  s" ldp x25, x26, [sp], #16" line
  s" ldp x23, x24, [sp], #16" line
  s" ldp x21, x22, [sp], #16" line
  s" ldp x19, x20, [sp], #16" line
  s" ret" line ;

\ ---------------------------------------------------------------------------
\ ssm_conv_f32_forth_neon
\   x0=x x1=hist x2=out x3=newhist x4=w x5=conv_dim x6=kernel
\ ---------------------------------------------------------------------------
: emit-conv ( -- )
  s" .p2align 4" line
  s" .globl _ssm_conv_f32_forth_neon" line
  s" _ssm_conv_f32_forth_neon:" line
  s" stp x19, x20, [sp, #-16]!" line
  s" stp x21, x22, [sp, #-16]!" line
  s" stp x23, x24, [sp, #-16]!" line
  s" stp x25, x26, [sp, #-16]!" line
  s" stp x27, x28, [sp, #-16]!" line
  s" str x30, [sp, #-16]!" line
  s" str d8, [sp, #-16]!" line

  s" mov x19, #0" line                   \ channel
  s" mov x25, x5" line                   \ conv_dim
  s" mov x26, x6" line                   \ kernel
  s" sub x27, x26, #1" line              \ nh
  s" mov x20, x0" line                   \ x
  s" mov x21, x1" line                   \ hist
  s" mov x22, x2" line                   \ out
  s" mov x23, x3" line                   \ newhist
  s" mov x24, x4" line                   \ w
  s" cbz x25, Lc_done" line

  s" Lc_ch:" line
  s" cmp x19, x25" line
  s" b.hs Lc_done" line

  \ accumulator = sum_{t<nh} hist[t]*w[t]
  s" movi v0.2d, #0" line
  s" mov x11, x21" line                  \ hist cursor
  s" mov x12, x24" line                  \ w cursor
  s" mov x10, x27" line                  \ remaining taps
  s" cbz x10, Lc_notaps" line
  s" Lc_tap:" line
  s" ldr s1, [x11], #4" line
  s" fcvt d1, s1" line
  s" ldr s2, [x12], #4" line
  s" fcvt d2, s2" line
  s" fmadd d0, d1, d2, d0" line
  s" subs x10, x10, #1" line
  s" b.ne Lc_tap" line
  s" Lc_notaps:" line
  \ + x[ch] * w[nh]
  s" ldr s1, [x20]" line
  s" fcvt d1, s1" line
  s" ldr s2, [x12]" line
  s" fcvt d2, s2" line
  s" fmadd d0, d1, d2, d0" line
  \ SiLU from binary64 accumulator
  s" fmov d8, d0" line
  s" fneg d0, d8" line
  s" bl _exp" line
  \ x11 is caller-saved across the external exp call: restore the history
  \ cursor from the preserved base (x21) and tap count (x27).
  s" add x11, x21, x27, lsl #2" line
  s" fmov d1, #1.0" line
  s" fadd d0, d1, d0" line
  s" fdiv d0, d1, d0" line
  s" fmul d0, d0, d8" line
  s" fcvt s0, d0" line
  s" str s0, [x22], #4" line

  \ new history: [hist[1..nh-1], x[ch]]
  s" cbz x27, Lc_nohist" line
  s" sub x13, x11, x27, lsl #2" line     \ hist base
  s" add x14, x13, #4" line              \ &hist[1]
  s" mov x15, x23" line                  \ newhist cursor
  s" sub x10, x27, #1" line
  s" cbz x10, Lc_histlast" line
  s" Lc_histcopy:" line
  s" ldr s1, [x14], #4" line
  s" str s1, [x15], #4" line
  s" subs x10, x10, #1" line
  s" b.ne Lc_histcopy" line
  s" Lc_histlast:" line
  s" ldr s1, [x20]" line
  s" str s1, [x15]" line
  s" add x23, x23, x27, lsl #2" line
  s" Lc_nohist:" line

  \ advance channel state
  s" add x20, x20, #4" line
  s" add x21, x21, x27, lsl #2" line
  s" add x24, x24, x26, lsl #2" line
  s" add x19, x19, #1" line
  s" b Lc_ch" line

  s" Lc_done:" line
  s" ldr d8, [sp], #16" line
  s" ldr x30, [sp], #16" line
  s" ldp x27, x28, [sp], #16" line
  s" ldp x25, x26, [sp], #16" line
  s" ldp x23, x24, [sp], #16" line
  s" ldp x21, x22, [sp], #16" line
  s" ldp x19, x20, [sp], #16" line
  s" ret" line ;

emit-delta
emit-conv
bye
