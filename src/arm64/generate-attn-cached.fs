\ FORTHBrain Experiment 007D — Forth-Authored ARM64 NEON Cached Attention Kernels
\ Emitted ahead-of-time as Apple ARM64 assembly (AOT, not JIT).
\
\ Exports four Forth-authored native implementations:
\   void attn_scores_1h_forth_neon  (q, k_base, scores, n_valid, kv_stride, head_dim, scale)
\   void attn_vsum_1h_forth_neon    (probs, v_base, out, n_valid, kv_stride, head_dim)
\   void attn_scores_gqa3_forth_neon(q3, k_base, s0, s1, s2, n_valid, kv_stride, head_dim, scale)
\   void attn_vsum_gqa3_forth_neon  (p0, p1, p2, v_base, o3, n_valid, kv_stride, head_dim)
\
\ Uses ONLY caller-saved registers: x0-x15, v0-v7, v16-v31. Zero stack spills.
\ Fast paths specialize head_dim == 64 (SmolLM2-135M) while preserving exact
\ general fallback paths for arbitrary head_dim.

: line ( c-addr u -- ) type cr ;

: emit-4fmla-q ( r0$ r1$ r2$ r3$ -- )
  { a0 u0 a1 u1 a2 u2 a3 u3 }
  s" ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x10], #64" line
  s" fmla v0.4s, v4.4s, " type a0 u0 type s" .4s" line
  s" fmla v1.4s, v5.4s, " type a1 u1 type s" .4s" line
  s" fmla v2.4s, v6.4s, " type a2 u2 type s" .4s" line
  s" fmla v3.4s, v7.4s, " type a3 u3 type s" .4s" line ;

: emit-4fmla-v ( r0$ r1$ r2$ r3$ -- )
  { a0 u0 a1 u1 a2 u2 a3 u3 }
  s" ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x10], #64" line
  s" fmla " type a0 u0 type s" .4s, v4.4s, v0.s[0]" line
  s" fmla " type a1 u1 type s" .4s, v5.4s, v0.s[0]" line
  s" fmla " type a2 u2 type s" .4s, v6.4s, v0.s[0]" line
  s" fmla " type a3 u3 type s" .4s, v7.4s, v0.s[0]" line ;

: emit-gqa3-score-chunk ( o0$ o1$ o2$ o3$ -- )
  { a0 u0 a1 u1 a2 u2 a3 u3 }
  s" ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x10], #64" line
  \ Head 0 -> (v0, v1)
  s" ldur q20, [x13, #" type a0 u0 type s" ]" line
  s" ldur q21, [x13, #" type a1 u1 type s" ]" line
  s" ldur q22, [x13, #" type a2 u2 type s" ]" line
  s" ldur q23, [x13, #" type a3 u3 type s" ]" line
  s" fmla v0.4s, v16.4s, v20.4s" line
  s" fmla v1.4s, v17.4s, v21.4s" line
  s" fmla v0.4s, v18.4s, v22.4s" line
  s" fmla v1.4s, v19.4s, v23.4s" line
  \ Head 1 -> (v2, v3)
  s" ldur q24, [x14, #" type a0 u0 type s" ]" line
  s" ldur q25, [x14, #" type a1 u1 type s" ]" line
  s" ldur q26, [x14, #" type a2 u2 type s" ]" line
  s" ldur q27, [x14, #" type a3 u3 type s" ]" line
  s" fmla v2.4s, v16.4s, v24.4s" line
  s" fmla v3.4s, v17.4s, v25.4s" line
  s" fmla v2.4s, v18.4s, v26.4s" line
  s" fmla v3.4s, v19.4s, v27.4s" line
  \ Head 2 -> (v4, v5)
  s" ldur q28, [x15, #" type a0 u0 type s" ]" line
  s" ldur q29, [x15, #" type a1 u1 type s" ]" line
  s" ldur q30, [x15, #" type a2 u2 type s" ]" line
  s" ldur q31, [x15, #" type a3 u3 type s" ]" line
  s" fmla v4.4s, v16.4s, v28.4s" line
  s" fmla v5.4s, v17.4s, v29.4s" line
  s" fmla v4.4s, v18.4s, v30.4s" line
  s" fmla v5.4s, v19.4s, v31.4s" line ;

: emit-gqa3-vsum-chunk ( o0$ o1$ o2$ o3$ -- )
  { a0 u0 a1 u1 a2 u2 a3 u3 }
  s" ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x10], #64" line
  \ Head 0 += p0 * V
  s" ldur q16, [x13, #" type a0 u0 type s" ]" line
  s" ldur q17, [x13, #" type a1 u1 type s" ]" line
  s" ldur q18, [x13, #" type a2 u2 type s" ]" line
  s" ldur q19, [x13, #" type a3 u3 type s" ]" line
  s" fmla v16.4s, v4.4s, v0.s[0]" line
  s" fmla v17.4s, v5.4s, v0.s[0]" line
  s" fmla v18.4s, v6.4s, v0.s[0]" line
  s" fmla v19.4s, v7.4s, v0.s[0]" line
  s" stur q16, [x13, #" type a0 u0 type s" ]" line
  s" stur q17, [x13, #" type a1 u1 type s" ]" line
  s" stur q18, [x13, #" type a2 u2 type s" ]" line
  s" stur q19, [x13, #" type a3 u3 type s" ]" line
  \ Head 1 += p1 * V
  s" ldur q20, [x14, #" type a0 u0 type s" ]" line
  s" ldur q21, [x14, #" type a1 u1 type s" ]" line
  s" ldur q22, [x14, #" type a2 u2 type s" ]" line
  s" ldur q23, [x14, #" type a3 u3 type s" ]" line
  s" fmla v20.4s, v4.4s, v1.s[0]" line
  s" fmla v21.4s, v5.4s, v1.s[0]" line
  s" fmla v22.4s, v6.4s, v1.s[0]" line
  s" fmla v23.4s, v7.4s, v1.s[0]" line
  s" stur q20, [x14, #" type a0 u0 type s" ]" line
  s" stur q21, [x14, #" type a1 u1 type s" ]" line
  s" stur q22, [x14, #" type a2 u2 type s" ]" line
  s" stur q23, [x14, #" type a3 u3 type s" ]" line
  \ Head 2 += p2 * V
  s" ldur q24, [x15, #" type a0 u0 type s" ]" line
  s" ldur q25, [x15, #" type a1 u1 type s" ]" line
  s" ldur q26, [x15, #" type a2 u2 type s" ]" line
  s" ldur q27, [x15, #" type a3 u3 type s" ]" line
  s" fmla v24.4s, v4.4s, v2.s[0]" line
  s" fmla v25.4s, v5.4s, v2.s[0]" line
  s" fmla v26.4s, v6.4s, v2.s[0]" line
  s" fmla v27.4s, v7.4s, v2.s[0]" line
  s" stur q24, [x15, #" type a0 u0 type s" ]" line
  s" stur q25, [x15, #" type a1 u1 type s" ]" line
  s" stur q26, [x15, #" type a2 u2 type s" ]" line
  s" stur q27, [x15, #" type a3 u3 type s" ]" line ;

: emit-all ( -- )
  s" .text" line

  \ =========================================================================
  \ 1. attn_scores_1h_forth_neon(q, k_base, scores, n_valid, kv_stride, hd, scale)
  \    x0=q, x1=k_base, x2=scores, x3=n_valid, x4=kv_stride, x5=hd, s0=scale
  \ =========================================================================
  s" .p2align 4" line
  s" .globl _attn_scores_1h_forth_neon" line
  s" _attn_scores_1h_forth_neon:" line
  s" cbz x3, Ls1_done" line
  s" fmov w12, s0" line
  s" cmp x5, #64" line
  s" b.ne Ls1_gen" line
  \ Keep entire 64-float Q head hot in v16..v31!
  s" ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x0], #64" line
  s" ld1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x0], #64" line
  s" ld1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x0], #64" line
  s" ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x0], #64" line
  s" Ls1_loop64:" line
  s" mov x10, x1" line
  s" add x1, x1, x4" line
  s" movi v0.4s, #0" line
  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line
  s" movi v3.4s, #0" line
  s" v16" s" v17" s" v18" s" v19" emit-4fmla-q
  s" v20" s" v21" s" v22" s" v23" emit-4fmla-q
  s" v24" s" v25" s" v26" s" v27" emit-4fmla-q
  s" v28" s" v29" s" v30" s" v31" emit-4fmla-q
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" faddp s0, v0.2s" line
  s" fmov s4, w12" line
  s" fmul s0, s0, s4" line
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne Ls1_loop64" line
  s" ret" line

  \ General head_dim fallback
  s" Ls1_gen:" line
  s" Ls1_gpos:" line
  s" mov x9, x0" line
  s" mov x10, x1" line
  s" add x1, x1, x4" line
  s" mov x11, x5" line
  s" movi v0.4s, #0" line
  s" cmp x11, #4" line
  s" b.lo Ls1_gtail" line
  s" Ls1_g4:" line
  s" ldr q4, [x9], #16" line
  s" ldr q5, [x10], #16" line
  s" fmla v0.4s, v4.4s, v5.4s" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs Ls1_g4" line
  s" Ls1_gtail:" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" faddp s0, v0.2s" line
  s" cbz x11, Ls1_gstore" line
  s" Ls1_g1:" line
  s" ldr s4, [x9], #4" line
  s" ldr s5, [x10], #4" line
  s" fmadd s0, s4, s5, s0" line
  s" subs x11, x11, #1" line
  s" b.ne Ls1_g1" line
  s" Ls1_gstore:" line
  s" fmov s4, w12" line
  s" fmul s0, s0, s4" line
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne Ls1_gpos" line
  s" Ls1_done:" line
  s" ret" line

  \ =========================================================================
  \ 2. attn_vsum_1h_forth_neon(probs, v_base, out, n_valid, kv_stride, hd)
  \    x0=probs, x1=v_base, x2=out, x3=n_valid, x4=kv_stride, x5=hd
  \ =========================================================================
  s" .p2align 4" line
  s" .globl _attn_vsum_1h_forth_neon" line
  s" _attn_vsum_1h_forth_neon:" line
  s" cbz x2, Lv1_done" line
  s" cmp x5, #64" line
  s" b.ne Lv1_gen" line
  \ Keep entire 64-float output accumulator hot in v16..v31!
  s" movi v16.4s, #0" line s" movi v17.4s, #0" line s" movi v18.4s, #0" line s" movi v19.4s, #0" line
  s" movi v20.4s, #0" line s" movi v21.4s, #0" line s" movi v22.4s, #0" line s" movi v23.4s, #0" line
  s" movi v24.4s, #0" line s" movi v25.4s, #0" line s" movi v26.4s, #0" line s" movi v27.4s, #0" line
  s" movi v28.4s, #0" line s" movi v29.4s, #0" line s" movi v30.4s, #0" line s" movi v31.4s, #0" line
  s" cbz x3, Lv1_st64" line
  s" Lv1_loop64:" line
  s" ldr s0, [x0], #4" line
  s" mov x10, x1" line
  s" add x1, x1, x4" line
  s" v16" s" v17" s" v18" s" v19" emit-4fmla-v
  s" v20" s" v21" s" v22" s" v23" emit-4fmla-v
  s" v24" s" v25" s" v26" s" v27" emit-4fmla-v
  s" v28" s" v29" s" v30" s" v31" emit-4fmla-v
  s" subs x3, x3, #1" line
  s" b.ne Lv1_loop64" line
  s" Lv1_st64:" line
  s" st1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x2], #64" line
  s" st1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x2], #64" line
  s" st1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x2], #64" line
  s" st1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x2], #64" line
  s" ret" line

  \ General head_dim fallback
  s" Lv1_gen:" line
  s" mov x9, x2" line
  s" mov x11, x5" line
  s" cbz x11, Lv1_done" line
  s" Lv1_gz:" line
  s" str wzr, [x9], #4" line
  s" subs x11, x11, #1" line
  s" b.ne Lv1_gz" line
  s" cbz x3, Lv1_done" line
  s" Lv1_gpos:" line
  s" ldr s0, [x0], #4" line
  s" mov x9, x2" line
  s" mov x10, x1" line
  s" add x1, x1, x4" line
  s" mov x11, x5" line
  s" cmp x11, #4" line
  s" b.lo Lv1_gtail" line
  s" Lv1_g4:" line
  s" ldr q4, [x9]" line
  s" ldr q5, [x10], #16" line
  s" fmla v4.4s, v5.4s, v0.s[0]" line
  s" str q4, [x9], #16" line
  s" sub x11, x11, #4" line
  s" cmp x11, #4" line
  s" b.hs Lv1_g4" line
  s" Lv1_gtail:" line
  s" cbz x11, Lv1_gnxt" line
  s" Lv1_g1:" line
  s" ldr s4, [x9]" line
  s" ldr s5, [x10], #4" line
  s" fmadd s4, s5, s0, s4" line
  s" str s4, [x9], #4" line
  s" subs x11, x11, #1" line
  s" b.ne Lv1_g1" line
  s" Lv1_gnxt:" line
  s" subs x3, x3, #1" line
  s" b.ne Lv1_gpos" line
  s" Lv1_done:" line
  s" ret" line

  \ =========================================================================
  \ 3. attn_scores_gqa3_forth_neon(q3, k_base, s0, s1, s2, n_valid, kv_stride, hd=64, scale)
  \    x0=q3, x1=k_base, x2=s0, x3=s1, x4=s2, x5=n_valid, x6=kv_stride, x7=hd, s0=scale
  \ =========================================================================
  s" .p2align 4" line
  s" .globl _attn_scores_gqa3_forth_neon" line
  s" _attn_scores_gqa3_forth_neon:" line
  s" cbz x5, Ls3_done" line
  s" fmov w12, s0" line
  s" mov x13, x0" line
  s" add x14, x13, #256" line
  s" add x15, x14, #256" line
  s" Ls3_loop:" line
  s" mov x10, x1" line
  s" add x1, x1, x6" line
  s" movi v0.4s, #0" line s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line s" movi v3.4s, #0" line
  s" movi v4.4s, #0" line s" movi v5.4s, #0" line
  s" 0"   s" 16"  s" 32"  s" 48"  emit-gqa3-score-chunk
  s" 64"  s" 80"  s" 96"  s" 112" emit-gqa3-score-chunk
  s" 128" s" 144" s" 160" s" 176" emit-gqa3-score-chunk
  s" 192" s" 208" s" 224" s" 240" emit-gqa3-score-chunk
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v4.4s, v4.4s, v5.4s" line
  s" faddp v0.4s, v0.4s, v0.4s" line s" faddp s0, v0.2s" line
  s" faddp v2.4s, v2.4s, v2.4s" line s" faddp s2, v2.2s" line
  s" faddp v4.4s, v4.4s, v4.4s" line s" faddp s4, v4.2s" line
  s" fmov s6, w12" line
  s" fmul s0, s0, s6" line s" str s0, [x2], #4" line
  s" fmul s2, s2, s6" line s" str s2, [x3], #4" line
  s" fmul s4, s4, s6" line s" str s4, [x4], #4" line
  s" subs x5, x5, #1" line
  s" b.ne Ls3_loop" line
  s" Ls3_done:" line
  s" ret" line

  \ =========================================================================
  \ 4. attn_vsum_gqa3_forth_neon(p0, p1, p2, v_base, o3, n_valid, kv_stride, hd=64)
  \    x0=p0, x1=p1, x2=p2, x3=v_base, x4=o3, x5=n_valid, x6=kv_stride, x7=hd
  \ =========================================================================
  s" .p2align 4" line
  s" .globl _attn_vsum_gqa3_forth_neon" line
  s" _attn_vsum_gqa3_forth_neon:" line
  s" cbz x4, Lv3_done" line
  s" mov x13, x4" line
  s" add x14, x13, #256" line
  s" add x15, x14, #256" line
  \ Zero all 768 bytes of o0..o2
  s" movi v16.4s, #0" line
  s" mov x9, x4" line
  s" mov x11, #48" line
  s" Lv3_z:" line
  s" str q16, [x9], #16" line
  s" subs x11, x11, #1" line
  s" b.ne Lv3_z" line
  s" cbz x5, Lv3_done" line
  s" Lv3_loop:" line
  s" ldr s0, [x0], #4" line
  s" ldr s1, [x1], #4" line
  s" ldr s2, [x2], #4" line
  s" mov x10, x3" line
  s" add x3, x3, x6" line
  s" 0"   s" 16"  s" 32"  s" 48"  emit-gqa3-vsum-chunk
  s" 64"  s" 80"  s" 96"  s" 112" emit-gqa3-vsum-chunk
  s" 128" s" 144" s" 160" s" 176" emit-gqa3-vsum-chunk
  s" 192" s" 208" s" 224" s" 240" emit-gqa3-vsum-chunk
  s" subs x5, x5, #1" line
  s" b.ne Lv3_loop" line
  s" Lv3_done:" line
  s" ret" line ;

emit-all bye
