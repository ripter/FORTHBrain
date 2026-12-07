\ FORTHBrain R002 — Experimental Forth-Authored ARM64 NEON BF16/FP16 GEMV Kernels
\ Emitted ahead-of-time as Apple ARM64 assembly. Parameterized by `bf16?`.
\ Preserves IEEE binary64 accumulation contracts (`fmla.2d`, single rounding `fcvtn` at row end).
\ Never modifies production defaults; compiled into build/r002/ for isolated research.
\
\ Exports (prefixed `_r002_bf16_` or `_r002_f16_` via sym-prefix$):
\   1. <pfx>f2_pw          (W, x, y, M, K) - 2 rows x 4 accs, stack pre-widened x_f64, ldur W (0-byte diff vs fused2)
\   2. <pfx>f2_pw_ldnp     (W, x, y, M, K) - 2 rows x 4 accs, stack pre-widened x_f64, ldnp W (0-byte diff vs fused2)
\   3. <pfx>f4_acc4_pw     (W, x, y, M, K) - 4 rows x 4 accs (16 v.2d), stack pre-widened x_f64 (0-byte diff vs fused2)
\   4. <pfx>row1_4acc_pw_ldnp (W, x, y, M, K) - 1 row x 4 accs, stack pre-widened x_f64, ldnp W (0-byte diff vs fused2 for even M or K%16<8)
\   5. <pfx>row1_8acc_pw_ldnp (W, x, y, M, K) - 1 row x 8 accs (v0..v7), stack pre-widened x_f64, ldnp W (binary64 contract)

: line ( c-addr u -- ) type cr ;

\ Save callee-saved x19..x22, d8..d15 (96 bytes, 16-byte aligned).
: emit-save-regs ( -- )
  s" sub sp, sp, #96" line
  s" stp x19, x20, [sp, #0]" line
  s" stp x21, x22, [sp, #16]" line
  s" stp d8,  d9,  [sp, #32]" line
  s" stp d10, d11, [sp, #48]" line
  s" stp d12, d13, [sp, #64]" line
  s" stp d14, d15, [sp, #80]" line ;

: emit-restore-regs ( -- )
  s" ldp x19, x20, [sp, #0]" line
  s" ldp x21, x22, [sp, #16]" line
  s" ldp d8,  d9,  [sp, #32]" line
  s" ldp d10, d11, [sp, #48]" line
  s" ldp d12, d13, [sp, #64]" line
  s" ldp d14, d15, [sp, #80]" line
  s" add sp, sp, #96" line ;

\ Pre-widen x[0..K-1] (x1=src f32, x4=K <= 8192) into 65536 B stack buffer (x19=x_f64, x20=saved sp).
\ Probes every 16 KiB Apple page to obey macOS stack guard-page rules.
: emit-prewiden-x ( pa pu -- )
  { pa pu }
  s" mov x20, sp" line
  s" sub sp, sp, #16384" line  s" str xzr, [sp]" line
  s" sub sp, sp, #16384" line  s" str xzr, [sp]" line
  s" sub sp, sp, #16384" line  s" str xzr, [sp]" line
  s" sub sp, sp, #16384" line  s" str xzr, [sp]" line
  s" mov x19, sp" line
  s" mov x10, x1" line
  s" mov x12, x19" line
  s" mov x11, x4" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _pw_tail" line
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
  pa pu type s" _pw_tail:" line
  s" cbz x11, " type pa pu type s" _pw_done" line
  pa pu type s" _pw1:" line
  s" ldr s16, [x10], #4" line
  s" fcvt d16, s16" line
  s" str d16, [x12], #8" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _pw1" line
  pa pu type s" _pw_done:" line ;

\ Widen 8 u16 weights in wreg$ into v26..v29.2d and FMA against x_f64 in v16..v19.2d
: emit-u16-widen8-fma4-x16 ( bf16? wreg$ a0$ a1$ a2$ a3$ -- )
  { bf16? wa wu a0a a0u a1a a1u a2a a2u a3a a3u }
  bf16? if
    s" shll   v24.4s, " type wa wu type s" .4h, #16" line
    s" shll2  v25.4s, " type wa wu type s" .8h, #16" line
  else
    s" fcvtl  v24.4s, " type wa wu type s" .4h" line
    s" fcvtl2 v25.4s, " type wa wu type s" .8h" line
  then
  s" fcvtl  v26.2d, v24.2s" line
  s" fcvtl2 v27.2d, v24.4s" line
  s" fcvtl  v28.2d, v25.2s" line
  s" fcvtl2 v29.2d, v25.4s" line
  s" fmla " type a0a a0u type s" .2d, v26.2d, v16.2d" line
  s" fmla " type a1a a1u type s" .2d, v27.2d, v17.2d" line
  s" fmla " type a2a a2u type s" .2d, v28.2d, v18.2d" line
  s" fmla " type a3a a3u type s" .2d, v29.2d, v19.2d" line ;

\ Load 8 pre-widened f64 activations from [x10, #off] into v16..v19.2d
: emit-load-x8-pw ( off0$ off32$ -- )
  { o0a o0u o1a o1u }
  s" ldp q16, q17, [x10, #" type o0a o0u type s" ]" line
  s" ldp q18, q19, [x10, #" type o1a o1u type s" ]" line ;

\ Load 8 f32 activations from [x10, #off0, #off16] and widen to v16..v19.2d (for K>8192 fallback)
: emit-load-x8-f32-to-16 ( off0$ off16$ -- )
  { o0a o0u o1a o1u }
  s" ldur q22, [x10, #" type o0a o0u type s" ]" line
  s" ldur q23, [x10, #" type o1a o1u type s" ]" line
  s" fcvtl  v16.2d, v22.2s" line
  s" fcvtl2 v17.2d, v22.4s" line
  s" fcvtl  v18.2d, v23.2s" line
  s" fcvtl2 v19.2d, v23.4s" line ;

\ Scalar 1-element BF16/FP16 tail load into d4 (uses w12, s4, d4)
: emit-load-w1-d4 ( bf16? reg$ -- )
  { bf16? ra ru }
  bf16? if
    s" ldrh w12, [" type ra ru type s" ], #2" line
    s" lsl  w12, w12, #16" line
    s" fmov s4,  w12" line
    s" fcvt d4,  s4" line
  else
    s" ldr  h4,  [" type ra ru type s" ], #2" line
    s" fcvt s4,  h4" line
    s" fcvt d4,  s4" line
  then ;

\ 2-row scalar tail load w0, w1 into v20.2d (uses w12, w13, v20, v22)
: emit-load-w2-v20 ( bf16? r0$ r1$ -- )
  { bf16? r0a r0u r1a r1u }
  bf16? if
    s" ldrh w12, [" type r0a r0u type s" ], #2" line
    s" ldrh w13, [" type r1a r1u type s" ], #2" line
    s" lsl  w12, w12, #16" line
    s" lsl  w13, w13, #16" line
    s" fmov s20, w12" line
    s" fmov s22, w13" line
  else
    s" ldr  h20, [" type r0a r0u type s" ], #2" line
    s" ldr  h22, [" type r1a r1u type s" ], #2" line
    s" fcvt s20, h20" line
    s" fcvt s22, h22" line
  then
  s" ins  v20.s[1], v22.s[0]" line
  s" fcvtl v20.2d, v20.2s" line ;

\ Standard single-row tail (exact match to Lf2t in generate-bf16.fs, using x_ptr=x19 if pw? else x1)
: emit-1row-tail ( bf16? pw? pa pu -- )
  { bf16? pw? pa pu }
  pa pu type s" _row1:" line
  s" mov x6, x0" line
  s" add x0, x0, x5" line
  pw? if s" mov x10, x19" else s" mov x10, x1" then line
  s" mov x11, x4" line
  s" movi v0.2d, #0" line
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _r1_lt16" line
  s" movi v1.2d, #0" line  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  pa pu type s" _r1_k16:" line
  pw? if
    s" 0" s" 32" emit-load-x8-pw
    s" ldur q20, [x6, #0]" line
    bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
    s" 64" s" 96" emit-load-x8-pw
    s" ldur q20, [x6, #16]" line
    bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
    s" add x6,  x6,  #32" line
    s" add x10, x10, #128" line
  else
    s" 0" s" 16" emit-load-x8-f32-to-16
    s" ldur q20, [x6, #0]" line
    bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
    s" 32" s" 48" emit-load-x8-f32-to-16
    s" ldur q20, [x6, #16]" line
    bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
    s" add x6,  x6,  #32" line
    s" add x10, x10, #64" line
  then
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _r1_k16" line
  s" fadd v0.2d, v0.2d, v1.2d" line
  s" fadd v2.2d, v2.2d, v3.2d" line
  s" fadd v0.2d, v0.2d, v2.2d" line
  pa pu type s" _r1_lt16:" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _r1_red" line
  pw? if
    s" 0" s" 32" emit-load-x8-pw
    s" ldur q20, [x6, #0]" line
    bf16? s" v20" s" v0" s" v0" s" v0" s" v0" emit-u16-widen8-fma4-x16
    s" add x6,  x6,  #16" line
    s" add x10, x10, #64" line
  else
    s" 0" s" 16" emit-load-x8-f32-to-16
    s" ldur q20, [x6, #0]" line
    bf16? s" v20" s" v0" s" v0" s" v0" s" v0" emit-u16-widen8-fma4-x16
    s" add x6,  x6,  #16" line
    s" add x10, x10, #32" line
  then
  s" sub x11, x11, #8" line
  pa pu type s" _r1_red:" line
  s" faddp d0, v0.2d" line
  s" cbz x11, " type pa pu type s" _r1_fin" line
  pa pu type s" _r1_k1:" line
  bf16? s" x6" emit-load-w1-d4
  pw? if
    s" ldr d5, [x10], #8" line
  else
    s" ldr s5, [x10], #4" line
    s" fcvt d5, s5" line
  then
  s" fmadd d0, d4, d5, d0" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _r1_k1" line
  pa pu type s" _r1_fin:" line
  s" fcvt s0, d0" line
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _row1" line ;

: emit-prologue-common ( sym$ pa pu -- )
  { sa su pa pu }
  s" .p2align 4" line
  s" .globl " type sa su line
  sa su type s" :" line
  s" cbz x3, " type pa pu type s" _ret_early" line
  s" cbz x4, " type pa pu type s" _zero" line
  s" lsl x5, x4, #1" line ;

: emit-epilogue-common ( pa pu -- )
  { pa pu }
  pa pu type s" _ret_early:" line
  s" ret" line
  pa pu type s" _zero:" line
  s" str wzr, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _zero" line
  s" ret" line ;

\ ===========================================================================
\ Kernel 1 & 2: f2_pw (ldnp? = false) and f2_pw_ldnp (ldnp? = true)
\ Exact 4-acc binary64 tree matching fused2 (0-byte diff for all M, K).
\ ===========================================================================
: emit-f2-pw-clean ( bf16? ldnp? sym$ pa pu -- )
  { bf16? ldnp? sa su pa pu }
  sa su pa pu emit-prologue-common
  emit-save-regs
  s" cmp x4, #8192" line
  s" b.hi " type pa pu type s" _fb" line
  pa pu emit-prewiden-x

  s" cmp x3, #2" line
  s" b.lo " type pa pu type s" _tail" line
  pa pu type s" _rows:" line
  s" mov x6, x0" line
  s" add x7, x6, x5" line
  s" add x0, x7, x5" line
  s" mov x10, x19" line
  s" mov x11, x4" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line
  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  s" movi v4.2d, #0" line  s" movi v5.2d, #0" line
  s" movi v6.2d, #0" line  s" movi v7.2d, #0" line
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _lt16" line
  pa pu type s" _k16:" line
  s" 0" s" 32" emit-load-x8-pw
  ldnp? if
    s" ldnp q20, q21, [x6]" line
    s" ldnp q22, q23, [x7]" line
  else
    s" ldp q20, q21, [x6, #0]" line
    s" ldp q22, q23, [x7, #0]" line
  then
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  bf16? s" v22" s" v4" s" v5" s" v6" s" v7" emit-u16-widen8-fma4-x16
  s" 64" s" 96" emit-load-x8-pw
  bf16? s" v21" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  bf16? s" v23" s" v4" s" v5" s" v6" s" v7" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #32" line
  s" add x7,  x7,  #32" line
  s" add x10, x10, #128" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _k16" line
  pa pu type s" _lt16:" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _red" line
  s" 0" s" 32" emit-load-x8-pw
  s" ldur q20, [x6, #0]" line
  s" ldur q22, [x7, #0]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  bf16? s" v22" s" v4" s" v5" s" v6" s" v7" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #16" line
  s" add x7,  x7,  #16" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #8" line
  pa pu type s" _red:" line
  s" fadd v0.2d, v0.2d, v1.2d" line
  s" fadd v2.2d, v2.2d, v3.2d" line
  s" fadd v0.2d, v0.2d, v2.2d" line
  s" fadd v4.2d, v4.2d, v5.2d" line
  s" fadd v6.2d, v6.2d, v7.2d" line
  s" fadd v4.2d, v4.2d, v6.2d" line
  s" faddp v0.2d, v0.2d, v4.2d" line
  s" cbz x11, " type pa pu type s" _store" line
  pa pu type s" _k1:" line
  s" ldr d16, [x10], #8" line
  bf16? s" x6" s" x7" emit-load-w2-v20
  s" fmla v0.2d, v20.2d, v16.d[0]" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _k1" line
  pa pu type s" _store:" line
  s" fcvtn v0.2s, v0.2d" line
  s" str d0, [x2], #8" line
  s" sub x3, x3, #2" line
  s" cmp x3, #2" line
  s" b.hs " type pa pu type s" _rows" line
  pa pu type s" _tail:" line
  s" cbz x3, " type pa pu type s" _done" line
  bf16? true pa pu emit-1row-tail
  pa pu type s" _done:" line
  s" mov sp, x20" line
  emit-restore-regs
  s" ret" line

  pa pu type s" _fb:" line
  sa su type s" _fb_entry:" line
  \ 1-row non-prewidened loop with distinct label suffix via 'fb'
  s" mov x6, x0" line
  s" add x0, x0, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.2d, #0" line
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _fb_lt16" line
  s" movi v1.2d, #0" line  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  pa pu type s" _fb_k16:" line
  s" 0" s" 16" emit-load-x8-f32-to-16
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  s" 32" s" 48" emit-load-x8-f32-to-16
  s" ldur q20, [x6, #16]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #32" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _fb_k16" line
  s" fadd v0.2d, v0.2d, v1.2d" line
  s" fadd v2.2d, v2.2d, v3.2d" line
  s" fadd v0.2d, v0.2d, v2.2d" line
  pa pu type s" _fb_lt16:" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _fb_red" line
  s" 0" s" 16" emit-load-x8-f32-to-16
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v0" s" v0" s" v0" s" v0" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #16" line
  s" add x10, x10, #32" line
  s" sub x11, x11, #8" line
  pa pu type s" _fb_red:" line
  s" faddp d0, v0.2d" line
  s" cbz x11, " type pa pu type s" _fb_fin" line
  pa pu type s" _fb_k1:" line
  bf16? s" x6" emit-load-w1-d4
  s" ldr s5, [x10], #4" line  s" fcvt d5, s5" line
  s" fmadd d0, d4, d5, d0" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _fb_k1" line
  pa pu type s" _fb_fin:" line
  s" fcvt s0, d0" line
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type sa su type s" _fb_entry" line
  emit-restore-regs
  s" ret" line
  pa pu emit-epilogue-common ;

\ ===========================================================================
\ Kernel 3: f4_acc4_pw (4 rows x 4 independent v.2d accumulators = v0..v15)
\ Exact 4-acc binary64 tree matching fused2 (handles M%4 via 2-row + 1-row tail).
\ ===========================================================================
: emit-f4-acc4-pw ( bf16? sym$ pa pu -- )
  { bf16? sa su pa pu }
  sa su pa pu emit-prologue-common
  emit-save-regs
  s" cmp x4, #8192" line
  s" b.hi " type pa pu type s" _fb" line
  pa pu emit-prewiden-x

  s" cmp x3, #4" line
  s" b.lo " type pa pu type s" _tail2" line
  pa pu type s" _rows4:" line
  s" mov x6, x0" line
  s" add x7, x6, x5" line
  s" add x8, x7, x5" line
  s" add x9, x8, x5" line
  s" add x0, x9, x5" line
  s" mov x10, x19" line
  s" mov x11, x4" line
  s" movi v0.2d,  #0" line  s" movi v1.2d,  #0" line  s" movi v2.2d,  #0" line  s" movi v3.2d,  #0" line
  s" movi v4.2d,  #0" line  s" movi v5.2d,  #0" line  s" movi v6.2d,  #0" line  s" movi v7.2d,  #0" line
  s" movi v8.2d,  #0" line  s" movi v9.2d,  #0" line  s" movi v10.2d, #0" line  s" movi v11.2d, #0" line
  s" movi v12.2d, #0" line  s" movi v13.2d, #0" line  s" movi v14.2d, #0" line  s" movi v15.2d, #0" line
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _lt16" line
  pa pu type s" _k16:" line
  \ First 8 elements across 4 rows
  s" 0" s" 32" emit-load-x8-pw
  s" ldur q20, [x6, #0]" line
  s" ldur q21, [x7, #0]" line
  s" ldur q22, [x8, #0]" line
  s" ldur q23, [x9, #0]" line
  bf16? s" v20" s" v0"  s" v1"  s" v2"  s" v3"  emit-u16-widen8-fma4-x16
  bf16? s" v21" s" v4"  s" v5"  s" v6"  s" v7"  emit-u16-widen8-fma4-x16
  bf16? s" v22" s" v8"  s" v9"  s" v10" s" v11" emit-u16-widen8-fma4-x16
  bf16? s" v23" s" v12" s" v13" s" v14" s" v15" emit-u16-widen8-fma4-x16
  \ Second 8 elements across 4 rows
  s" 64" s" 96" emit-load-x8-pw
  s" ldur q20, [x6, #16]" line
  s" ldur q21, [x7, #16]" line
  s" ldur q22, [x8, #16]" line
  s" ldur q23, [x9, #16]" line
  bf16? s" v20" s" v0"  s" v1"  s" v2"  s" v3"  emit-u16-widen8-fma4-x16
  bf16? s" v21" s" v4"  s" v5"  s" v6"  s" v7"  emit-u16-widen8-fma4-x16
  bf16? s" v22" s" v8"  s" v9"  s" v10" s" v11" emit-u16-widen8-fma4-x16
  bf16? s" v23" s" v12" s" v13" s" v14" s" v15" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #32" line
  s" add x7,  x7,  #32" line
  s" add x8,  x8,  #32" line
  s" add x9,  x9,  #32" line
  s" add x10, x10, #128" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _k16" line
  pa pu type s" _lt16:" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _red" line
  s" 0" s" 32" emit-load-x8-pw
  s" ldur q20, [x6, #0]" line
  s" ldur q21, [x7, #0]" line
  s" ldur q22, [x8, #0]" line
  s" ldur q23, [x9, #0]" line
  bf16? s" v20" s" v0"  s" v1"  s" v2"  s" v3"  emit-u16-widen8-fma4-x16
  bf16? s" v21" s" v4"  s" v5"  s" v6"  s" v7"  emit-u16-widen8-fma4-x16
  bf16? s" v22" s" v8"  s" v9"  s" v10" s" v11" emit-u16-widen8-fma4-x16
  bf16? s" v23" s" v12" s" v13" s" v14" s" v15" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #16" line
  s" add x7,  x7,  #16" line
  s" add x8,  x8,  #16" line
  s" add x9,  x9,  #16" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #8" line
  pa pu type s" _red:" line
  s" fadd v0.2d,  v0.2d,  v1.2d" line   s" fadd v2.2d,  v2.2d,  v3.2d" line   s" fadd v0.2d,  v0.2d,  v2.2d" line
  s" fadd v4.2d,  v4.2d,  v5.2d" line   s" fadd v6.2d,  v6.2d,  v7.2d" line   s" fadd v4.2d,  v4.2d,  v6.2d" line
  s" fadd v8.2d,  v8.2d,  v9.2d" line   s" fadd v10.2d, v10.2d, v11.2d" line  s" fadd v8.2d,  v8.2d,  v10.2d" line
  s" fadd v12.2d, v12.2d, v13.2d" line  s" fadd v14.2d, v14.2d, v15.2d" line  s" fadd v12.2d, v12.2d, v14.2d" line
  s" faddp v0.2d, v0.2d, v4.2d" line
  s" faddp v8.2d, v8.2d, v12.2d" line
  s" cbz x11, " type pa pu type s" _st4" line
  pa pu type s" _k1:" line
  s" ldr d16, [x10], #8" line
  bf16? s" x6" s" x7" emit-load-w2-v20
  s" fmla v0.2d, v20.2d, v16.d[0]" line
  bf16? s" x8" s" x9" emit-load-w2-v20
  s" fmla v8.2d, v20.2d, v16.d[0]" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _k1" line
  pa pu type s" _st4:" line
  s" fcvtn  v0.2s, v0.2d" line
  s" fcvtn2 v0.4s, v8.2d" line
  s" stur q0, [x2]" line
  s" add x2, x2, #16" line
  s" sub x3, x3, #4" line
  s" cmp x3, #4" line
  s" b.hs " type pa pu type s" _rows4" line

  \ 2-row tail (exact fused2 tree)
  pa pu type s" _tail2:" line
  s" cmp x3, #2" line
  s" b.lo " type pa pu type s" _tail1" line
  s" mov x6, x0" line
  s" add x7, x6, x5" line
  s" add x0, x7, x5" line
  s" mov x10, x19" line
  s" mov x11, x4" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  s" movi v4.2d, #0" line  s" movi v5.2d, #0" line  s" movi v6.2d, #0" line  s" movi v7.2d, #0" line
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _t2_lt16" line
  pa pu type s" _t2_k16:" line
  s" 0" s" 32" emit-load-x8-pw
  s" ldp q20, q21, [x6, #0]" line
  s" ldp q22, q23, [x7, #0]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  bf16? s" v22" s" v4" s" v5" s" v6" s" v7" emit-u16-widen8-fma4-x16
  s" 64" s" 96" emit-load-x8-pw
  bf16? s" v21" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  bf16? s" v23" s" v4" s" v5" s" v6" s" v7" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #32" line
  s" add x7,  x7,  #32" line
  s" add x10, x10, #128" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _t2_k16" line
  pa pu type s" _t2_lt16:" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _t2_red" line
  s" 0" s" 32" emit-load-x8-pw
  s" ldur q20, [x6, #0]" line
  s" ldur q22, [x7, #0]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  bf16? s" v22" s" v4" s" v5" s" v6" s" v7" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #16" line
  s" add x7,  x7,  #16" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #8" line
  pa pu type s" _t2_red:" line
  s" fadd v0.2d, v0.2d, v1.2d" line  s" fadd v2.2d, v2.2d, v3.2d" line  s" fadd v0.2d, v0.2d, v2.2d" line
  s" fadd v4.2d, v4.2d, v5.2d" line  s" fadd v6.2d, v6.2d, v7.2d" line  s" fadd v4.2d, v4.2d, v6.2d" line
  s" faddp v0.2d, v0.2d, v4.2d" line
  s" cbz x11, " type pa pu type s" _t2_st" line
  pa pu type s" _t2_k1:" line
  s" ldr d16, [x10], #8" line
  bf16? s" x6" s" x7" emit-load-w2-v20
  s" fmla v0.2d, v20.2d, v16.d[0]" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _t2_k1" line
  pa pu type s" _t2_st:" line
  s" fcvtn v0.2s, v0.2d" line
  s" str d0, [x2], #8" line
  s" sub x3, x3, #2" line

  pa pu type s" _tail1:" line
  s" cbz x3, " type pa pu type s" _done" line
  bf16? true pa pu emit-1row-tail
  pa pu type s" _done:" line
  s" mov sp, x20" line
  emit-restore-regs
  s" ret" line

  pa pu type s" _fb:" line
  sa su type s" _fb_entry:" line
  s" mov x6, x0" line
  s" add x0, x0, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.2d, #0" line
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _fb_lt16" line
  s" movi v1.2d, #0" line  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  pa pu type s" _fb_k16:" line
  s" 0" s" 16" emit-load-x8-f32-to-16
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  s" 32" s" 48" emit-load-x8-f32-to-16
  s" ldur q20, [x6, #16]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #32" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _fb_k16" line
  s" fadd v0.2d, v0.2d, v1.2d" line  s" fadd v2.2d, v2.2d, v3.2d" line  s" fadd v0.2d, v0.2d, v2.2d" line
  pa pu type s" _fb_lt16:" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _fb_red" line
  s" 0" s" 16" emit-load-x8-f32-to-16
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v0" s" v0" s" v0" s" v0" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #16" line
  s" add x10, x10, #32" line
  s" sub x11, x11, #8" line
  pa pu type s" _fb_red:" line
  s" faddp d0, v0.2d" line
  s" cbz x11, " type pa pu type s" _fb_fin" line
  pa pu type s" _fb_k1:" line
  bf16? s" x6" emit-load-w1-d4
  s" ldr s5, [x10], #4" line  s" fcvt d5, s5" line
  s" fmadd d0, d4, d5, d0" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _fb_k1" line
  pa pu type s" _fb_fin:" line
  s" fcvt s0, d0" line
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type sa su type s" _fb_entry" line
  emit-restore-regs
  s" ret" line
  pa pu emit-epilogue-common ;

\ ===========================================================================
\ Kernel 4 & 5: row1_4acc_pw_ldnp (8acc? = false) and row1_8acc_pw_ldnp (8acc? = true)
\ 1 contiguous row stream per core + ldnp W + pre-widened x_f64.
\ ===========================================================================
: emit-row1-pw-ldnp ( bf16? eightacc? sym$ pa pu -- )
  { bf16? acc8? sa su pa pu }
  sa su pa pu emit-prologue-common
  emit-save-regs
  s" cmp x4, #8192" line
  s" b.hi " type pa pu type s" _fb" line
  pa pu emit-prewiden-x

  pa pu type s" _row:" line
  s" mov x6, x0" line
  s" add x0, x0, x5" line
  s" mov x10, x19" line
  s" mov x11, x4" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line
  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  acc8? if
    s" movi v4.2d, #0" line  s" movi v5.2d, #0" line
    s" movi v6.2d, #0" line  s" movi v7.2d, #0" line
  then
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _lt16" line
  pa pu type s" _k16:" line
  s" 0" s" 32" emit-load-x8-pw
  s" ldnp q20, q21, [x6]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  s" 64" s" 96" emit-load-x8-pw
  acc8? if
    bf16? s" v21" s" v4" s" v5" s" v6" s" v7" emit-u16-widen8-fma4-x16
  else
    bf16? s" v21" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  then
  s" add x6,  x6,  #32" line
  s" add x10, x10, #128" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _k16" line
  acc8? if
    s" fadd v0.2d, v0.2d, v4.2d" line
    s" fadd v1.2d, v1.2d, v5.2d" line
    s" fadd v2.2d, v2.2d, v6.2d" line
    s" fadd v3.2d, v3.2d, v7.2d" line
  then
  pa pu type s" _lt16:" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _red" line
  s" 0" s" 32" emit-load-x8-pw
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #16" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #8" line
  pa pu type s" _red:" line
  s" fadd v0.2d, v0.2d, v1.2d" line
  s" fadd v2.2d, v2.2d, v3.2d" line
  s" fadd v0.2d, v0.2d, v2.2d" line
  s" faddp d0, v0.2d" line
  s" cbz x11, " type pa pu type s" _st" line
  pa pu type s" _k1:" line
  bf16? s" x6" emit-load-w1-d4
  s" ldr d5, [x10], #8" line
  s" fmadd d0, d4, d5, d0" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _k1" line
  pa pu type s" _st:" line
  s" fcvt s0, d0" line
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type pa pu type s" _row" line
  s" mov sp, x20" line
  emit-restore-regs
  s" ret" line

  pa pu type s" _fb:" line
  sa su type s" _fb_entry:" line
  s" mov x6, x0" line
  s" add x0, x0, x5" line
  s" mov x10, x1" line
  s" mov x11, x4" line
  s" movi v0.2d, #0" line  s" movi v1.2d, #0" line  s" movi v2.2d, #0" line  s" movi v3.2d, #0" line
  s" cmp x11, #16" line
  s" b.lo " type pa pu type s" _fb_lt16" line
  pa pu type s" _fb_k16:" line
  s" 0" s" 16" emit-load-x8-f32-to-16
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  s" 32" s" 48" emit-load-x8-f32-to-16
  s" ldur q20, [x6, #16]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #32" line
  s" add x10, x10, #64" line
  s" sub x11, x11, #16" line
  s" cmp x11, #16" line
  s" b.hs " type pa pu type s" _fb_k16" line
  pa pu type s" _fb_lt16:" line
  s" cmp x11, #8" line
  s" b.lo " type pa pu type s" _fb_red" line
  s" 0" s" 16" emit-load-x8-f32-to-16
  s" ldur q20, [x6, #0]" line
  bf16? s" v20" s" v0" s" v1" s" v2" s" v3" emit-u16-widen8-fma4-x16
  s" add x6,  x6,  #16" line
  s" add x10, x10, #32" line
  s" sub x11, x11, #8" line
  pa pu type s" _fb_red:" line
  s" fadd v0.2d, v0.2d, v1.2d" line  s" fadd v2.2d, v2.2d, v3.2d" line  s" fadd v0.2d, v0.2d, v2.2d" line
  s" faddp d0, v0.2d" line
  s" cbz x11, " type pa pu type s" _fb_fin" line
  pa pu type s" _fb_k1:" line
  bf16? s" x6" emit-load-w1-d4
  s" ldr s5, [x10], #4" line  s" fcvt d5, s5" line
  s" fmadd d0, d4, d5, d0" line
  s" subs x11, x11, #1" line
  s" b.ne " type pa pu type s" _fb_k1" line
  pa pu type s" _fb_fin:" line
  s" fcvt s0, d0" line
  s" str s0, [x2], #4" line
  s" subs x3, x3, #1" line
  s" b.ne " type sa su type s" _fb_entry" line
  emit-restore-regs
  s" ret" line
  pa pu emit-epilogue-common ;

: emit-u16-gemv-suite ( bf16? -- )
  { bf16? }
  s" .text" line
  bf16? if
    true  false s" _r002_bf16_f2_pw"          s" Lbf2pw"  emit-f2-pw-clean
    true  true  s" _r002_bf16_f2_pw_ldnp"     s" Lbf2ld"  emit-f2-pw-clean
    true        s" _r002_bf16_f4_acc4_pw"     s" Lbf4pw"  emit-f4-acc4-pw
    true  false s" _r002_bf16_row1_4acc_pw"   s" Lbr1a4"  emit-row1-pw-ldnp
    true  true  s" _r002_bf16_row1_8acc_pw"   s" Lbr1a8"  emit-row1-pw-ldnp
  else
    false false s" _r002_f16_f2_pw"           s" Lff2pw"  emit-f2-pw-clean
    false true  s" _r002_f16_f2_pw_ldnp"      s" Lff2ld"  emit-f2-pw-clean
    false       s" _r002_f16_f4_acc4_pw"      s" Lff4pw"  emit-f4-acc4-pw
    false false s" _r002_f16_row1_4acc_pw"    s" Lfr1a4"  emit-row1-pw-ldnp
    false true  s" _r002_f16_row1_8acc_pw"    s" Lfr1a8"  emit-row1-pw-ldnp
  then ;
