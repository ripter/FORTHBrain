\ Forth-authored AArch64 NEON+SDOT Q4_0 x Q8_0 dot product, emitted as Apple assembly (AOT, not JIT).
\ ABI: float dot_q4_0_q8_0_forth_neon(const void *x, const void *y, size_t n)
\   x0 = pointer to block_q4_0 array (18 bytes/block: fp16 d, uint8 qs[16])
\   x1 = pointer to block_q8_0 array (34 bytes/block: fp16 d, int8  qs[32])
\   x2 = n (logical elements, n >= 0 and n % 32 == 0)
\   s0 = FP32 dot product result
\
\ Uses ONLY caller-saved registers: x0-x2, v0-v7, v16-v31. No stack frame or callee-saved spills.
\ Strategy:
\   - 4-block unrolled main loop with 4 independent FP32 vector accumulators (v0..v3)
\   - Low nibbles: AND 0x0F + ADD (-8)
\   - High nibbles: MOVI (-8) + USRA #4 (unsigned shift right by 4 and accumulate into -8)
\   - Integer dot product: ARMv8.2 SDOT (sdot vD.4s, vN.16b, vM.16b)
\   - FP16 scale conversion: hardware FCVT s, h (or vector FCVTL), FP32 multiply, FMLA by lane
\   - 1-block NEON+SDOT tail loop for remaining 1..3 blocks (no scalar fallback)

: line ( c-addr u -- ) type cr ;

\ Emit one block's decode + SDOT + scale + FMLA inside the 4-block unrolled loop.
\ Parameters are explicit register names and byte offsets authored in Forth.
: emit-block ( acc$ xoff$ xdoff$ ylo$ yhi$ ydoff$ -- )
  { acc-a acc-u xoff-a xoff-u xdoff-a xdoff-u ylo-a ylo-u yhi-a yhi-u ydoff-a ydoff-u }
  s" ldur q6, [x0, #" type xoff-a xoff-u type s" ]" line
  s" movi v17.16b, #0xf8" line
  s" ldur q18, [x1, #" type ylo-a ylo-u type s" ]" line
  s" ldur q19, [x1, #" type yhi-a yhi-u type s" ]" line
  s" and v16.16b, v6.16b, v4.16b" line
  s" usra v17.16b, v6.16b, #4" line
  s" add v16.16b, v16.16b, v5.16b" line
  s" movi v20.4s, #0" line
  s" sdot v20.4s, v16.16b, v18.16b" line
  s" sdot v20.4s, v17.16b, v19.16b" line
  s" ldur h21, [x0, #" type xdoff-a xdoff-u type s" ]" line
  s" ldur h22, [x1, #" type ydoff-a ydoff-u type s" ]" line
  s" scvtf v20.4s, v20.4s" line
  s" fcvt s21, h21" line
  s" fcvt s22, h22" line
  s" fmul s21, s21, s22" line
  s" fmla " type acc-a acc-u type s" .4s, v20.4s, v21.s[0]" line ;

\ Emit two interleaved blocks (A and B) simultaneously to maximize ILP on M3 Max execution pipes.
\ Uses v6/v7 for x loads, v16..v23 for block A, v24..v31 for block B (all caller-saved).
: emit-block-pair ( accA$ accB$ xA$ xdA$ yAlo$ yAhi$ ydA$ xB$ xdB$ yBlo$ yBhi$ ydB$ -- )
  { accA-a accA-u accB-a accB-u
    xA-a xA-u xdA-a xdA-u yAlo-a yAlo-u yAhi-a yAhi-u ydA-a ydA-u
    xB-a xB-u xdB-a xdB-u yBlo-a yBlo-u yBhi-a yBhi-u ydB-a ydB-u }
  \ Load both Q4_0 qs blocks and initialize -8 targets for USRA
  s" ldur q6, [x0, #" type xA-a xA-u type s" ]" line
  s" ldur q7, [x0, #" type xB-a xB-u type s" ]" line
  s" movi v17.16b, #0xf8" line
  s" movi v25.16b, #0xf8" line
  \ Load all 4 Q8_0 qs halves
  s" ldur q18, [x1, #" type yAlo-a yAlo-u type s" ]" line
  s" ldur q19, [x1, #" type yAhi-a yAhi-u type s" ]" line
  s" ldur q26, [x1, #" type yBlo-a yBlo-u type s" ]" line
  s" ldur q27, [x1, #" type yBhi-a yBhi-u type s" ]" line
  \ Unpack nibbles for both blocks
  s" and v16.16b, v6.16b, v4.16b" line
  s" usra v17.16b, v6.16b, #4" line
  s" and v24.16b, v7.16b, v4.16b" line
  s" usra v25.16b, v7.16b, #4" line
  s" add v16.16b, v16.16b, v5.16b" line
  s" add v24.16b, v24.16b, v5.16b" line
  \ Zero int32 dot accumulators and issue paired SDOTs
  s" movi v20.4s, #0" line
  s" movi v28.4s, #0" line
  s" sdot v20.4s, v16.16b, v18.16b" line
  s" sdot v28.4s, v24.16b, v26.16b" line
  s" sdot v20.4s, v17.16b, v19.16b" line
  s" sdot v28.4s, v25.16b, v27.16b" line
  \ Load and convert FP16 scales for both blocks
  s" ldur h21, [x0, #" type xdA-a xdA-u type s" ]" line
  s" ldur h22, [x1, #" type ydA-a ydA-u type s" ]" line
  s" ldur h29, [x0, #" type xdB-a xdB-u type s" ]" line
  s" ldur h30, [x1, #" type ydB-a ydB-u type s" ]" line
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

: emit-kernel ( -- )
  s" .text" line
  s" .p2align 4" line
  s" .globl _dot_q4_0_q8_0_forth_neon" line
  s" _dot_q4_0_q8_0_forth_neon:" line
  s" lsr x2, x2, #5" line
  s" movi v0.4s, #0" line
  s" cbz x2, Ldone" line
  s" movi v4.16b, #0x0f" line
  s" movi v5.16b, #0xf8" line
  s" cmp x2, #4" line
  s" b.lo Ltail_check2" line
  s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line
  s" movi v3.4s, #0" line
  s" Lloop4:" line
  s" v0" s" v1"
  s" 2"  s" 0"  s" 2"  s" 18" s" 0"
  s" 20" s" 18" s" 36" s" 52" s" 34"
  emit-block-pair
  s" v2" s" v3"
  s" 38" s" 36" s" 70"  s" 86"  s" 68"
  s" 56" s" 54" s" 104" s" 120" s" 102"
  emit-block-pair
  s" add x0, x0, #72" line
  s" add x1, x1, #136" line
  s" sub x2, x2, #4" line
  s" cmp x2, #4" line
  s" b.hs Lloop4" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" cbz x2, Lreduce" line
  s" Ltail_check2:" line
  s" cmp x2, #2" line
  s" b.lo Ltail1" line
  s" movi v1.4s, #0" line
  s" v0" s" v1"
  s" 2"  s" 0"  s" 2"  s" 18" s" 0"
  s" 20" s" 18" s" 36" s" 52" s" 34"
  emit-block-pair
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" add x0, x0, #36" line
  s" add x1, x1, #68" line
  s" sub x2, x2, #2" line
  s" cbz x2, Lreduce" line
  s" Ltail1:" line
  s" v0" s" 2" s" 0" s" 2" s" 18" s" 0" emit-block
  s" Lreduce:" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" faddp s0, v0.2s" line
  s" Ldone:" line
  s" ret" line ;

emit-kernel bye
