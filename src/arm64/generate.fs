\ Forth-authored AArch64 algorithm, emitted as Apple assembly (AOT, not JIT).
\ ABI: float dot_forth_neon(const float *x, const float *y, size_t n)
\ x0=x, x1=y, x2=n; s0=result. Uses only caller-saved x9 and v0-v7.
\ 16 elements per loop, 4 independent vector FMA accumulators.
: line ( c-addr u -- ) type cr ;
\ Keep instruction stream explicit rather than adding a generic assembler.
: emit-kernel
  s" .text" line s" .p2align 4" line s" .globl _dot_forth_neon" line
  s" _dot_forth_neon:" line
  s" movi v0.4s, #0" line s" movi v1.4s, #0" line
  s" movi v2.4s, #0" line s" movi v3.4s, #0" line
  s" cmp x2, #16" line s" b.lo Lreduce" line
  s" Lloop:" line
  s" ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x0], #64" line
  s" ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x1], #64" line
  s" fmla v0.4s, v4.4s, v16.4s" line
  s" fmla v1.4s, v5.4s, v17.4s" line
  s" fmla v2.4s, v6.4s, v18.4s" line
  s" fmla v3.4s, v7.4s, v19.4s" line
  s" sub x2, x2, #16" line
  s" cmp x2, #16" line s" b.hs Lloop" line
  s" Lreduce:" line
  s" fadd v0.4s, v0.4s, v1.4s" line
  s" fadd v2.4s, v2.4s, v3.4s" line
  s" fadd v0.4s, v0.4s, v2.4s" line
  s" faddp v0.4s, v0.4s, v0.4s" line
  s" faddp s0, v0.2s" line
  s" cbz x2, Ldone" line
  s" Ltail:" line
  s" ldr s4, [x0], #4" line
  s" ldr s5, [x1], #4" line
  s" fmul s4, s4, s5" line
  s" fadd s0, s0, s4" line
  s" subs x2, x2, #1" line s" b.ne Ltail" line
  s" Ldone:" line s" ret" line ;
emit-kernel bye
