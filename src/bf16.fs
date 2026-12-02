\ FORTHBrain Experiment 009D — portable BF16 numerical foundations.
\
\ BF16 is the high 16 bits of IEEE binary32. This file provides:
\   bf16>f32       ( u16 -- ) ( F: -- r )
\   f>bf16        ( F: r -- u16 )          round-to-nearest-even, quiet NaN
\   bf16-row>f32  ( src-u16 dst-f32 n -- )
\   dot-bf16-f32  ( x-u16 y-f32 n -- ) ( F: -- r )
\   gemv-bf16-f32 ( W-u16 x-f32 y-f32 M K -- )
\
\ All arithmetic is portable Forth. Dot accumulation uses the Gforth FP stack
\ (IEEE binary64); results are stored as binary32 by the caller.
\
\ Matrix convention matches the existing GEMV contracts: W is row-major with
\ ne[0]=K contiguous elements per row and ne[1]=M rows; y has M F32 elements.

Create bf16-tmp 4 allot

: bf16>f32 ( u16 -- ) ( F: -- r )
  16 lshift bf16-tmp l! bf16-tmp sf@ ;

: f>bf16 ( F: r -- ) ( -- u16 )
  bf16-tmp sf! bf16-tmp l@ { bits }
  bits $7fffffff and $7f800000 > if
    bits 16 rshift 64 or exit
  then
  bits $7fff bits 16 rshift 1 and + + 16 rshift ;

: bf16-row>f32 ( src dst n -- )
  { src dst n }
  n 0 ?do
    src i 2 * + w@ bf16>f32
    dst i 4 * + sf!
  loop ;

: dot-bf16-f32 ( x y n -- ) ( F: -- r )
  { x y n }
  0e
  n 0 ?do
    x i 2 * + w@ bf16>f32
    y i 4 * + sf@ f* f+
  loop ;

: gemv-bf16-f32 ( W x y M K -- )
  { W x y M K }
  K 2 * { rowbytes }
  M 0 ?do
    W i rowbytes * + x K dot-bf16-f32
    y i 4 * + sf!
  loop ;

: bf16-embed-row ( src dst n -- ) bf16-row>f32 ;

[defined] op-matvec-bf16 [IF] [ELSE]
Defer op-bf16-row>f32 ( src-u16 dst-f32 n -- )
Defer op-dot-bf16     ( x-u16 y-f32 n -- ) ( F: -- r )
Defer op-matvec-bf16  ( W-u16 x-f32 y-f32 M K -- )
' bf16-row>f32  is op-bf16-row>f32
' dot-bf16-f32  is op-dot-bf16
' gemv-bf16-f32 is op-matvec-bf16
[THEN]
