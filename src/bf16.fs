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

\ ---------------------------------------------------------------------------
\ Selectable BF16 activation contract (Experiment 009I.2A.1)
\
\ Two independent, explicitly selectable contracts are provided for
\ BF16-weight matrix-vector products:
\
\   bf16-act-preserve   A. precision-preserving: F32 activations, BF16 weights.
\                          This is the historical 009D/009H contract.  It is the
\                          default and is not redefined here.
\   bf16-act-reference  B. execution-matched: F32 activations are rounded to
\                          BF16 and expanded back to F32 before the existing
\                          BF16-weight GEMV.  This matches pinned GGML
\                          `ggml_mul_mat(GGML_TYPE_BF16)`, whose
\                          `vec_dot_type` is BF16 and which therefore converts
\                          the activation with round-to-nearest-even.
\
\ The selected contract is the deferred operation `op-bf16-prepare`, not a
\ hidden branch inside an existing kernel.  Model validity signatures include
\ its action, so changing the contract invalidates persistent state.
\
\ A. and B. share the same weight decode and GEMV kernel.  The only difference
\ is the activation preparation performed once per matrix call (never per row).
\ ---------------------------------------------------------------------------

\ round one F32 vector through BF16 and expand it back to F32
: bf16-act-vector-round ( src dst n -- )
  { src dst n }
  n 0 ?do
    src i 4 * + sf@ f>bf16 bf16>f32
    dst i 4 * + sf!
  loop ;

\ Mode A: pass the activation through unchanged.
: bf16-prepare-f32 ( x scratch n -- x' ) 2drop ;

\ Mode B: round to BF16 once, then hand the prepared vector to the kernel.
: bf16-prepare-bf16 ( x scratch n -- x' )
  { x scratch n }
  scratch 0= if s" bf16: reference-compatible activation needs scratch" exception throw then
  x scratch n bf16-act-vector-round
  scratch ;

Defer op-bf16-prepare ( x scratch n -- x' )
' bf16-prepare-f32 is op-bf16-prepare

0 Value bf16-act-mode   \ 0 = preserve (A), 1 = reference-compatible (B)

: bf16-act-preserve ( -- )
  ['] bf16-prepare-f32 is op-bf16-prepare
  0 to bf16-act-mode ;

: bf16-act-reference ( -- )
  ['] bf16-prepare-bf16 is op-bf16-prepare
  1 to bf16-act-mode ;

: bf16-act-reference? ( -- flag )
  action-of op-bf16-prepare ['] bf16-prepare-bf16 = ;

[defined] op-matvec-bf16 [IF] [ELSE]
Defer op-bf16-row>f32 ( src-u16 dst-f32 n -- )
Defer op-dot-bf16     ( x-u16 y-f32 n -- ) ( F: -- r )
Defer op-matvec-bf16  ( W-u16 x-f32 y-f32 M K -- )
' bf16-row>f32  is op-bf16-row>f32
' dot-bf16-f32  is op-dot-bf16
' gemv-bf16-f32 is op-matvec-bf16
[THEN]
