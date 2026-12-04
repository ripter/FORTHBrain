\ FORTHBrain Experiment 009E — portable FP16 (IEEE binary16) numerical foundations.
\
\ FP16 is required by the Qwen3.5-0.8B reference Brain (attn_q/attn_k/ffn_* tensors)
\ and complements the BF16 operations from Experiment 009D.
\
\ Words:
\   f16>f32       ( u16 -- ) ( F: -- r )
\   f16-row>f32   ( src-u16 dst-f32 n -- )
\   dot-f16-f32   ( x-u16 y-f32 n -- ) ( F: -- r )
\   gemv-f16-f32  ( W-u16 x-f32 y-f32 M K -- )
\
\ Decoding reuses the existing exact portable binary16 decoder (`f16>f` from
\ src/q4_0-q8_0.fs) — no duplicate primitive. Dot accumulation is IEEE binary64
\ on the Gforth FP stack; results are stored as binary32 by the caller.
\
\ Matrix convention matches the other GEMV contracts: W is row-major with
\ ne[0]=K contiguous elements per row and ne[1]=M rows.

require dot-product.fs
require q4_0-q8_0.fs

: f16>f32 ( u16 -- ) ( F: -- r ) f16>f ;

: f16-row>f32 ( src dst n -- )
  { src dst n }
  n 0 ?do
    src i 2 * + u16@ f16>f
    dst i 4 * + sf!
  loop ;

: dot-f16-f32 ( x y n -- ) ( F: -- r )
  { x y n }
  0e
  n 0 ?do
    x i 2 * + u16@ f16>f
    y i 4 * + sf@ f* f+
  loop ;

: gemv-f16-f32 ( W x y M K -- )
  { W x y M K }
  K 2 * { rowbytes }
  M 0 ?do
    W i rowbytes * + x K dot-f16-f32
    y i 4 * + sf!
  loop ;

\ Selectable GGML-execution-matched FP16 x FP32 dot and GEMV (not default).
\ Matches pinned GGML ARM64 NEON `ggml_vec_dot_f16_f32` (vec.cpp:426-450):
\ decodes 64-element chunks to FP32, accumulates each chunk with 16-lane striped
\ FP32 FMA + binary-tree/pairwise reduction, and sums the FP32 chunk results in
\ binary64.
Create f16-ggml-acc 64 allot
Variable f16-ggml-tmp
: f16>f32-r ( F: r -- r32 ) f16-ggml-tmp sf! f16-ggml-tmp sf@ ;

: dot-f16-chunk-ggml ( x-u16 y-f32 cn -- ) ( F: -- v32 )
  { xp yp cn | np }
  f16-ggml-acc 64 0 fill
  cn -16 and to np
  np 0 ?do
    16 0 do
      xp j i + 2 * + u16@ f16-fast  yp j i + 4 * + sf@ f*
      f16-ggml-acc i 4 * + sf@ f+
      f16-ggml-acc i 4 * + sf!
    loop
  16 +loop
  4 0 do
    f16-ggml-acc i 4 * + sf@      f16-ggml-acc i 8 + 4 * + sf@  f+ f16-ggml-acc i 4 * + sf!
    f16-ggml-acc i 4 + 4 * + sf@  f16-ggml-acc i 12 + 4 * + sf@ f+ f16-ggml-acc i 4 + 4 * + sf!
  loop
  4 0 do
    f16-ggml-acc i 4 * + sf@  f16-ggml-acc i 4 + 4 * + sf@ f+ f16-ggml-acc i 4 * + sf!
  loop
  f16-ggml-acc      sf@ f16-ggml-acc 4 +  sf@ f+ f16>f32-r
  f16-ggml-acc 8 +  sf@ f16-ggml-acc 12 + sf@ f+ f16>f32-r
  f+ f16>f32-r
  cn np ?do
    xp i 2 * + u16@ f16-fast  yp i 4 * + sf@ f*  f+ f16>f32-r
  loop ;

: dot-f16-f32-ggml ( x y n -- ) ( F: -- r )
  { xp yp n | off cn }
  0e
  0 to off
  begin off n < while
    n off - 64 min to cn
    xp off 2 * +  yp off 4 * +  cn  dot-f16-chunk-ggml  f+
    off cn + to off
  repeat ;

: gemv-f16-f32-ggml ( W x y M K -- )
  { W x y M K }
  K 2 * { rowbytes }
  M 0 ?do
    W i rowbytes * + x K dot-f16-f32-ggml
    y i 4 * + sf!
  loop ;

\ Plain F32 x F32 row-major GEMV, for completeness of the weight-type dispatch.
: gemv-f32-f32 ( W x y M K -- )
  { W x y M K }
  K 4 * { rowbytes }
  M 0 ?do
    W i rowbytes * + x K dot-f32
    y i 4 * + sf!
  loop ;

[defined] op-matvec-f16 [IF] [ELSE]
Defer op-f16-row>f32 ( src-u16 dst-f32 n -- )
Defer op-dot-f16     ( x-u16 y-f32 n -- ) ( F: -- r )
Defer op-matvec-f16  ( W-u16 x-f32 y-f32 M K -- )
Defer op-matvec-f32  ( W-f32 x-f32 y-f32 M K -- )
' f16-row>f32  is op-f16-row>f32
' dot-f16-f32  is op-dot-f16
' gemv-f16-f32 is op-matvec-f16
' gemv-f32-f32 is op-matvec-f32
[THEN]
