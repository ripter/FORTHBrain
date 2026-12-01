[defined] dot-q4-q8 [IF] [ELSE]
\ FORTHBrain Experiment 002 — Portable and Optimized Forth Q4_0 x Q8_0 Dot Product
\
\ Block layouts (little-endian, verified against GGML commit fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3):
\   block_q4_0 (18 bytes, 32 elements):
\     offset 0..1:  IEEE 754 binary16 scale d (uint16 LE)
\     offset 2..17: 16 bytes qs[0..15]
\       low nibble  (qs[j] & 0x0F) - 8 -> logical element j       (0..15)
\       high nibble (qs[j] >> 4)   - 8 -> logical element j + 16  (16..31)
\   block_q8_0 (34 bytes, 32 elements):
\     offset 0..1:  IEEE 754 binary16 scale d (uint16 LE)
\     offset 2..33: 32 signed int8 bytes qs[0..31]
\
\ Supported inputs:
\   n >= 0, n multiple of 32 (nb = n / 32). Valid readable buffers of sizes 18*nb and 34*nb.
\   No alignment beyond 1-byte addressability is required by these scalar words.
\
\ Intermediate representation and precision:
\   - Per-block integer dot products use Gforth signed 64-bit cells (exact; max |sumi| = 32768).
\   - FP16 scales decode exactly to Gforth binary64 floating-stack values.
\   - Block scaling and cross-block accumulation execute in IEEE binary64 on the Gforth FP stack.

\ Exact power-of-two table for binary16 exponent decoding: pow2[e] = 2^(e - 25) for e in 1..30.
32 floats allocate throw constant f16-pow2-tab

: init-f16-pow2 ( -- )
  1e 16777216e f/  \ 2^-24 (exact in binary64)
  31 1 do
    fdup f16-pow2-tab i floats + f!
    2e f*
  loop
  fdrop ;

init-f16-pow2

\ Portable IEEE 754 binary16 bit-pattern decoder -> binary64 on FP stack.
\ Handles normals, subnormals, +-0, +-Inf, and NaN without C or hardware intrinsics.
: f16>f ( u16 -- ) ( F: -- r )
  dup 15 rshift           ( u16 sign )
  over 10 rshift $1f and  ( u16 sign exp )
  rot $3ff and            ( sign exp frac )
  over 0= if
    nip                   ( sign frac )
    dup 0= if
      drop 0e
    else
      s>f f16-pow2-tab 1 floats + f@ f*   \ frac * 2^-24
    then
    if fnegate then
    exit
  then
  over 31 = if
    nip                   ( sign frac )
    0= if
      1e 0e f/            ( +Inf )
      if fnegate then
    else
      drop 0e 0e f/       ( NaN )
    then
    exit
  then
  \ Normal: (1024 + frac) * 2^(exp - 25)
  1024 + s>f              ( sign exp ) ( F: mant )
  floats f16-pow2-tab + f@ f*
  if fnegate then ;

\ Portable little-endian unsigned 16-bit load (arbitrary byte alignment).
: u16@ ( addr -- u16 )
  dup c@ swap 1+ c@ 8 lshift or ;

\ Portable signed 8-bit load (two's complement).
: s8@ ( addr -- n )
  c@ 128 xor 128 - ;

\ Exact integer dot product of one Q4_0 block and one Q8_0 block (unscaled).
\ Stack effect: ( x-blk y-blk -- sumi )
: q4-q8-block-idot ( x-blk y-blk -- sumi )
  { xb yb }
  0
  16 0 do
    xb 2 + i + c@
    dup $0f and 8 -  yb 2 + i + s8@  *
    swap 4 rshift 8 -  yb 18 + i + s8@  *
    + +
  loop ;

\ A. Portable scalar Forth Q4_0 x Q8_0 dot product.
\ Stack effect: ( x y n -- ) ( F: -- result )
: dot-q4-q8 ( x y n -- ) ( F: -- result )
  5 rshift { x y nb }
  0e
  nb 0 ?do
    x i 18 * +  y i 34 * +  ( xb yb )
    2dup q4-q8-block-idot s>f
    u16@ f16>f  u16@ f16>f  f*  f*  f+
  loop ;

\ ---------------------------------------------------------------------------
\ B. Optimized ordinary Forth Q4_0 x Q8_0 dot product
\ ---------------------------------------------------------------------------
\ Optimizations using ordinary portable Forth:
\   1. Pure-Forth 65536-entry FP16->FP64 lookup table built once at load time.
\   2. Pointer advancement (+18 / +34) instead of per-block index multiplication.
\   3. 4-byte unrolled nibble/int8 inner loop operating directly on pointers.

65536 floats allocate throw constant f16-lut

: init-f16-lut ( -- )
  65536 0 do
    i f16>f  f16-lut i floats + f!
  loop ;

init-f16-lut

: f16-fast ( u16 -- ) ( F: -- r )
  floats f16-lut + f@ ;

\ Process one byte at compile-time/fixed offset inside a block (helper macro-style word avoided;
\ explicit unrolled body keeps ordinary Forth simple and eliminates inner-loop overhead).
: q4-q8-block-idot-opt ( x-blk y-blk -- sumi )
  2 + dup 16 +  rot 2 +  -rot  { xq ylo yhi }
  0
  xq      c@ dup $0f and 8 - ylo      c@ 128 xor 128 - * swap 4 rshift 8 - yhi      c@ 128 xor 128 - * + +
  xq  1 + c@ dup $0f and 8 - ylo  1 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi  1 + c@ 128 xor 128 - * + +
  xq  2 + c@ dup $0f and 8 - ylo  2 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi  2 + c@ 128 xor 128 - * + +
  xq  3 + c@ dup $0f and 8 - ylo  3 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi  3 + c@ 128 xor 128 - * + +
  xq  4 + c@ dup $0f and 8 - ylo  4 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi  4 + c@ 128 xor 128 - * + +
  xq  5 + c@ dup $0f and 8 - ylo  5 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi  5 + c@ 128 xor 128 - * + +
  xq  6 + c@ dup $0f and 8 - ylo  6 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi  6 + c@ 128 xor 128 - * + +
  xq  7 + c@ dup $0f and 8 - ylo  7 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi  7 + c@ 128 xor 128 - * + +
  xq  8 + c@ dup $0f and 8 - ylo  8 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi  8 + c@ 128 xor 128 - * + +
  xq  9 + c@ dup $0f and 8 - ylo  9 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi  9 + c@ 128 xor 128 - * + +
  xq 10 + c@ dup $0f and 8 - ylo 10 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi 10 + c@ 128 xor 128 - * + +
  xq 11 + c@ dup $0f and 8 - ylo 11 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi 11 + c@ 128 xor 128 - * + +
  xq 12 + c@ dup $0f and 8 - ylo 12 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi 12 + c@ 128 xor 128 - * + +
  xq 13 + c@ dup $0f and 8 - ylo 13 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi 13 + c@ 128 xor 128 - * + +
  xq 14 + c@ dup $0f and 8 - ylo 14 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi 14 + c@ 128 xor 128 - * + +
  xq 15 + c@ dup $0f and 8 - ylo 15 + c@ 128 xor 128 - * swap 4 rshift 8 - yhi 15 + c@ 128 xor 128 - * + + ;

\ B. Optimized ordinary Forth Q4_0 x Q8_0 dot product.
\ Stack effect: ( x y n -- ) ( F: -- result )
: dot-q4-q8-opt ( x y n -- ) ( F: -- result )
  5 rshift { x y nb }
  0e
  nb 0 ?do
    x y q4-q8-block-idot-opt s>f
    x u16@ f16-fast  y u16@ f16-fast  f*  f*  f+
    x 18 + to x
    y 34 + to y
  loop ;

[THEN]
