\ FORTHBrain Experiment 006 — Portable Forth Activation Quantizers & Q4_1 Kernel
\
\ Implements:
\   - f>f16 ( F: r -- ) ( -- u16 ): exact IEEE 754 binary64 -> binary16 encoder (round-to-nearest-even)
\   - quantize-f32>q8_0-scalar ( src-f32 dst-q8_0 n -- ): compatible with ARM64 GGML quantize_row_q8_0
\   - quantize-f32>q8_1-scalar ( src-f32 dst-q8_1 n -- ): compatible with GGML quantize_row_q8_1
\   - dequant-q8_0-row         ( src-q8_0 dst-f32 n -- ): decode Q8_0 row -> contiguous FP32
\   - dot-q4_1-q8_1            ( x-q4_1 y-q8_1 n -- ) ( F: -- r ): exact Q4_1 x Q8_1 block dot
\   - gemv-q4_1-q8_1-scalar    ( W-q4_1 x-q8_1 y-f32 M K -- ): Q4_1 x Q8_1 GEMV (zero weight conversion)
\   - Replaceable Defer operations: op-quant-q8_0, op-quant-q8_1, op-matvec-q4_1

[defined] dot-q4-q8 [IF] [ELSE] require q4_0-q8_0.fs [THEN]

\ --- IEEE 754 binary64 -> binary16 (round-to-nearest-even, handles subnormals/Inf/NaN) ---
FVariable f16-conv-tmp

: f>f16 ( F: r -- ) ( -- u16 )
  f16-conv-tmp df!
  f16-conv-tmp @ { bits }
  bits 63 rshift 15 lshift { sign }
  bits 52 rshift $7ff and { exp64 }
  bits $000fffffffffffff and { frac64 }
  exp64 $7ff = if
    frac64 0= if sign $7c00 or else $7e00 then exit
  then
  exp64 1008 - { exp16 }   \ exp64 - 1023 + 15
  exp16 31 >= if
    sign $7c00 or exit     \ overflow -> +-Inf
  then
  exp16 0 <= if
    exp16 -10 < if
      sign exit            \ underflow -> +-0
    then
    \ Subnormal: full 53-bit significand shifted right by (43 - exp16) with round-to-even
    1 52 lshift frac64 or { sig }
    43 exp16 - { sh }
    sig sh rshift { q }
    1 sh 1- lshift { half }
    sig 1 sh lshift 1- and { rem }
    rem half u>  rem half = q 1 and 0<> and  or if
      q 1+ to q
    then
    sign q or exit
  then
  \ Normal binary16: round 52-bit frac64 down to 10 bits (shift right 42)
  frac64 42 rshift { q }
  1 41 lshift { half }
  frac64 1 42 lshift 1- and { rem }
  rem half u>  rem half = q 1 and 0<> and  or if
    q 1+ to q
    q 1024 = if
      0 to q
      exp16 1+ to exp16
      exp16 31 >= if sign $7c00 or exit then
    then
  then
  sign exp16 10 lshift or q or ;

\ Store little-endian uint16 at arbitrary byte alignment
: u16! ( u16 addr -- )
  2dup c!
  swap 8 rshift swap 1+ c! ;

\ Round float to int8 in [-127, 127] using IEEE round-half-to-even (matching ARM64 vcvtnq_s32_f32)
: f>i8-clamped ( F: r -- ) ( -- n )
  fround f>s -127 max 127 min ;

\ Round binary64 on FP stack to exact IEEE binary32 (matching GGML float32 quantizer arithmetic)
Variable f32-round-tmp
: >f32 ( F: r -- r32 )
  f32-round-tmp sf!  f32-round-tmp sf@ ;

\ --- FP32 -> Q8_0 activation quantization (32 elements -> 34 bytes: fp16 d + 32 int8 qs) ---
: quantize-f32>q8_0-scalar ( src-f32 dst-q8 n -- )
  5 rshift { src dst nb }
  nb 0 ?do
    src i 128 * + { sb }
    dst i 34 * +  { db }
    \ Find block amax
    0e
    32 0 do
      sb i 4 * + sf@ fabs fmax
    loop
    127e f/ >f32       ( F: d_f32 )
    fdup f0<> if 1e fover f/ >f32 else 0e then  ( F: d inv_d_f32 )
    fswap f>f16 db u16!                         ( F: inv_d_f32 )
    32 0 do
      sb i 4 * + sf@ fover f* >f32 f>i8-clamped
      db 2 + i + c!
    loop
    fdrop
  loop ;

\ --- Q8_1 Representability Contract (Experiment 008B Remediation) ---
\ Status codes shared by portable (`quantize-f32>q8_1-scalar-checked`) and
\ native ARM64 NEON (`quantize-f32>q8_1-forth-neon-checked`):
\   0 = OK (all blocks finite and both fp16(d) and fp16(s) representable as finite binary16)
\   1 = non-finite FP32 input element (NaN or +-Inf)
\   2 = finite input whose derived fp16(d) = fp16(amax / 127) overflows binary16
\   3 = finite input whose derived fp16(s) = fp16(d * sum(qs)) overflows binary16
0 constant Q8_1-OK
1 constant Q8_1-ERR-NONFINITE
2 constant Q8_1-ERR-D-OVERFLOW
3 constant Q8_1-ERR-S-OVERFLOW

s" q8_1: non-finite FP32 input (NaN/Inf)" exception constant EX-Q8_1-NONFINITE
s" q8_1: FP16 scale d overflow (unrepresentable input magnitude)" exception constant EX-Q8_1-D-OVERFLOW
s" q8_1: FP16 stored sum s overflow (unrepresentable block sum)" exception constant EX-Q8_1-S-OVERFLOW
s" q8_1: unrepresentable input" exception constant EX-Q8_1-INVALID

: ?q8_1-status ( status -- )
  dup Q8_1-OK = if drop exit then
  dup Q8_1-ERR-NONFINITE = if drop EX-Q8_1-NONFINITE throw then
  dup Q8_1-ERR-D-OVERFLOW = if drop EX-Q8_1-D-OVERFLOW throw then
  Q8_1-ERR-S-OVERFLOW = if EX-Q8_1-S-OVERFLOW throw then
  EX-Q8_1-INVALID throw ;

\ --- FP32 -> Q8_1 activation quantization (32 elements -> 36 bytes: fp16 d + fp16 s + 32 int8 qs) ---
\ Preserves exact GGML stored-s arithmetic for all representable blocks; rejects non-finite
\ inputs or non-finite derived fp16 d/s without silently clamping or poisoning dot products.
: quantize-f32>q8_1-scalar-checked ( src-f32 dst-q8_1 n -- status )
  5 rshift { src dst nb }
  nb 0 ?do
    src i 128 * + { sb }
    dst i 36 * +  { db }
    0e
    32 0 do
      sb i 4 * + l@ $7f800000 and $7f800000 = if
        fdrop Q8_1-ERR-NONFINITE unloop unloop exit
      then
      sb i 4 * + sf@ fabs fmax
    loop
    127e f/ >f32       ( F: d_f32 )
    fdup f>f16 { hd }
    hd $7c00 and $7c00 = if
      fdrop Q8_1-ERR-D-OVERFLOW unloop exit
    then
    fdup f0<> if
      1e fover f/ >f32
      \ Ultra-tiny reciprocal-overflow underflow regime (0 < amax <= 3.732195236e-37):
      \ inv_d overflows binary32 to +Inf while fp16(d) and fp16(s) both underflow to 0.
      \ Zero inv_d to avoid intermediate Inf / 0*Inf=NaN and emit canonical zero block.
      f32-round-tmp l@ $7f800000 = if fdrop 0e then
    else 0e then  ( F: d inv_d_f32 )
    0 { qsum }
    32 0 do
      sb i 4 * + sf@ fover f* >f32 f>i8-clamped
      dup qsum + to qsum
      db 4 + i + c!
    loop
    fdrop              ( F: d_f32 )
    qsum s>f f* >f32 f>f16 { hs }
    hs $7c00 and $7c00 = if
      Q8_1-ERR-S-OVERFLOW unloop exit
    then
    hd db u16!
    hs db 2 + u16!
  loop
  Q8_1-OK ;

: quantize-f32>q8_1-scalar ( src-f32 dst-q8_1 n -- )
  quantize-f32>q8_1-scalar-checked ?q8_1-status ;

\ --- Q8_0 row dequantization (e.g., real token embeddings from token_embd.weight) ---
: dequant-q8_0-row ( src-q8 dst-f32 n -- )
  5 rshift { src dst nb }
  nb 0 ?do
    src i 34 * + { sb }
    dst i 128 * + { db }
    sb u16@ f16-fast   ( F: d )
    32 0 do
      sb 2 + i + s8@ s>f fover f*
      db i 4 * + sf!
    loop
    fdrop
  loop ;

\ --- Q4_1 x Q8_1 exact portable dot product and GEMV ---
\ block_q4_1 (20 bytes): fp16 d (off 0), fp16 m (off 2), uint8 qs[16] (off 4), unsigned nibbles 0..15
\ block_q8_1 (36 bytes): fp16 d (off 0), fp16 s (off 2), int8 qs[32] (off 4)
\ Per-block contribution: (d_w * d_x) * sum_j(q4_j * q8_j) + (m_w * s_x)
: q4_1-q8_1-block-idot ( w-blk x-blk -- sumi )
  4 + dup 16 +  rot 4 +  -rot  { wq xlo xhi }
  0
  wq      c@ dup $0f and xlo      c@ 128 xor 128 - * swap 4 rshift xhi      c@ 128 xor 128 - * + +
  wq  1 + c@ dup $0f and xlo  1 + c@ 128 xor 128 - * swap 4 rshift xhi  1 + c@ 128 xor 128 - * + +
  wq  2 + c@ dup $0f and xlo  2 + c@ 128 xor 128 - * swap 4 rshift xhi  2 + c@ 128 xor 128 - * + +
  wq  3 + c@ dup $0f and xlo  3 + c@ 128 xor 128 - * swap 4 rshift xhi  3 + c@ 128 xor 128 - * + +
  wq  4 + c@ dup $0f and xlo  4 + c@ 128 xor 128 - * swap 4 rshift xhi  4 + c@ 128 xor 128 - * + +
  wq  5 + c@ dup $0f and xlo  5 + c@ 128 xor 128 - * swap 4 rshift xhi  5 + c@ 128 xor 128 - * + +
  wq  6 + c@ dup $0f and xlo  6 + c@ 128 xor 128 - * swap 4 rshift xhi  6 + c@ 128 xor 128 - * + +
  wq  7 + c@ dup $0f and xlo  7 + c@ 128 xor 128 - * swap 4 rshift xhi  7 + c@ 128 xor 128 - * + +
  wq  8 + c@ dup $0f and xlo  8 + c@ 128 xor 128 - * swap 4 rshift xhi  8 + c@ 128 xor 128 - * + +
  wq  9 + c@ dup $0f and xlo  9 + c@ 128 xor 128 - * swap 4 rshift xhi  9 + c@ 128 xor 128 - * + +
  wq 10 + c@ dup $0f and xlo 10 + c@ 128 xor 128 - * swap 4 rshift xhi 10 + c@ 128 xor 128 - * + +
  wq 11 + c@ dup $0f and xlo 11 + c@ 128 xor 128 - * swap 4 rshift xhi 11 + c@ 128 xor 128 - * + +
  wq 12 + c@ dup $0f and xlo 12 + c@ 128 xor 128 - * swap 4 rshift xhi 12 + c@ 128 xor 128 - * + +
  wq 13 + c@ dup $0f and xlo 13 + c@ 128 xor 128 - * swap 4 rshift xhi 13 + c@ 128 xor 128 - * + +
  wq 14 + c@ dup $0f and xlo 14 + c@ 128 xor 128 - * swap 4 rshift xhi 14 + c@ 128 xor 128 - * + +
  wq 15 + c@ dup $0f and xlo 15 + c@ 128 xor 128 - * swap 4 rshift xhi 15 + c@ 128 xor 128 - * + + ;

: dot-q4_1-q8_1 ( w x n -- ) ( F: -- result )
  5 rshift { w x nb }
  0e
  nb 0 ?do
    w x q4_1-q8_1-block-idot s>f
    w u16@ f16-fast  x u16@ f16-fast  f*  f*
    w 2 + u16@ f16-fast  x 2 + u16@ f16-fast  f*
    f+ f+
    w 20 + to w
    x 36 + to x
  loop ;

: gemv-q4_1-q8_1-scalar ( W x-q8_1 y-f32 M K -- )
  dup 5 rshift 20 * { W x y M K row-bytes }
  M 0 ?do
    W x K dot-q4_1-q8_1
    y sf!
    W row-bytes + to W
    y 4 + to y
  loop ;

\ --- Q8_0 x Q8_0 exact portable dot product and GEMV (for tied Q8_0 LM head) ---
\ block_q8_0 (34 bytes): fp16 d (off 0), int8 qs[32] (off 2)
\ Per-block contribution: (d_w * d_x) * sum_{j=0..31}(qs_w[j] * qs_x[j])
: q8_0-q8_0-block-idot ( w-blk x-blk -- sumi )
  2 + swap 2 + { xq wq }
  0
  wq      c@ 128 xor 128 - xq      c@ 128 xor 128 - * +
  wq  1 + c@ 128 xor 128 - xq  1 + c@ 128 xor 128 - * +
  wq  2 + c@ 128 xor 128 - xq  2 + c@ 128 xor 128 - * +
  wq  3 + c@ 128 xor 128 - xq  3 + c@ 128 xor 128 - * +
  wq  4 + c@ 128 xor 128 - xq  4 + c@ 128 xor 128 - * +
  wq  5 + c@ 128 xor 128 - xq  5 + c@ 128 xor 128 - * +
  wq  6 + c@ 128 xor 128 - xq  6 + c@ 128 xor 128 - * +
  wq  7 + c@ 128 xor 128 - xq  7 + c@ 128 xor 128 - * +
  wq  8 + c@ 128 xor 128 - xq  8 + c@ 128 xor 128 - * +
  wq  9 + c@ 128 xor 128 - xq  9 + c@ 128 xor 128 - * +
  wq 10 + c@ 128 xor 128 - xq 10 + c@ 128 xor 128 - * +
  wq 11 + c@ 128 xor 128 - xq 11 + c@ 128 xor 128 - * +
  wq 12 + c@ 128 xor 128 - xq 12 + c@ 128 xor 128 - * +
  wq 13 + c@ 128 xor 128 - xq 13 + c@ 128 xor 128 - * +
  wq 14 + c@ 128 xor 128 - xq 14 + c@ 128 xor 128 - * +
  wq 15 + c@ 128 xor 128 - xq 15 + c@ 128 xor 128 - * +
  wq 16 + c@ 128 xor 128 - xq 16 + c@ 128 xor 128 - * +
  wq 17 + c@ 128 xor 128 - xq 17 + c@ 128 xor 128 - * +
  wq 18 + c@ 128 xor 128 - xq 18 + c@ 128 xor 128 - * +
  wq 19 + c@ 128 xor 128 - xq 19 + c@ 128 xor 128 - * +
  wq 20 + c@ 128 xor 128 - xq 20 + c@ 128 xor 128 - * +
  wq 21 + c@ 128 xor 128 - xq 21 + c@ 128 xor 128 - * +
  wq 22 + c@ 128 xor 128 - xq 22 + c@ 128 xor 128 - * +
  wq 23 + c@ 128 xor 128 - xq 23 + c@ 128 xor 128 - * +
  wq 24 + c@ 128 xor 128 - xq 24 + c@ 128 xor 128 - * +
  wq 25 + c@ 128 xor 128 - xq 25 + c@ 128 xor 128 - * +
  wq 26 + c@ 128 xor 128 - xq 26 + c@ 128 xor 128 - * +
  wq 27 + c@ 128 xor 128 - xq 27 + c@ 128 xor 128 - * +
  wq 28 + c@ 128 xor 128 - xq 28 + c@ 128 xor 128 - * +
  wq 29 + c@ 128 xor 128 - xq 29 + c@ 128 xor 128 - * +
  wq 30 + c@ 128 xor 128 - xq 30 + c@ 128 xor 128 - * +
  wq 31 + c@ 128 xor 128 - xq 31 + c@ 128 xor 128 - * + ;

: dot-q8_0-q8_0 ( w x n -- ) ( F: -- result )
  5 rshift { w x nb }
  0e
  nb 0 ?do
    w x q8_0-q8_0-block-idot s>f
    w u16@ f16-fast  x u16@ f16-fast  f*  f*  f+
    w 34 + to w
    x 34 + to x
  loop ;

: gemv-q8_0-q8_0-scalar ( W x-q8 y-f32 M K -- )
  dup 5 rshift 34 * { W x y M K row-bytes }
  M 0 ?do
    W x K dot-q8_0-q8_0
    y sf!
    W row-bytes + to W
    y 4 + to y
  loop ;

\ --- GGML-execution-matched Q8_0 x Q8_0 dot/GEMV (selectable, not default) ---
\ Matches pinned GGML ARM64 NEON Q8_0 accumulation (e.g. ggml_gemv_q8_0_4x8_q8_0):
\ per-block FP32 scale product (d_w * d_x) and per-block FP32 FMA accumulation
\ rounded to binary32 at each block step.
: dot-q8_0-q8_0-ggml ( w x n -- ) ( F: -- result )
  5 rshift { w x nb }
  0e
  nb 0 ?do
    w x q8_0-q8_0-block-idot s>f
    w u16@ f16-fast >f32  x u16@ f16-fast >f32  f* >f32
    f* f+ >f32
    w 34 + to w
    x 34 + to x
  loop ;

: gemv-q8_0-q8_0-ggml ( W x-q8 y-f32 M K -- )
  dup 5 rshift 34 * { W x y M K row-bytes }
  M 0 ?do
    W x K dot-q8_0-q8_0-ggml
    y sf!
    W row-bytes + to W
    y 4 + to y
  loop ;

\ --- Replaceable deferred operation boundaries ---
Defer op-quant-q8_0   ( src-f32 dst-q8_0 n -- )
Defer op-quant-q8_1   ( src-f32 dst-q8_1 n -- )
Defer op-matvec-q4_1  ( W-q4_1 x-q8_1 y-f32 M K -- )
Defer op-matvec-q8_0  ( W-q8_0 x-q8_0 y-f32 M K -- )

' quantize-f32>q8_0-scalar is op-quant-q8_0
' quantize-f32>q8_1-scalar is op-quant-q8_1
' gemv-q4_1-q8_1-scalar    is op-matvec-q4_1
' gemv-q8_0-q8_0-scalar    is op-matvec-q8_0
