\ FORTHBrain Experiment 009I.4D — Reusable Batched Numerical Operation Contracts.
\
\ Provides architecture-independent Standard Forth DEFER boundaries and portable
\ reference implementations for multi-vector (matrix-matrix) projections and
\ batched activation preparation:
\
\   op-quant-q8_0-batch   ( X-f32 X-q8_0 B K -- )
\   op-bf16-prepare-batch ( X-f32 scratch-f32 B K -- X-prepared )
\   op-matmul-q8_0        ( W-q8_0 X-q8_0 Y-f32 B M K -- )
\   op-matmul-f16         ( W-f16  X-f32  Y-f32 B M K -- )
\   op-matmul-bf16        ( W-bf16 X-f32  Y-f32 B M K -- )
\   op-matmul-f32         ( W-f32  X-f32  Y-f32 B M K -- )
\
\ Memory layout contract:
\   W : [M, K] contiguous row-major in storage format (Q8_0, F16, BF16, F32)
\   X : [B, K] contiguous token-major (Q8_0 blocks for op-matmul-q8_0; F32 otherwise)
\   Y : [B, M] contiguous token-major IEEE binary32 (Y[b, m] at Y + (b*M + m)*4)
\
\ Zero weight repacking, zero internal heap allocation, bounds-checked dimensions,
\ and exact B=1 equivalence to the corresponding op-matvec-* contracts.

[defined] op-quant-q8_0 [IF] [ELSE] require quantize.fs [THEN]
[defined] op-matvec-f16 [IF] [ELSE] require f16.fs [THEN]
[defined] op-matvec-bf16 [IF] [ELSE] require bf16.fs [THEN]
require kernel-contract.fs

s" op-matmul-q8_0" find-name 0= [IF]

$10000000 constant BATCH-MAX-DIM   \ 268,435,456 (> vocab 248,320; prevents B*M*4 overflow)

: ?batch-nonneg ( n -- )
  0< if s" batch: negative dimension" exception throw then ;

: ?batch-bmk ( B M K -- )
  { B M K }
  B ?batch-nonneg  M ?batch-nonneg  K ?batch-nonneg
  B BATCH-MAX-DIM > M BATCH-MAX-DIM > or K BATCH-MAX-DIM > or if
    s" batch: dimension exceeds safe ceiling" exception throw
  then ;

: ?batch-q8-k ( K -- )
  dup ?batch-nonneg
  31 and 0<> if s" batch: Q8_0 K must be a multiple of 32" exception throw then ;

\ Predictable scratch sizing helpers with bounds and overflow protection.
: batch-f32-bytes ( B dim -- bytes )
  { B dim }
  B 0<= dim 0<= or if s" batch: scratch dimensions must be positive" exception throw then
  B BATCH-MAX-DIM > dim BATCH-MAX-DIM > or if
    s" batch: scratch dimension exceeds safe ceiling" exception throw
  then
  B dim * 4 * ;

: batch-q8-row-bytes ( K -- bytes )
  dup 0<= if s" batch: Q8_0 scratch width must be positive" exception throw then
  dup BATCH-MAX-DIM > if s" batch: Q8_0 scratch width exceeds safe ceiling" exception throw then
  31 + 5 rshift 34 * ;

: batch-q8-bytes ( B K -- bytes )
  { B K }
  B 0<= if s" batch: Q8_0 batch count must be positive" exception throw then
  B BATCH-MAX-DIM > if s" batch: Q8_0 batch count exceeds safe ceiling" exception throw then
  K batch-q8-row-bytes B * ;

\ --- Batched activation preparation ---

: quantize-f32>q8_0-batch-default ( X-f32 X-q8 B K -- )
  { xf xq B K | fstride qstride }
  B ?batch-nonneg
  K ?batch-q8-k
  B BATCH-MAX-DIM > K BATCH-MAX-DIM > or if
    s" batch: dimension exceeds safe ceiling" exception throw
  then
  B 0= K 0= or if exit then
  K 4 * to fstride
  K 5 rshift 34 * to qstride
  B 0 ?do
    xf i fstride * +  xq i qstride * +  K  op-quant-q8_0
  loop ;

: bf16-prepare-batch-default ( X-f32 scratch-f32 B K -- X-prepared )
  { xf scr B K | stride }
  B ?batch-nonneg  K ?batch-nonneg
  B BATCH-MAX-DIM > K BATCH-MAX-DIM > or if
    s" batch: dimension exceeds safe ceiling" exception throw
  then
  bf16-act-reference? 0= if xf exit then
  B 0= K 0= or if xf exit then
  scr 0= if s" bf16: reference-compatible batched activation needs scratch" exception throw then
  K 4 * to stride
  B 0 ?do
    xf i stride * +  scr i stride * +  K  op-bf16-prepare drop
  loop
  scr ;

\ --- Portable scalar batched matrix projections ---

: batch-zero-y ( Y B M -- )
  { Y B M }
  Y  B M * 4 *  0 fill ;

: matmul-q8_0-q8_0-scalar ( W-q8 X-q8 Y-f32 B M K -- )
  { W X Y B M K | xstride ystride }
  B M K ?batch-bmk
  K ?batch-q8-k
  B 0= M 0= or if exit then
  K 0= if Y B M batch-zero-y exit then
  K 5 rshift 34 * to xstride
  M 4 * to ystride
  B 0 ?do
    W  X i xstride * +  Y i ystride * +  M K gemv-q8_0-q8_0-scalar
  loop ;

: matmul-q8_0-q8_0-ggml ( W-q8 X-q8 Y-f32 B M K -- )
  { W X Y B M K | xstride ystride }
  B M K ?batch-bmk
  K ?batch-q8-k
  B 0= M 0= or if exit then
  K 0= if Y B M batch-zero-y exit then
  K 5 rshift 34 * to xstride
  M 4 * to ystride
  B 0 ?do
    W  X i xstride * +  Y i ystride * +  M K gemv-q8_0-q8_0-ggml
  loop ;

: matmul-f16-f32 ( W-f16 X-f32 Y-f32 B M K -- )
  { W X Y B M K | xstride ystride }
  B M K ?batch-bmk
  B 0= M 0= or if exit then
  K 0= if Y B M batch-zero-y exit then
  K 4 * to xstride
  M 4 * to ystride
  B 0 ?do
    W  X i xstride * +  Y i ystride * +  M K gemv-f16-f32
  loop ;

: matmul-f16-f32-ggml ( W-f16 X-f32 Y-f32 B M K -- )
  { W X Y B M K | xstride ystride }
  B M K ?batch-bmk
  B 0= M 0= or if exit then
  K 0= if Y B M batch-zero-y exit then
  K 4 * to xstride
  M 4 * to ystride
  B 0 ?do
    W  X i xstride * +  Y i ystride * +  M K gemv-f16-f32-ggml
  loop ;

: matmul-bf16-f32 ( W-bf16 X-f32 Y-f32 B M K -- )
  { W X Y B M K | xstride ystride }
  B M K ?batch-bmk
  B 0= M 0= or if exit then
  K 0= if Y B M batch-zero-y exit then
  K 4 * to xstride
  M 4 * to ystride
  B 0 ?do
    W  X i xstride * +  Y i ystride * +  M K gemv-bf16-f32
  loop ;

: matmul-f32-f32 ( W-f32 X-f32 Y-f32 B M K -- )
  { W X Y B M K | xstride ystride }
  B M K ?batch-bmk
  B 0= M 0= or if exit then
  K 0= if Y B M batch-zero-y exit then
  K 4 * to xstride
  M 4 * to ystride
  B 0 ?do
    W  X i xstride * +  Y i ystride * +  M K gemv-f32-f32
  loop ;

Defer op-quant-q8_0-batch   ( X-f32 X-q8_0 B K -- )
Defer op-bf16-prepare-batch ( X-f32 scratch-f32 B K -- X-prepared )
Defer op-matmul-q8_0        ( W-q8_0 X-q8_0 Y-f32 B M K -- )
Defer op-matmul-f16         ( W-f16  X-f32  Y-f32 B M K -- )
Defer op-matmul-bf16        ( W-bf16 X-f32  Y-f32 B M K -- )
Defer op-matmul-f32         ( W-f32  X-f32  Y-f32 B M K -- )

' quantize-f32>q8_0-batch-default is op-quant-q8_0-batch
' bf16-prepare-batch-default      is op-bf16-prepare-batch
' matmul-q8_0-q8_0-scalar         is op-matmul-q8_0
' matmul-f16-f32                  is op-matmul-f16
' matmul-bf16-f32                 is op-matmul-bf16
' matmul-f32-f32                  is op-matmul-f32

\ 009I.5A / R002.C Step 1 — publish TIER-SCALAR kernel-contract records for the
\ portable default binding set (op actions bound above). The binding words in
\ src/qwen35-model.fs and the backends republish as the active set changes.
kernel-contract-q8 ' gemv-q8_0-q8_0-scalar ' matmul-q8_0-q8_0-scalar dup TIER-SCALAR contract-qualify-pair
kernel-contract-f16 ' gemv-f16-f32 ' matmul-f16-f32 dup TIER-SCALAR contract-qualify-pair
kernel-contract-bf16 ' gemv-bf16-f32 ' matmul-bf16-f32 dup TIER-SCALAR contract-qualify-pair
kernel-contract-q8 ' gemv-q8_0-q8_0-ggml ' matmul-q8_0-q8_0-ggml dup TIER-GGML contract-qualify-pair
kernel-contract-f16 ' gemv-f16-f32-ggml ' matmul-f16-f32-ggml dup TIER-GGML contract-qualify-pair

kernel-contract-q8 ' gemv-q8_0-q8_0-scalar ' matmul-q8_0-q8_0-scalar
s" gemv-q8_0-q8_0-scalar" s" matmul-q8_0-q8_0-scalar" contract-publish-scalar
kernel-contract-f16 ' gemv-f16-f32 ' matmul-f16-f32
s" gemv-f16-f32" s" matmul-f16-f32" contract-publish-scalar
kernel-contract-bf16 ' gemv-bf16-f32 ' matmul-bf16-f32
s" gemv-bf16-f32" s" matmul-bf16-f32" contract-publish-scalar

\ Batching is only safe when the single-token preparation and the batched
\ preparation form a known corresponding pair. `bf16-prepare-batch-default`
\ either calls the built-in reference preparation per token or passes the
\ activation through unchanged; it cannot invoke an arbitrary replacement.
: bf16-prepare-single-known? ( -- flag )
  action-of op-bf16-prepare { p }
  p ['] bf16-prepare-bf16 = p ['] bf16-prepare-f32 = or ;
: bf16-prepare-batch-compatible? ( -- flag )
  action-of op-bf16-prepare-batch ['] bf16-prepare-batch-default =
  bf16-prepare-single-known? and ;

[THEN]
