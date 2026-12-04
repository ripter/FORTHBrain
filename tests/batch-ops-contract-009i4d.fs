\ Experiment 009I.4D Milestone A — Batched Numerical Operation Contract Tests.
\ Validates portable op-matmul-{q8_0,f16,bf16,f32}, op-quant-q8_0-batch,
\ op-bf16-prepare-batch, B=1 identity, B=0/M=0/K=0 edge cases, sentinel bounds,
\ GGML-compatible variants, and negative/overflow rejection.

require ../src/batch-ops.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: bytes-eq? ( a b n -- flag ) { a b n } a n b n compare 0= ;

16  constant TB-MAX
37  constant TM-MAX
128 constant TK

Create w-f32  TM-MAX TK * floats allot
Create w-f16  TM-MAX TK * 2 * allot
Create w-bf16 TM-MAX TK * 2 * allot
Create w-q8   TM-MAX TK 5 rshift 34 * * allot

Create x-f32  TB-MAX TK * 4 * allot
Create x-q8a  TB-MAX TK 5 rshift 34 * * allot
Create x-q8b  TB-MAX TK 5 rshift 34 * * allot
Create x-bf16 TB-MAX TK * 4 * allot

64 constant GUARD
Create y-ref  TB-MAX TM-MAX * 4 * allot
Create y-guard-lo GUARD allot
Create y-got  TB-MAX TM-MAX * 4 * allot
Create y-guard-hi GUARD allot

: fill-guards ( -- )
  y-guard-lo GUARD $A5 fill
  y-Got TB-MAX TM-MAX * 4 * $5A fill
  y-guard-hi GUARD $A5 fill ;

: check-guards ( a u -- )
  { ma mu }
  GUARD 0 do
    y-guard-lo i + c@ $A5 = ma mu check
    y-guard-hi i + c@ $A5 = ma mu check
  loop ;

: init-test-data ( -- )
  TM-MAX TK * 0 do
    i 17 * 53 mod 26 - s>f 0.125e f* { F: v }
    v w-f32 i 4 * + sf!
    v f>f16  w-f16  i 2 * + u16!
    v f>bf16 w-bf16 i 2 * + w!
  loop
  TM-MAX 0 do
    w-f32 i TK * 4 * +
    w-q8  i TK 5 rshift 34 * * +
    TK quantize-f32>q8_0-scalar
  loop
  TB-MAX TK * 0 do
    i 31 * 47 mod 23 - s>f 0.09375e f*
    x-f32 i 4 * + sf!
  loop ;

: test-quant-and-bf16-prep ( -- )
  TB-MAX 0 do
    x-f32 i TK * 4 * +
    x-q8a i TK 5 rshift 34 * * +
    TK op-quant-q8_0
  loop
  x-f32 x-q8b TB-MAX TK op-quant-q8_0-batch
  x-q8a x-q8b TB-MAX TK batch-q8-bytes bytes-eq?
  s" quantize-f32>q8_0-batch byte-identical" check

  bf16-act-preserve
  x-f32 0 TB-MAX TK op-bf16-prepare-batch x-f32 =
  s" bf16 preserve batch returns X unchanged with 0 scratch" check

  bf16-act-reference
  x-f32 0 2 TK ['] op-bf16-prepare-batch catch 0<>
  s" bf16 reference batch rejects null scratch" check
  2drop 2drop
  x-f32 x-bf16 TB-MAX TK op-bf16-prepare-batch x-bf16 =
  s" bf16 reference batch returns scratch" check
  TB-MAX 0 do
    x-f32  i TK * 4 * +  y-ref  TK op-bf16-prepare drop
    y-ref  x-bf16 i TK * 4 * +  TK 4 * bytes-eq?
    s" bf16 reference batch row matches single" check
  loop
  bf16-act-preserve ;

: check-batch-size ( B M K -- )
  { B M K | qstride }
  K 5 rshift 34 * to qstride
  x-f32 x-q8a B K op-quant-q8_0-batch

  \ 1. Q8_0
  B 0 ?do
    w-q8  x-q8a i qstride * +  y-ref i M * 4 * +  M K gemv-q8_0-q8_0-scalar
  loop
  fill-guards
  w-q8 x-q8a y-got B M K op-matmul-q8_0
  s" q8_0 guards" check-guards
  y-ref y-got B M * 4 * bytes-eq? s" q8_0 matmul matches seq gemv" check

  \ 2. F16
  B 0 ?do
    w-f16  x-f32 i K * 4 * +  y-ref i M * 4 * +  M K gemv-f16-f32
  loop
  fill-guards
  w-f16 x-f32 y-got B M K op-matmul-f16
  s" f16 guards" check-guards
  y-ref y-got B M * 4 * bytes-eq? s" f16 matmul matches seq gemv" check

  \ 3. BF16
  B 0 ?do
    w-bf16  x-f32 i K * 4 * +  y-ref i M * 4 * +  M K gemv-bf16-f32
  loop
  fill-guards
  w-bf16 x-f32 y-got B M K op-matmul-bf16
  s" bf16 guards" check-guards
  y-ref y-got B M * 4 * bytes-eq? s" bf16 matmul matches seq gemv" check

  \ 4. F32
  B 0 ?do
    w-f32  x-f32 i K * 4 * +  y-ref i M * 4 * +  M K gemv-f32-f32
  loop
  fill-guards
  w-f32 x-f32 y-got B M K op-matmul-f32
  s" f32 guards" check-guards
  y-ref y-got B M * 4 * bytes-eq? s" f32 matmul matches seq gemv" check

  \ 5. GGML-compatible Q8_0 & F16
  B 0 ?do
    w-q8  x-q8a i qstride * +  y-ref i M * 4 * +  M K gemv-q8_0-q8_0-ggml
  loop
  w-q8 x-q8a y-got B M K matmul-q8_0-q8_0-ggml
  y-ref y-got B M * 4 * bytes-eq? s" q8_0 ggml matmul matches seq" check

  B 0 ?do
    w-f16  x-f32 i K * 4 * +  y-ref i M * 4 * +  M K gemv-f16-f32-ggml
  loop
  w-f16 x-f32 y-got B M K matmul-f16-f32-ggml
  y-ref y-got B M * 4 * bytes-eq? s" f16 ggml matmul matches seq" check ;

: test-zero-and-bounds ( -- )
  \ B = 0 and M = 0 must leave destination untouched
  fill-guards
  w-q8 x-q8a y-got 0 16 64 op-matmul-q8_0
  w-q8 x-q8a y-got 4 0  64 op-matmul-q8_0
  y-got c@ $5A = s" B=0/M=0 untouched" check
  s" B=0/M=0 guards" check-guards

  \ K = 0 writes B*M zeros without touching beyond B*M*4
  fill-guards
  w-q8  x-q8a y-got 3 5 0 op-matmul-q8_0
  15 0 do y-got i 4 * + l@ 0= s" K=0 q8 zero" check loop
  y-got 60 + c@ $5A = s" K=0 q8 exact extent" check

  fill-guards
  w-bf16 x-f32 y-got 3 5 0 op-matmul-bf16
  15 0 do y-got i 4 * + l@ 0= s" K=0 bf16 zero" check loop
  y-got 60 + c@ $5A = s" K=0 bf16 exact extent" check

  \ Negative dimensions rejected
  w-q8 x-q8a y-got -1 4 32 ['] op-matmul-q8_0 catch 0<> s" neg B rejected" check
  2drop 2drop 2drop
  w-f16 x-f32 y-got 2 -1 32 ['] op-matmul-f16 catch 0<> s" neg M rejected" check
  2drop 2drop 2drop
  w-bf16 x-f32 y-got 2 4 -32 ['] op-matmul-bf16 catch 0<> s" neg K rejected" check
  2drop 2drop 2drop

  \ Non-multiple-of-32 K rejected for Q8_0
  w-q8 x-q8a y-got 2 4 33 ['] op-matmul-q8_0 catch 0<> s" Q8 K%32!=0 rejected" check
  2drop 2drop 2drop
  x-f32 x-q8a 2 30 ['] op-quant-q8_0-batch catch 0<> s" quant K%32!=0 rejected" check
  2drop 2drop

  \ Overflow ceiling rejected
  BATCH-MAX-DIM 1+ 16 ['] batch-f32-bytes catch 0<> s" overflow B rejected" check
  2drop
  0 16 ['] batch-q8-bytes catch 0<> s" zero batch-q8-bytes rejected" check
  2drop
  8 128 batch-q8-bytes 8 4 * 34 * = s" batch-q8-bytes exact" check
  8 128 batch-f32-bytes 8 128 * 4 * = s" batch-f32-bytes exact" check ;

init-test-data
test-quant-and-bf16-prep
1  TM-MAX TK check-batch-size
2  TM-MAX TK check-batch-size
4  TM-MAX TK check-batch-size
5  TM-MAX TK check-batch-size
8  TM-MAX TK check-batch-size
16 TM-MAX TK check-batch-size
3  1      64 check-batch-size
7  2      96 check-batch-size
test-zero-and-bounds
." 009I4D_BATCH_CONTRACT_OK" cr
bye
