\ Experiment 009I.4D Milestone B — Native ARM64 Batched GEMM Exactness & Pool Tests.
\ Verifies 0-byte-diff bit-identity of Forth-authored ARM64 NEON+SDOT batched GEMM
\ kernels (Q8_0, BF16, FP16) and worker-pool dispatchers against sequential native
\ fused2 GEMVs across odd/even B, M, K, unaligned pointers, zero bounds, worker
\ counts 1..10, and real Qwen3.5-0.8B weight matrices.

require ../src/brain.fs
require ../src/backends.fs
require ../src/f16-native.fs
require ../src/bf16-native.fs
require ../src/model-native.fs
require ../src/gemm-native.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: bytes-eq? ( a b n -- flag ) { a b n } a n b n compare 0= ;

20  constant NB-MAX
520 constant NM-MAX
192 constant NK-MAX
64  constant NGUARD

\ Extra 16 bytes for intentional +1/+2/+3 unaligned pointer tests
Create nw-f32  NM-MAX NK-MAX * 4 * 16 + allot
Create nw-f16  NM-MAX NK-MAX * 2 * 16 + allot
Create nw-bf16 NM-MAX NK-MAX * 2 * 16 + allot
Create nw-q8   NM-MAX NK-MAX 5 rshift 34 * * 16 + allot

Create nx-f32  NB-MAX NK-MAX * 4 * 16 + allot
Create nx-q8   NB-MAX NK-MAX 5 rshift 34 * * 16 + allot

Create ny-ref      NB-MAX NM-MAX * 4 * allot
Create ny-guard-lo NGUARD allot
Create ny-got      NB-MAX NM-MAX * 4 * allot
Create ny-guard-hi NGUARD allot

: reset-guards ( -- )
  ny-guard-lo NGUARD $A5 fill
  ny-got NB-MAX NM-MAX * 4 * $5A fill
  ny-guard-hi NGUARD $A5 fill ;

: verify-guards ( a u -- )
  { ma mu }
  NGUARD 0 do
    ny-guard-lo i + c@ $A5 = ma mu check
    ny-guard-hi i + c@ $A5 = ma mu check
  loop ;

: fill-synth ( woff xoff K -- )
  { woff xoff K | qstride }
  K 31 + 5 rshift 34 * to qstride
  NM-MAX K * 0 do
    i 29 * 101 mod 50 - s>f 0.0625e f* { F: v }
    v nw-f32 i 4 * + sf!
    v f>f16  nw-f16  woff + i 2 * + u16!
    v f>bf16 nw-bf16 woff + i 2 * + u16!
  loop
  K 31 and 0= K 0> and if
    NM-MAX 0 do
      nw-f32 i K * 4 * +
      nw-q8 woff + i qstride * +
      K quantize-f32>q8_0-forth-neon
    loop
  then
  NB-MAX K * 0 do
    i 43 * 89 mod 44 - s>f 0.046875e f* { F: vx }
    vx nx-f32 xoff + i 4 * + sf!
  loop
  K 31 and 0= K 0> and if
    NB-MAX 0 do
      nx-f32 xoff + i K * 4 * +
      nx-q8  xoff + i qstride * +
      K quantize-f32>q8_0-forth-neon
    loop
  then ;

: check-q8-shape ( woff xoff B M K -- )
  { woff xoff B M K | qstride }
  K 5 rshift 34 * to qstride
  B 0 ?do
    nw-q8 woff +
    nx-q8 xoff + i qstride * +
    ny-ref i M * 4 * +
    M K gemv-q8_0-q8_0-forth-fused2
  loop
  reset-guards
  nw-q8 woff +  nx-q8 xoff +  ny-got  B M K gemm-q8_0-q8_0-forth-neon
  s" q8 single guards" verify-guards
  ny-ref ny-got B M * 4 * bytes-eq? s" q8 gemm == fused2" check

  pool-active @ if
    reset-guards
    nw-q8 woff +  nx-q8 xoff +  ny-got  B M K pool-gemm-q8_0
    s" q8 pool guards" verify-guards
    ny-ref ny-got B M * 4 * bytes-eq? s" q8 pool-gemm == fused2" check
  then ;

: check-u16-shape ( woff xoff B M K -- )
  { woff xoff B M K | xstride }
  K 4 * to xstride

  \ BF16
  B 0 ?do
    nw-bf16 woff +
    nx-f32  xoff + i xstride * +
    ny-ref  i M * 4 * +
    M K gemv-bf16-f32-forth-fused2
  loop
  reset-guards
  nw-bf16 woff +  nx-f32 xoff +  ny-got  B M K gemm-bf16-f32-forth-neon
  s" bf16 single guards" verify-guards
  ny-ref ny-got B M * 4 * bytes-eq? s" bf16 gemm == fused2" check
  pool-active @ if
    reset-guards
    nw-bf16 woff +  nx-f32 xoff +  ny-got  B M K pool-gemm-bf16
    s" bf16 pool guards" verify-guards
    ny-ref ny-got B M * 4 * bytes-eq? s" bf16 pool-gemm == fused2" check
  then

  \ FP16
  B 0 ?do
    nw-f16 woff +
    nx-f32 xoff + i xstride * +
    ny-ref i M * 4 * +
    M K gemv-f16-f32-forth-fused2
  loop
  reset-guards
  nw-f16 woff +  nx-f32 xoff +  ny-got  B M K gemm-f16-f32-forth-neon
  s" f16 single guards" verify-guards
  ny-ref ny-got B M * 4 * bytes-eq? s" f16 gemm == fused2" check
  pool-active @ if
    reset-guards
    nw-f16 woff +  nx-f32 xoff +  ny-got  B M K pool-gemm-f16
    s" f16 pool guards" verify-guards
    ny-ref ny-got B M * 4 * bytes-eq? s" f16 pool-gemm == fused2" check
  then ;

: test-zero-native ( -- )
  reset-guards
  nw-q8 nx-q8 ny-got 0 32 64 gemm-q8_0-q8_0-forth-neon
  nw-q8 nx-q8 ny-got 4 0  64 gemm-q8_0-q8_0-forth-neon
  nw-bf16 nx-f32 ny-got 0 32 64 gemm-bf16-f32-forth-neon
  nw-f16  nx-f32 ny-got 4 0  64 gemm-f16-f32-forth-neon
  ny-got c@ $5A = s" native B=0/M=0 untouched" check
  s" native B=0/M=0 guards" verify-guards

  reset-guards
  nw-q8 nx-q8 ny-got 3 7 0 gemm-q8_0-q8_0-forth-neon
  21 0 do ny-got i 4 * + l@ 0= s" native q8 K=0 zero" check loop
  ny-got 84 + c@ $5A = s" native q8 K=0 exact extent" check

  reset-guards
  nw-bf16 nx-f32 ny-got 3 7 0 gemm-bf16-f32-forth-neon
  21 0 do ny-got i 4 * + l@ 0= s" native bf16 K=0 zero" check loop
  ny-got 84 + c@ $5A = s" native bf16 K=0 exact extent" check

  reset-guards
  nw-f16 nx-f32 ny-got 3 7 0 gemm-f16-f32-forth-neon
  21 0 do ny-got i 4 * + l@ 0= s" native f16 K=0 zero" check loop
  ny-got 84 + c@ $5A = s" native f16 K=0 exact extent" check ;

: run-shape-sweep ( -- )
  \ Q8_0: odd/even K blocks (32, 64, 96, 128, 160), odd/even M, B=1..17
  0 0 32  fill-synth
  0 0 1   1   32 check-q8-shape
  0 0 3   2   32 check-q8-shape
  0 0 5   3   32 check-q8-shape
  0 0 8   65  32 check-q8-shape

  0 0 96  fill-synth
  0 0 1   15  96 check-q8-shape
  0 0 2   16  96 check-q8-shape
  0 0 4   48  96 check-q8-shape
  0 0 7   129 96 check-q8-shape
  0 0 16  256 96 check-q8-shape
  0 0 17  513 96 check-q8-shape

  \ Unaligned +1 and +3 offsets for Q8_0
  1 3 160 fill-synth
  1 3 4   65  160 check-q8-shape
  1 3 9   128 160 check-q8-shape

  \ BF16 & FP16: K = 1, 7, 8, 9, 15, 16, 17, 24, 25, 128 across odd/even M & B
  0 0 1   fill-synth  0 0 5  7   1   check-u16-shape
  0 0 7   fill-synth  0 0 6  9   7   check-u16-shape
  0 0 8   fill-synth  0 0 7  15  8   check-u16-shape
  0 0 9   fill-synth  0 0 9  17  9   check-u16-shape
  0 0 15  fill-synth  0 0 3  33  15  check-u16-shape
  0 0 16  fill-synth  0 0 8  64  16  check-u16-shape
  0 0 24  fill-synth  0 0 11 129 24  check-u16-shape
  0 0 25  fill-synth  0 0 12 129 25  check-u16-shape
  0 0 128 fill-synth
  0 0 1   256 128 check-u16-shape
  0 0 2   256 128 check-u16-shape
  0 0 4   256 128 check-u16-shape
  0 0 8   513 128 check-u16-shape
  0 0 16  512 128 check-u16-shape
  0 0 17  513 128 check-u16-shape

  \ Unaligned +2/+4 offsets for BF16/FP16
  2 4 128 fill-synth
  2 4 7   129 128 check-u16-shape ;

: test-real-08b-weights ( -- )
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  2dup file-status nip if 2drop exit then
  brain-open
  8 1024 * 4 * allocate throw { rx }
  8 1024 batch-q8-bytes allocate throw { rxq }
  8 4096 * 4 * allocate throw { ry-ref }
  8 4096 * 4 * allocate throw { ry-got }
  8 1024 * 0 do
    i 37 * 97 mod 48 - s>f 0.03125e f* rx i 4 * + sf!
  loop
  rx rxq 8 1024 quantize-f32>q8_0-batch-default

  \ Q8_0 blk.0.ffn_gate.weight [3584, 1024]
  s" blk.0.ffn_gate.weight" brain-tensor-find brain-tensor-data drop { wq8 }
  8 0 do
    wq8  rxq i 32 34 * * +  ry-ref i 3584 * 4 * +  3584 1024 pool-gemv-q8_0
  loop
  wq8 rxq ry-got 8 3584 1024 pool-gemm-q8_0
  ry-ref ry-got 8 3584 * 4 * bytes-eq? s" 0.8B blk.0.ffn_gate 0-byte diff" check

  \ F16 blk.3.attn_q.weight [4096, 1024]
  s" blk.3.attn_q.weight" brain-tensor-find brain-tensor-data drop { wf16 }
  8 0 do
    wf16  rx i 1024 * 4 * +  ry-ref i 4096 * 4 * +  4096 1024 pool-gemv-f16
  loop
  wf16 rx ry-got 8 4096 1024 pool-gemm-f16
  ry-ref ry-got 8 4096 * 4 * bytes-eq? s" 0.8B blk.3.attn_q 0-byte diff" check

  rx free throw  rxq free throw  ry-ref free throw  ry-got free throw
  brain-close ;

test-zero-native
run-shape-sweep

30000 pool-set-spin
2 pool-init  run-shape-sweep  pool-destroy
4 pool-init  run-shape-sweep  pool-destroy
8 pool-init  run-shape-sweep  test-real-08b-weights  pool-destroy
10 pool-init run-shape-sweep  pool-destroy

." 009I4D_NATIVE_GEMM_OK" cr
bye
