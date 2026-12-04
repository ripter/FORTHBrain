\ FORTHBrain Experiment R001.1 — Forth Operations Harness
\ Executes FORTHBrain's existing portable and native kernels on flat binary
\ test vectors for comparison against the independent mathematical oracle and
\ pinned GGML.

require ../../../src/nn-ops.fs
require ../../../src/quantize.fs
require ../../../src/bf16.fs
require ../../../src/qwen35-recurrent.fs

\ Load native libraries if FORTHBRAIN_LOAD_NATIVE=1
s" FORTHBRAIN_LOAD_NATIVE" getenv nip [IF]
  require ../../../src/arm64/bind-quantize.fs
  require ../../../src/arm64/bind-q8_0-q8_0.fs
  require ../../../src/arm64/bind-bf16.fs
  require ../../../src/ssm-native.fs
[THEN]

: read-file-alloc ( c-addr u -- buf n )
  r/o bin open-file throw { fd }
  fd file-size throw drop { sz }
  sz 1 max allocate throw { buf }
  buf sz fd read-file throw { n }
  fd close-file throw
  n sz <> if s" short read" exception throw then
  buf sz ;

: write-file-buf ( buf n c-addr u -- )
  w/o bin create-file throw { fd }
  fd write-file throw
  fd close-file throw ;

: env-req ( c-addr u -- c-addr2 u2 )
  getenv dup 0= if s" missing required env var" exception throw then ;

: env-int ( c-addr u -- n )
  env-req s>number? 0= if s" invalid integer env var" exception throw then drop ;

: env-float ( c-addr u -- ) ( F: -- r )
  env-req >float 0= if s" invalid float env var" exception throw then ;

: run-rmsnorm ( -- )
  s" R001_X" env-req read-file-alloc drop { bx }
  s" R001_W" env-req read-file-alloc drop { bw }
  s" R001_N" env-int { n }
  s" R001_EPS" env-float { F: eps }
  n 4 * allocate throw { by }
  s" R001_MODE" env-req s" ggml" compare 0= if
    bx bw by n eps rms-norm-f32-ggml
  else
    bx bw by n eps rms-norm-f32
  then
  by n 4 * s" R001_OUT" env-req write-file-buf
  by free throw bw free throw bx free throw ;

: run-quant-q8 ( -- )
  s" R001_X" env-req read-file-alloc drop { bx }
  s" R001_N" env-int { n }
  n 5 rshift 34 * { qbytes }
  qbytes allocate throw { bq }
  s" R001_MODE" env-req s" neon" compare 0= if
    [defined] quantize-f32>q8_0-forth-neon [IF]
      bx bq n quantize-f32>q8_0-forth-neon
    [ELSE]
      s" neon not loaded" exception throw
    [THEN]
  else
    bx bq n quantize-f32>q8_0-scalar
  then
  bq qbytes s" R001_OUT" env-req write-file-buf
  bq free throw bx free throw ;

: run-gemv-q8 ( -- )
  s" R001_W" env-req read-file-alloc drop { bw }
  s" R001_X" env-req read-file-alloc drop { bx }
  s" R001_M" env-int { M }
  s" R001_K" env-int { K }
  K 5 rshift 34 * allocate throw { bxq }
  M 4 * allocate throw { by }
  s" R001_XISQ8" getenv dup 0> if
    s" 1" compare 0= if
      bx bxq K 5 rshift 34 * move
    else
      bx bxq K quantize-f32>q8_0-scalar
    then
  else
    2drop bx bxq K quantize-f32>q8_0-scalar
  then
  s" R001_MODE" env-req 2dup s" ggml" compare 0= if
    2drop bw bxq by M K gemv-q8_0-q8_0-ggml
  else 2dup s" fused2" compare 0= if
    2drop
    [defined] gemv-q8_0-q8_0-forth-fused2 [IF]
      bw bxq by M K gemv-q8_0-q8_0-forth-fused2
    [ELSE]
      s" fused2 not loaded" exception throw
    [THEN]
  else
    2drop bw bxq by M K gemv-q8_0-q8_0-scalar
  then then
  by M 4 * s" R001_OUT" env-req write-file-buf
  by free throw bxq free throw bx free throw bw free throw ;

: run-gemv-bf16 ( -- )
  s" R001_W" env-req read-file-alloc drop { bw }
  s" R001_X" env-req read-file-alloc drop { bx }
  s" R001_M" env-int { M }
  s" R001_K" env-int { K }
  K 4 * allocate throw { bscr }
  M 4 * allocate throw { by }
  s" R001_MODE" env-req 2dup s" reference" compare 0= if
    2drop
    bx bscr K bf16-prepare-bf16 { xp }
    bw xp by M K gemv-bf16-f32
  else 2dup s" fused2_preserve" compare 0= if
    2drop
    [defined] gemv-bf16-f32-forth-fused2 [IF]
      bw bx by M K gemv-bf16-f32-forth-fused2
    [ELSE]
      s" bf16 fused2 not loaded" exception throw
    [THEN]
  else 2dup s" fused2_reference" compare 0= if
    2drop
    bx bscr K bf16-prepare-bf16 { xp }
    [defined] gemv-bf16-f32-forth-fused2 [IF]
      bw xp by M K gemv-bf16-f32-forth-fused2
    [ELSE]
      s" bf16 fused2 not loaded" exception throw
    [THEN]
  else
    2drop
    bw bx by M K gemv-bf16-f32
  then then then
  by M 4 * s" R001_OUT" env-req write-file-buf
  by free throw bscr free throw bx free throw bw free throw ;

: run-deltanet ( -- )
  s" R001_ST"   env-req read-file-alloc drop { bst }
  s" R001_Q"    env-req read-file-alloc drop { bq }
  s" R001_K"    env-req read-file-alloc drop { bk }
  s" R001_V"    env-req read-file-alloc drop { bv }
  s" R001_G"    env-req read-file-alloc drop { bg }
  s" R001_BETA" env-req read-file-alloc drop { bbeta }
  s" R001_NV"   env-int { nv }
  s" R001_NK"   env-int { nk }
  s" R001_SK"   env-int { sk }
  nv 8 * allocate throw { bdecay }
  nv sk * 4 * allocate throw { bout }
  nv 0 ?do
    bg i 4 * + sf@ fexp bdecay i 8 * + df!
  loop
  s" R001_MODE" env-req s" native" compare 0= if
    [defined] ssm-delta-f32-native [IF]
      bst bq bk bv bdecay bbeta bout nv nk sk ssm-delta-f32-native
    [ELSE]
      s" ssm native not loaded" exception throw
    [THEN]
  else
    bst bq bk bv bdecay bbeta bout nv nk sk ssm-delta-f32
  then
  bout nv sk * 4 * s" R001_OUT" env-req write-file-buf
  bst nv sk * sk * 4 * s" R001_STOUT" env-req write-file-buf
  bout free throw bdecay free throw bbeta free throw bg free throw
  bv free throw bk free throw bq free throw bst free throw ;

: run-gated-norm ( -- )
  s" R001_O"   env-req read-file-alloc drop { bo }
  s" R001_W"   env-req read-file-alloc drop { bw }
  s" R001_Z"   env-req read-file-alloc drop { bz }
  s" R001_NV"  env-int { nv }
  s" R001_SK"  env-int { sk }
  s" R001_EPS" env-float { F: eps }
  nv sk * 4 * allocate throw { bout }
  s" R001_MODE" env-req s" ggml" compare 0= if
    ['] rms-norm-f32-ggml is op-rmsnorm
  else
    ['] rms-norm-f32 is op-rmsnorm
  then
  nv 0 ?do
    bo i sk * 4 * +  bw  bout i sk * 4 * +  sk  eps  op-rmsnorm
  loop
  nv sk * 0 ?do
    bout i 4 * + sf@
    bz i 4 * + sf@ fdup fnegate fexp 1e f+ f/ f*
    bout i 4 * + sf!
  loop
  bout nv sk * 4 * s" R001_OUT" env-req write-file-buf
  bout free throw bz free throw bw free throw bo free throw ;

: run-swiglu ( -- )
  s" R001_GATE" env-req read-file-alloc drop { bg }
  s" R001_UP"   env-req read-file-alloc drop { bu }
  s" R001_N"    env-int { n }
  n 4 * allocate throw { bout }
  bg bu bout n silu-mul-f32
  bout n 4 * s" R001_OUT" env-req write-file-buf
  bout free throw bu free throw bg free throw ;

: run-dot-f32 ( -- )
  s" R001_X" env-req read-file-alloc drop { bx }
  s" R001_Y" env-req read-file-alloc drop { by }
  s" R001_N" env-int { n }
  4 allocate throw { bout }
  bx by n dot-f32 bout sf!
  bout 4 s" R001_OUT" env-req write-file-buf
  bout free throw by free throw bx free throw ;

: main ( -- )
  s" R001_OP" env-req
  2dup s" rmsnorm"    compare 0= if 2drop run-rmsnorm    exit then
  2dup s" quant_q8"   compare 0= if 2drop run-quant-q8   exit then
  2dup s" gemv_q8"    compare 0= if 2drop run-gemv-q8    exit then
  2dup s" gemv_bf16"  compare 0= if 2drop run-gemv-bf16  exit then
  2dup s" deltanet"   compare 0= if 2drop run-deltanet   exit then
  2dup s" gated_norm" compare 0= if 2drop run-gated-norm exit then
  2dup s" swiglu"     compare 0= if 2drop run-swiglu     exit then
  2dup s" dot_f32"    compare 0= if 2drop run-dot-f32    exit then
  2drop s" unknown R001_OP" exception throw ;

main bye
