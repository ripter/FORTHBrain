\ R4: distinguish the validated model shapes from the general align4 rule.
require ../../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: qwen08b$ ( -- a n )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" ../localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;
: qwen27b$ ( -- a n )
  s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
    2drop s" ../localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then ;

\ These widths can take the uniform fallback at up to MAX-WORKERS
\ yet exceed the native Q8/F16/BF16 single-slice threshold.
: qwen-fallback-shapes ( -- n )
  0 brain-n-tensors 0 ?do
    i brain-tensor-ndims 2 = if
      i brain-tensor-type dup 8 = over 1 = or swap 30 = or if
        i 1 brain-tensor-ne dup 64 > swap MAX-WORKERS 4 * < and if
          i brain-tensor-name type cr 1+
        then
      then
    then
  loop ;

Create ids 760 , 123 , 42 , 41 , 876 , 984 ,
0 Value logits
0 Value keys
: custom-uniform ( tid nw m -- first count ) partition-uniform ;
: logits-bytes ( -- n ) fb-model-vocab 4 * ;
: keys-bytes ( -- n ) 6 q35-kv-dim-size 4 * * ;

: check-model-transition ( -- )
  0 fb-set-stream
  1 fb-set-batch-size
  logits-bytes allocate throw to logits
  keys-bytes allocate throw to keys
  ids 6 0 fb-generate-tokens drop
  cgen-logits-buf logits logits-bytes move
  3 0 q35-kv-k-ptr keys keys-bytes move
  32 fb-set-workers
  fb-cache-valid? s" align4 3 to 32: cache stayed eligible" check
  ids 6 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 6 = s" align4 3 to 32 reused six" check
  ids 6 0 fb-generate-tokens drop
  logits logits-bytes cgen-logits-buf logits-bytes compare 0=
    s" align4 3 to 32: exact full logits" check
  keys keys-bytes 3 0 q35-kv-k-ptr keys-bytes compare 0=
    s" align4 3 to 32: exact layer-3 keys" check
  ." ALIGN4_3_TO_32_REUSED_6_LOGITS_AND_KEYS_EXACT=1" cr

  ['] custom-uniform pool-set-partitioner
  3 fb-set-workers
  ids 6 0 fb-generate-tokens drop
  5 fb-set-workers
  pool-partition-identity ['] custom-uniform = s" custom XT survived worker change" check
  fb-cache-valid? 0= s" custom 3 to 5 invalidates state" check
  ids 6 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 0= s" custom 3 to 5 reused no old state" check
  ." CUSTOM_SAME_XT_3_TO_5_INVALIDATED_REUSED_0=1" cr
  ['] partition-align4 pool-set-partitioner
  logits free throw keys free throw ;

\ Native Q8 dot-product fixture: W and X use four blocks per row, with
\ deterministic signed values and non-power-of-two FP16 block scales.
65 constant rows
128 constant width
width 32 / 34 * constant row-bytes
Create weights rows row-bytes * allot
Create activation row-bytes allot
Create out3 rows 4 * allot
Create out17 rows 4 * allot
: fill-blocks ( addr blocks seed -- )
  { addr blocks seed }
  blocks 0 ?do
    addr i 34 * + { blk }
    $3800 i 173 * seed + 1023 and + blk w!
    32 0 ?do
      seed i 31 * + j 67 * + i j * 13 * + 255 mod 127 - blk i + 2 + c!
    loop
  loop ;
: different-rows ( -- n )
  0 rows 0 ?do
    out3 i 4 * + 4 out17 i 4 * + 4 compare 0<> if 1+ then
  loop ;

: test-fallback ( -- )
  weights rows width 32 / * 37 fill-blocks
  activation width 32 / 113 fill-blocks
  3 pool-init
  pool-partition-compat-nw { compatibility }
  weights activation out3 rows width pool-gemv-q8_0
  pool-destroy
  17 pool-init
  pool-partition-compat-nw compatibility =
    s" align4 compatibility token did not account for uniform fallback" check
  weights activation out17 rows width pool-gemv-q8_0
  pool-destroy
  ." ALIGN4_FALLBACK_SHAPE_M=65 K=128 WORKERS=3_TO_17 COMPAT_UNCHANGED=1 DIFFERENT_ROWS="
  different-rows . cr ;

fb-use-native
3 fb-set-workers
qwen08b$ 8 fb-open
." QWEN08B_FALLBACK_RANGE_MATRIX_COUNT=" qwen-fallback-shapes . cr
check-model-transition
fb-close

qwen27b$ brain-open
." QWEN27B_FALLBACK_RANGE_MATRIX_COUNT=" qwen-fallback-shapes . cr
brain-close

test-fallback
bye
