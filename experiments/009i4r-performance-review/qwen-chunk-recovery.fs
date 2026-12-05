\ Start from a committed prefix, cancel after the first suffix chunk, retry.
Variable allocation-countdown 0 allocation-countdown !
: allocate ( bytes -- addr ior )
  allocation-countdown @ if
    -1 allocation-countdown +!
    allocation-countdown @ 0= if drop 0 -59 exit then
  then
  allocate ;

require ../../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: small-qwen$ ( -- a n )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" ../localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;
fb-use-native
3 fb-set-workers
small-qwen$ 9 fb-open

Create q-ids 760 , 123 , 42 , 41 , 876 , 984 , 86 , 137 , 3 ,
Create expected-logits fb-model-vocab 4 * allot
Create expected-kv q35-kv-dim-size 4 * 6 * allot
Variable length-at-cancel
: cancel-after-chunk ( phase done total -- )
  drop 3 = swap PROGRESS-PREFILL = and if
    fb-context-used length-at-cancel !
    -941 throw
  then ;

: scratch-allocation-fault ( -- )
  7 fb-set-batch-size
  3 allocation-countdown !
  q-ids 9 0 ['] fb-generate-tokens catch
  dup -59 = s" third batch allocation failed" check
  >r 2drop drop r>
  ." BATCH_OOM=" . ."  CAP=" q35b-cap @ .
  ."  ADVERTISED_BYTES=" fb-batch-scratch-bytes .
  ."  LIVE_BYTES=" q35b-xa 0<> q35b-xb 0<> and q35b-norm 0= and
    if 7 q35-d-model @ batch-f32-bytes 2* else -1 then . cr
  fb-cache-valid? 0= cgen-busy @ 0= and s" batch OOM invalidated without wedging" check
  q-ids 9 0 fb-generate-tokens-incremental drop
  expected-logits fb-model-vocab 4 * cgen-logits-buf fb-model-vocab 4 * compare 0=
    s" batch OOM retry exactly matched sequential logits" check
  ." BATCH_OOM_RETRY_EXACT=1" cr ;

: rejected-pool-submission ( -- )
  111 gemm-j-M !
  pool-acquire
  0 0 0 3 65 32 ['] pool-gemm-q8_0 catch
  dup 0<> s" submission rejected with the pool locked" check
  drop 2drop 2drop 2drop
  ." REJECTED_GEMM_JOB_ROWS=" gemm-j-M @ . cr
  pool-release ;

: run-review ( -- )
  0 fb-set-stream
  1 fb-set-batch-size
  q-ids 9 0 fb-generate-tokens drop
  cgen-logits-buf expected-logits fb-model-vocab 4 * move
  q-ids 4 0 fb-generate-tokens drop
  5 fb-set-workers
  fb-cache-valid? s" built-in parallel-to-parallel configuration remains valid" check
  3 fb-set-batch-size
  ['] cancel-after-chunk fb-set-progress
  q-ids 9 0 ['] fb-generate-tokens-incremental catch
  dup -941 = s" original cancellation preserved" check
  >r 2drop drop r>
  ." CANCEL_IOR=" . ."  USED_INSIDE_CALLBACK=" length-at-cancel @ .
  ."  USED_AFTER_ROLLBACK=" fb-context-used . cr
  length-at-cancel @ 7 = s" first suffix chunk committed before cancellation" check
  fb-context-used 4 = s" committed boundary restored" check
  fb-cache-valid? 0= cgen-busy @ 0= and s" state invalidated and generation unlocked" check
  fb-progress-off
  q-ids 9 0 fb-generate-tokens-incremental drop
  fb-last-replay-reason CGEN-REPLAY-INVALID = s" retry replayed invalidated state" check
  fb-last-effective-batch 3 = s" retry was actually batched" check
  fb-context-used 9 = s" exact capacity reached" check
  expected-logits fb-model-vocab 4 * cgen-logits-buf fb-model-vocab 4 * compare 0=
    s" full retry exactly matches sequential logits" check
  ." QWEN_CANCEL_RETRY_LOGITS_EXACT=1" cr
  scratch-allocation-fault
  rejected-pool-submission

  \ A supported low-level worker policy can change where odd Q8 rows use a
  \ different reduction tree, without changing any of the saved kernel XTs.
  3 fb-set-workers
  1 fb-set-batch-size
  q-ids 6 0 fb-generate-tokens drop
  cgen-logits-buf expected-logits fb-model-vocab 4 * move
  q35-kv-dim-size 4 * 6 * { nbytes }
  3 0 q35-kv-k-ptr expected-kv nbytes move
  ['] partition-uniform pool-set-partitioner
  ." PARTITION_CHANGED_CACHE_VALID=" fb-cache-valid? 0<> abs . cr
  q-ids 6 0 fb-generate-tokens-incremental drop
  ." PARTITION_CHANGED_REUSED=" fb-last-reused-tokens . cr
  expected-logits fb-model-vocab 4 * cgen-logits-buf fb-model-vocab 4 * compare 0=
    s" zero-suffix reused old logits" check
  q-ids 6 0 fb-generate-tokens drop
  ." PARTITION_CHANGED_LOGITS_EQUAL_REPLAY=" expected-logits fb-model-vocab 4 *
     cgen-logits-buf fb-model-vocab 4 * compare 0= abs . cr
  ." PARTITION_CHANGED_LAYER3_KEYS_EQUAL_REPLAY=" expected-kv nbytes
     3 0 q35-kv-k-ptr nbytes compare 0= abs . cr
  ['] partition-align4 pool-set-partitioner
  fb-close ;

run-review
." QWEN_CHUNK_RECOVERY_COMPLETE" cr
bye
