\ FORTHBrain 009I.4R.1 — Qwen3.5-0.8B state reuse and batch remediation.
\ Covers R4 (worker-partition invalidation), R7 (transactional batch scratch)
\ and R8 (rejected pool submission ordering).

Variable allocation-countdown 0 allocation-countdown !
: allocate ( bytes -- addr ior )
  allocation-countdown @ if
    -1 allocation-countdown +!
    allocation-countdown @ 0= if drop 0 -59 exit then
  then
  allocate ;

require ../forthbrain.fs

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
q35-kv-dim-size 4 * 8 * constant kv-scan-bytes
Create align4-logits fb-model-vocab 4 * allot
Create uniform-logits fb-model-vocab 4 * allot
Create align4-kv kv-scan-bytes allot
Create uniform-kv kv-scan-bytes allot
Create replay-kv kv-scan-bytes allot
Variable length-at-cancel 0 length-at-cancel !

: cancel-after-chunk ( phase done total -- )
  drop 3 = swap PROGRESS-PREFILL = and if
    fb-context-used length-at-cancel !
    -941 throw
  then ;

: snapshot-kv ( src dst n -- )
  q35-kv-dim-size 4 * * move ;
: seven-kv-bytes ( -- n ) 7 q35-kv-dim-size 4 * * ;

: batch-free? ( -- flag )
  q35b-xa 0= q35b-xb 0= and q35b-norm 0= and q35b-res 0= and
  q35b-bufa 0= and q35b-bufb 0= and q35b-bufc 0= and
  q35b-beta 0= and q35b-alpha 0= and q35b-q8 0= and q35b-bf16 0= and ;

: scratch-allocation-fault ( -- )
  7 fb-set-batch-size
  3 allocation-countdown !
  q-ids 9 0 ['] fb-generate-tokens catch
  dup -59 = s" third batch allocation failed" check
  >r 2drop drop r>
  ." BATCH_OOM=" . ."  CAP=" q35b-cap @ .
  ."  ADVERTISED_BYTES=" fb-batch-scratch-bytes .
  ."  LIVE_VALUES_FREE=" batch-free? if 1 else 0 then . cr
  q35b-cap @ 0= s" failed batch retained no capacity" check
  fb-batch-scratch-bytes 0= s" failed batch advertised no bytes" check
  batch-free? s" failed batch released every partial buffer" check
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
  gemm-j-M @ 111 = s" rejected submission did not publish job rows" check
  ." REJECTED_GEMM_JOB_ROWS_UNCHANGED=1" cr
  pool-release ;

: cancellation-and-recovery ( -- )
  0 fb-set-stream
  1 fb-set-batch-size
  q-ids 9 0 fb-generate-tokens drop
  cgen-logits-buf expected-logits fb-model-vocab 4 * move
  q-ids 4 0 fb-generate-tokens drop
  5 fb-set-workers
  fb-cache-valid? s" built-in align4 parallel-to-parallel remains valid" check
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
  ." QWEN_CANCEL_RETRY_LOGITS_EXACT=1" cr ;

: partition-change ( -- )
  3 fb-set-workers
  1 fb-set-batch-size
  q-ids 6 0 fb-generate-tokens drop
  cgen-logits-buf align4-logits fb-model-vocab 4 * move
  3 0 q35-kv-k-ptr align4-kv 6 snapshot-kv

  \ A supported low-level worker policy can move a row onto an odd Q8 tail
  \ with a different reduction tree without changing any saved kernel XT.
  ['] partition-uniform pool-set-partitioner
  fb-cache-valid? 0= s" partition policy change invalidates cache" check
  q-ids 6 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 0= s" invalidated partition state is not reused" check
  fb-last-full-replay? s" partition change forced full replay" check
  fb-context-used 6 = s" replayed boundary is exact" check
  cgen-logits-buf uniform-logits fb-model-vocab 4 * move
  3 0 q35-kv-k-ptr uniform-kv 6 snapshot-kv
  align4-logits fb-model-vocab 4 * uniform-logits fb-model-vocab 4 * compare 0=
    if ." PARTITION_POLICY_NUMERICS_DIFFER=0" else ." PARTITION_POLICY_NUMERICS_DIFFER=1" then cr

  \ Full replay under the new policy is the independent oracle.
  q-ids 6 0 fb-generate-tokens drop
  uniform-logits fb-model-vocab 4 * cgen-logits-buf fb-model-vocab 4 * compare 0=
    s" partition-changed incremental replay matches forced replay logits" check
  3 0 q35-kv-k-ptr replay-kv 6 snapshot-kv
  uniform-kv kv-scan-bytes replay-kv kv-scan-bytes compare 0=
    s" partition-changed replay matches forced layer-3 keys" check
  ." PARTITION_INVALIDATION_REPLAY_EXACT=1" cr

  \ Continue under the new configuration and compare against forced replay.
  q-ids 7 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 6 = s" uniform-policy continuation reused six tokens" check
  cgen-logits-buf uniform-logits fb-model-vocab 4 * move
  3 0 q35-kv-k-ptr uniform-kv 7 snapshot-kv
  q-ids 7 0 fb-generate-tokens drop
  uniform-logits fb-model-vocab 4 * cgen-logits-buf fb-model-vocab 4 * compare 0=
    s" uniform-policy continuation matches forced replay logits" check
  3 0 q35-kv-k-ptr replay-kv 7 snapshot-kv
  uniform-kv seven-kv-bytes replay-kv seven-kv-bytes compare 0=
    s" uniform-policy continuation matches forced layer-3 keys" check
  ." PARTITION_CONTINUATION_MATCHES_REPLAY=1" cr

  ['] partition-align4 pool-set-partitioner
  fb-cache-valid? 0= s" restoring align4 invalidates uniform state" check ;

: run-review ( -- )
  cancellation-and-recovery
  scratch-allocation-fault
  rejected-pool-submission
  partition-change
  fb-close ;

run-review
." 009I4R1_QWEN08B_OK" cr
bye
