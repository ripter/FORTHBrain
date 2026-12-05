\ Experiment 009I.4D Milestone C — Comprehensive Batched Prefill Validation on Qwen3.5-0.8B.
\ Validates 0-byte-diff numerical identity across batch sizes {1, 2, 4, 8, 16},
\ uneven batches, short prompts, capacity boundaries, nonzero pos0, portable
\ precision & reference profiles, 1w & 8w native backends, 5-turn incremental
\ reuse, pending-token continuation, full-replay fallback, hook & custom-op
\ sequential fallback, progress chunk reporting, and mid-batch failure rollback.

require ../forthbrain.fs
require ../src/qwen35-model.fs
require ../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: bytes-eq? ( a b n -- flag ) { a b n } a n b n compare 0= ;
: small$ ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

\ Full hybrid state snapshot for 0-byte-diff verification
0 Value bs-hidden
0 Value bs-logits
0 Value bs-kv-k
0 Value bs-kv-v
0 Value bs-kv-pos
0 Value bs-rec
0 Value bs-conv
0 Value bs-hist
Variable bs-used      0 bs-used !
Variable bs-kv-len    0 bs-kv-len !
Variable bs-r-len     0 bs-r-len !
Variable bs-r-lastpos 0 bs-r-lastpos !
Variable bs-ng        0 bs-ng !
Create bs-gen-ids 64 cells allot

0 Value bs-kv-layer-bytes
0 Value bs-kv-slot-bytes
0 Value bs-kv-nfull
0 Value bs-rec-bytes
0 Value bs-conv-bytes
0 Value bs-hidden-bytes
0 Value bs-logits-bytes

: alloc-bs ( -- )
  fb-model-width 4 * to bs-hidden-bytes
  fb-model-vocab 4 * to bs-logits-bytes
  q35-n-full @ to bs-kv-nfull
  q35-kv-layer-bytes to bs-kv-layer-bytes
  q35-kv-dim @ 4 * to bs-kv-slot-bytes
  q35r-n-linear @ q35r-rec-layer-bytes * to bs-rec-bytes
  q35r-n-linear @ q35r-conv-layer-bytes * to bs-conv-bytes
  bs-hidden-bytes allocate throw to bs-hidden
  bs-logits-bytes allocate throw to bs-logits
  bs-kv-nfull fb-context-capacity * bs-kv-slot-bytes * allocate throw to bs-kv-k
  bs-kv-nfull fb-context-capacity * bs-kv-slot-bytes * allocate throw to bs-kv-v
  fb-context-capacity cells allocate throw to bs-kv-pos
  bs-rec-bytes allocate throw to bs-rec
  bs-conv-bytes allocate throw to bs-conv
  fb-context-capacity cells allocate throw to bs-hist ;

: free-bs ( -- )
  bs-hidden free throw  bs-logits free throw
  bs-kv-k free throw    bs-kv-v free throw  bs-kv-pos free throw
  bs-rec free throw     bs-conv free throw  bs-hist free throw ;

: capture-bs ( -- )
  fb-context-used bs-used !
  q35-kv-len bs-kv-len !
  q35r-len @ bs-r-len !
  q35r-last-pos @ bs-r-lastpos !
  fb-last-token-count bs-ng !
  cgen-out-ids bs-gen-ids bs-ng @ 64 min cells move
  q35m-hidden drop bs-hidden bs-hidden-bytes move
  cgen-logits-buf bs-logits bs-logits-bytes move
  bs-kv-nfull 0 ?do
    q35-k-base i bs-kv-layer-bytes * +
    bs-kv-k i bs-used @ bs-kv-slot-bytes * * +
    bs-used @ bs-kv-slot-bytes * move
    q35-v-base i bs-kv-layer-bytes * +
    bs-kv-v i bs-used @ bs-kv-slot-bytes * * +
    bs-used @ bs-kv-slot-bytes * move
  loop
  q35-pos-base bs-kv-pos bs-used @ cells move
  q35r-rec-base bs-rec bs-rec-bytes move
  q35r-conv-base bs-conv bs-conv-bytes move
  fb-context-history drop bs-hist bs-used @ cells move ;

: verify-bs ( msg-a msg-u -- )
  { ma mu }
  fb-context-used bs-used @ = ma mu check
  q35-kv-len bs-kv-len @ = ma mu check
  q35r-len @ bs-r-len @ = ma mu check
  q35r-last-pos @ bs-r-lastpos @ = ma mu check
  fb-last-token-count bs-ng @ = ma mu check
  cgen-out-ids bs-gen-ids bs-ng @ 64 min cells bytes-eq? ma mu check
  q35m-hidden drop bs-hidden bs-hidden-bytes bytes-eq? ma mu check
  cgen-logits-buf bs-logits bs-logits-bytes bytes-eq? ma mu check
  bs-kv-nfull 0 ?do
    q35-k-base i bs-kv-layer-bytes * +
    bs-kv-k i bs-used @ bs-kv-slot-bytes * * +
    bs-used @ bs-kv-slot-bytes * bytes-eq? ma mu check
    q35-v-base i bs-kv-layer-bytes * +
    bs-kv-v i bs-used @ bs-kv-slot-bytes * * +
    bs-used @ bs-kv-slot-bytes * bytes-eq? ma mu check
  loop
  q35-pos-base bs-kv-pos bs-used @ cells bytes-eq? ma mu check
  q35r-rec-base bs-rec bs-rec-bytes bytes-eq? ma mu check
  q35r-conv-base bs-conv bs-conv-bytes bytes-eq? ma mu check
  fb-context-history drop bs-hist bs-used @ cells bytes-eq? ma mu check ;

Create t-ids 512 cells allot
Create t-ids2 512 cells allot
Create t-msg 32768 allot
Create t-asst 4096 allot

: fill-det-ids ( n -- )
  0 ?do
    i 8 mod case
      0 of 760 endof   1 of 3841 endof  2 of 13477 endof 3 of 2614 endof
      4 of 315 endof   5 of 279 endof   6 of 1614 endof  374
    endcase
    t-ids i cells + !
  loop ;

\ Progress event log
Create prog-dones 64 cells allot
Variable prog-cnt 0 prog-cnt !
Variable prog-tot 0 prog-tot !
: rec-prog ( phase done total -- )
  rot PROGRESS-PREFILL = if
    prog-tot !
    prog-cnt @ 64 < if
      prog-dones prog-cnt @ cells + !
      1 prog-cnt +!
    else drop then
  else 2drop then ;

\ Hook & custom-op test helpers
Variable hook-calls 0 hook-calls !
: test-ffn-hook ( addr n -- )
  drop dup sf@ 0.25e f+ sf!
  1 hook-calls +! ;

Variable custom-q8-calls 0 custom-q8-calls !
0 Value saved-q8-mv
: custom-q8-mv ( W x y M K -- )
  1 custom-q8-calls +!
  saved-q8-mv execute ;

Variable fail-matmul 0 fail-matmul !
0 Value saved-quant
: failing-quant-op ( src dst n -- )
  fail-matmul @ if 0 fail-matmul ! 2drop drop -934 throw then
  saved-quant execute ;

: chat-tok ( -- np )
  t-msg 32768 chat-build { mlen }
  t-msg mlen t-ids 512 fb-tokenize ;

: add-reply ( ng -- )
  { ng }
  fb-stop-reason GEN-STOP-EOG = if ng 1- else ng then { ntext }
  cgen-out-ids ntext t-asst 4096 fb-decode { alen }
  1 t-asst alen chat-add ;

: test-intermediate-blocks ( -- )
  \ Validate q35r-block-batch (blk=0) and q35-block-batch (blk=3) directly!
  8 q35m-ensure-batch
  8 1024 * 4 * allocate throw { binp }
  8 1024 * 4 * allocate throw { bout-seq }
  8 1024 * 4 * allocate throw { bout-bat }
  8 fill-det-ids
  8 0 do t-ids i cells + @  binp i 1024 * 4 * +  q35m-embedding loop

  \ 1. Recurrent block 0: seq vs batch
  fb-reset
  binp bout-seq 0 8 0 q35r-block-seq
  q35r-rec-base bs-rec bs-rec-bytes move
  q35r-conv-base bs-conv bs-conv-bytes move
  fb-reset
  binp bout-bat 0 8 0 q35r-block-batch
  bout-seq bout-bat 8 1024 * 4 * bytes-eq? s" blk0 recurrent out 0-byte diff" check
  q35r-rec-base bs-rec bs-rec-bytes bytes-eq? s" blk0 delta state 0-byte diff" check
  q35r-conv-base bs-conv bs-conv-bytes bytes-eq? s" blk0 conv state 0-byte diff" check

  \ 2. Full-attention block 3: seq vs batch
  fb-reset
  binp bout-seq 0 8 3 q35-block-seq
  q35-k-base bs-kv-k 8 bs-kv-slot-bytes * move
  q35-v-base bs-kv-v 8 bs-kv-slot-bytes * move
  fb-reset
  binp bout-bat 0 8 3 q35-block-batch
  bout-seq bout-bat 8 1024 * 4 * bytes-eq? s" blk3 full-attn out 0-byte diff" check
  q35-k-base bs-kv-k 8 bs-kv-slot-bytes * bytes-eq? s" blk3 KV K 0-byte diff" check
  q35-v-base bs-kv-v 8 bs-kv-slot-bytes * bytes-eq? s" blk3 KV V 0-byte diff" check

  binp free throw  bout-seq free throw  bout-bat free throw ;

: verify-prompt-across-batches ( np ngen -- )
  { np ngen }
  np fill-det-ids
  1 fb-set-batch-size
  t-ids np ngen fb-generate-tokens drop
  fb-last-effective-batch 1 = s" B=1 eff=1" check
  fb-last-batch-fallback$ s" batch-size-1" str= s" B=1 fallback reason" check
  capture-bs

  2  fb-set-batch-size  t-ids np ngen fb-generate-tokens drop
  s" B=2 vs B=1" verify-bs
  4  fb-set-batch-size  t-ids np ngen fb-generate-tokens drop
  s" B=4 vs B=1" verify-bs
  8  fb-set-batch-size  t-ids np ngen fb-generate-tokens drop
  s" B=8 vs B=1" verify-bs
  16 fb-set-batch-size  t-ids np ngen fb-generate-tokens drop
  s" B=16 vs B=1" verify-bs ;

: run-all-08b-tests ( -- )
  fb-use-native
  8 fb-set-workers
  small$ 256 fb-open
  fb-sampler-greedy
  0 fb-set-stream

  \ Historical single-token scratch accounting untouched at B=1!
  fb-batch-size 1 = s" default batch size is 1" check
  fb-batch-scratch-bytes 0= s" 0 batch scratch allocated at B=1" check
  q35m-recurrent-scratch-bytes 242368 = s" 0.8B rec scratch unchanged" check
  q35m-block-scratch-bytes     120544 = s" 0.8B full scratch unchanged" check

  alloc-bs

  \ ---- 1. Intermediate block outputs & state (blk 0 recurrent, blk 3 full) ----
  test-intermediate-blocks

  \ ---- 2. Batch sizes {1,2,4,8,16}, complete, uneven, short prompts ----
  \ Single-token prompt at B=8 -> single-token fallback
  1 fill-det-ids
  1 fb-set-batch-size  t-ids 1 3 fb-generate-tokens drop  capture-bs
  8 fb-set-batch-size  t-ids 1 3 fb-generate-tokens drop
  fb-last-effective-batch 1 = s" np=1 eff=1" check
  fb-last-batch-fallback$ s" single-token" str= s" np=1 single-token reason" check
  s" np=1 vs B=1" verify-bs

  \ Short prompt np=3 (< B=8 -> eff_batch=3)
  3 4 verify-prompt-across-batches
  8 fb-set-batch-size  t-ids 3 1 fb-generate-tokens drop
  fb-last-effective-batch 3 = s" np=3 at B=8 has eff=3" check
  fb-last-batch-fallback$ s" none" str= s" np=3 fallback none" check

  \ Multiple complete batches (np=16), uneven 8+1 (np=9), uneven 8+5 (np=13), uneven 8+8+3 (np=19)
  9  4 verify-prompt-across-batches
  13 5 verify-prompt-across-batches
  16 4 verify-prompt-across-batches
  19 4 verify-prompt-across-batches

  \ ---- 3. Progress callback reports actual completed batch chunks ----
  13 fill-det-ids
  8 fb-set-batch-size
  0 prog-cnt !  0 prog-tot !
  ['] rec-prog fb-set-progress
  t-ids 13 1 fb-generate-tokens drop
  fb-progress-off
  prog-tot @ 13 = s" prog total == 13" check
  prog-cnt @ 3 = s" prog 3 chunk events (0, 8, 13)" check
  prog-dones 0 cells + @ 0  = s" prog[0]==0" check
  prog-dones 1 cells + @ 8  = s" prog[1]==8" check
  prog-dones 2 cells + @ 13 = s" prog[2]==13" check

  \ ---- 4. Nonzero starting position (q35m-forward-last pos0=7, seq=11) ----
  11 fill-det-ids
  1 fb-set-batch-size
  t-ids cgen-logits-buf 7 11 q35m-forward-last
  0 cgen-n-gen !
  capture-bs
  4 fb-set-batch-size
  t-ids cgen-logits-buf 7 11 q35m-forward-last
  0 cgen-n-gen !
  fb-last-effective-batch 4 = s" forward-last pos0=7 eff=4" check
  7 q35-kv-pos 14 = s" slot 7 has pos 7+7=14" check
  s" nonzero pos0=7 B=4 vs B=1" verify-bs

  \ ---- 5. Numerical profiles & backends (1w native, portable precision, portable reference) ----
  7 fill-det-ids
  \ 5a: 1-worker native
  1 fb-set-workers
  1 fb-set-batch-size  t-ids 7 2 fb-generate-tokens drop  capture-bs
  4 fb-set-batch-size  t-ids 7 2 fb-generate-tokens drop
  s" 1w native B=4 vs B=1" verify-bs

  \ 5b: Portable precision
  fb-use-portable
  1 fb-set-batch-size  t-ids 7 2 fb-generate-tokens drop  capture-bs
  4 fb-set-batch-size  t-ids 7 2 fb-generate-tokens drop
  fb-last-effective-batch 4 = s" portable precision B=4 eff=4" check
  s" portable precision B=4 vs B=1" verify-bs

  \ 5c: Portable reference (GGML-compatible)
  fb-use-reference
  1 fb-set-batch-size  t-ids 5 2 fb-generate-tokens drop  capture-bs
  4 fb-set-batch-size  t-ids 5 2 fb-generate-tokens drop
  fb-last-effective-batch 4 = s" portable reference B=4 eff=4" check
  s" portable reference B=4 vs B=1" verify-bs

  \ Restore precision + 8w native
  fb-use-precision
  fb-use-native
  8 fb-set-workers
  fb-worker-count 8 = s" restored 8w native" check

  \ ---- 6. 5-turn incremental conversation + pending-token + zero-suffix + full-replay ----
  s" qwen38-27b" chat-select-id drop
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  s" Keep answers brief." chat-system!

  \ Run 5-turn conversation sequentially (B=1) with incremental reuse
  1 fb-set-batch-size
  fb-reset
  0 s" Remember the codeword COBALT. Reply only OK." chat-add
  chat-tok { np1 }  t-ids np1 12 fb-generate-tokens-incremental add-reply
  0 s" How many bytes are in one Q8_0 block of 32 weights? Reply with just the number." chat-add
  chat-tok { np2 }  t-ids np2 12 fb-generate-tokens-incremental add-reply
  0 s" What does GEMV stand for? Reply in four words." chat-add
  chat-tok { np3 }  t-ids np3 12 fb-generate-tokens-incremental add-reply
  0 s" On Apple M3 Max, how many Performance CPU cores exist? Reply with just the number." chat-add
  chat-tok { np4 }  t-ids np4 12 fb-generate-tokens-incremental add-reply
  0 s" What was the codeword from my first message? Reply with just the word." chat-add
  chat-tok { np5 }  t-ids np5 12 fb-generate-tokens-incremental drop
  capture-bs

  \ Repeat identical 5-turn conversation with batched prefill (B=8) + incremental reuse
  chat-init
  0 CHAT-SET-THINKING chat-setting!
  1 CHAT-SET-PRESERVE chat-setting!
  s" Keep answers brief." chat-system!
  8 fb-set-batch-size
  fb-reset
  0 s" Remember the codeword COBALT. Reply only OK." chat-add
  chat-tok { bnp1 }  t-ids bnp1 12 fb-generate-tokens-incremental add-reply
  fb-last-effective-batch 8 = s" 5-turn T1 batched eff=8" check
  0 s" How many bytes are in one Q8_0 block of 32 weights? Reply with just the number." chat-add
  chat-tok { bnp2 }  t-ids bnp2 12 fb-generate-tokens-incremental add-reply
  fb-last-full-replay? 0= s" 5-turn T2 incremental" check
  fb-last-effective-batch 8 = s" 5-turn T2 batched suffix eff=8" check
  0 s" What does GEMV stand for? Reply in four words." chat-add
  chat-tok { bnp3 }  t-ids bnp3 12 fb-generate-tokens-incremental add-reply
  0 s" On Apple M3 Max, how many Performance CPU cores exist? Reply with just the number." chat-add
  chat-tok { bnp4 }  t-ids bnp4 12 fb-generate-tokens-incremental add-reply
  0 s" What was the codeword from my first message? Reply with just the word." chat-add
  chat-tok { bnp5 }  t-ids bnp5 12 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" 5-turn T5 incremental" check
  fb-last-effective-batch 8 = s" 5-turn T5 batched suffix eff=8" check
  s" 5-turn batched+incremental vs seq+incremental" verify-bs

  \ Pending-token continuation + uneven batched suffix + fb-continue
  10 fill-det-ids
  1 fb-set-batch-size
  fb-reset
  t-ids 5 2 fb-generate-tokens-incremental drop
  t-ids t-ids2 5 cells move
  0 fb-last-token-id t-ids2 5 cells + !
  1 fb-last-token-id t-ids2 6 cells + !
  760  t-ids2 7 cells + !
  3841 t-ids2 8 cells + !
  13477 t-ids2 9 cells + !
  2614 t-ids2 10 cells + !
  t-ids2 11 2 fb-generate-tokens-incremental drop
  2 fb-continue drop
  capture-bs

  4 fb-set-batch-size
  fb-reset
  t-ids 5 2 fb-generate-tokens-incremental drop
  t-ids2 11 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? 0= s" pending batched incremental" check
  fb-last-reused-tokens 6 = s" pending reused=6" check
  fb-last-new-prompt-tokens 5 = s" pending new=5" check
  fb-last-effective-batch 4 = s" pending batched eff=4" check
  2 fb-continue drop
  fb-last-effective-batch 0= s" fb-continue eff=0" check
  fb-last-batch-fallback$ s" zero-new-tokens" str= s" fb-continue zero-new-tokens" check
  s" pending+continue batched vs seq" verify-bs

  \ Zero-suffix L == np
  fb-reset
  t-ids 6 0 fb-generate-tokens-incremental drop
  t-ids 6 2 fb-generate-tokens-incremental drop
  fb-last-new-prompt-tokens 0= s" L==np new=0" check
  fb-last-effective-batch 0= s" L==np eff=0" check
  fb-last-batch-fallback$ s" zero-new-tokens" str= s" L==np fallback reason" check

  \ Full-replay fallback (qwen35-0.8b strips <think> on Turn 2)
  s" qwen35-0.8b" chat-select-id drop
  chat-init  0 CHAT-SET-THINKING chat-setting!
  1 fb-set-batch-size  fb-reset
  0 s" Hi" chat-add  chat-tok { q1 } t-ids q1 4 fb-generate-tokens-incremental add-reply
  0 s" Color?" chat-add  chat-tok { q2 } t-ids q2 4 fb-generate-tokens-incremental drop
  capture-bs
  chat-init  0 CHAT-SET-THINKING chat-setting!
  8 fb-set-batch-size  fb-reset
  0 s" Hi" chat-add  chat-tok { qb1 } t-ids qb1 4 fb-generate-tokens-incremental add-reply
  0 s" Color?" chat-add  chat-tok { qb2 } t-ids qb2 4 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" qwen35-0.8b full replay" check
  fb-last-replay-reason$ s" prefix-mismatch" str= s" prefix-mismatch reason" check
  fb-last-effective-batch 8 = s" full-replay uses batched prefill!" check
  s" full-replay batched vs seq" verify-bs

  \ ---- 7. Activation hook & custom Defer operation sequential fallback ----
  9 fill-det-ids
  8 fb-set-batch-size
  fb-reset
  t-ids 6 1 fb-generate-tokens-incremental drop
  ['] test-ffn-hook is q35-ffn-act-hook
  fb-cache-valid? 0= s" installing q35-ffn-act-hook invalidates cache" check
  0 hook-calls !
  t-ids 9 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" hook triggers full replay" check
  fb-last-effective-batch 1 = s" hook forces sequential eff=1" check
  fb-last-batch-fallback$ s" hook-active" str= s" hook-active reason" check
  hook-calls @ 10 fb-model-layers * = s" hook called exact (9+1)*24 times" check
  capture-bs
  1 fb-set-batch-size
  t-ids 9 2 fb-generate-tokens drop
  s" hook fallback vs B=1" verify-bs
  ['] 2drop is q35-ffn-act-hook
  fb-cache-valid? 0= s" removing hook invalidates cache" check
  8 fb-set-batch-size
  t-ids 9 2 fb-generate-tokens-incremental drop
  fb-last-effective-batch 8 = s" removing hook resumes batched eff=8" check
  fb-last-batch-fallback$ s" none" str= s" removing hook fallback none" check

  \ Custom single-token op-matvec-q8_0 replacement -> custom-op fallback
  action-of op-matvec-q8_0 to saved-q8-mv
  ['] custom-q8-mv is op-matvec-q8_0
  fb-cache-valid? 0= s" custom op-matvec-q8_0 invalidates cache" check
  0 custom-q8-calls !
  t-ids 6 1 fb-generate-tokens-incremental drop
  fb-last-effective-batch 1 = s" custom op forces sequential eff=1" check
  fb-last-batch-fallback$ s" custom-op" str= s" custom-op reason" check
  custom-q8-calls @ 0> s" custom op-matvec-q8_0 was invoked" check
  saved-q8-mv is op-matvec-q8_0
  fb-reset

  \ ---- 8. Empty/invalid inputs, capacity boundary, and mid-batch failure cleanup ----
  0 ['] fb-set-batch-size catch 0<> s" batch 0 rejected" check  drop
  33 ['] fb-set-batch-size catch 0<> s" batch 33 rejected" check drop
  8 fb-set-batch-size
  t-ids 6 1 fb-generate-tokens-incremental drop
  t-ids 0 1 ['] fb-generate-tokens-incremental catch 0<> s" empty prompt rejected" check
  2drop drop
  fb-cache-valid? s" empty prompt rejection preserves valid cache" check

  \ Mid-batch failure rolls back & invalidates cleanly
  action-of op-quant-q8_0 to saved-quant
  ['] failing-quant-op is op-quant-q8_0
  fb-reset
  1 fail-matmul !
  t-ids 9 1 ['] fb-generate-tokens-incremental catch 0<> s" mid-batch failure caught" check
  2drop drop
  fb-cache-valid? 0= s" mid-batch failure invalidates cache" check
  cgen-busy @ 0= s" mid-batch failure clears cgen-busy" check
  saved-quant is op-quant-q8_0
  fb-reset

  free-bs
  fb-close

  \ Exact context capacity boundary (cap=16, np=13, max-new=4 -> 13+3=16 fits; max-new=5 rejected)
  small$ 16 fb-open
  alloc-bs
  fb-sampler-greedy  0 fb-set-stream
  13 fill-det-ids
  1 fb-set-batch-size  t-ids 13 4 fb-generate-tokens drop  capture-bs
  8 fb-set-batch-size  t-ids 13 4 fb-generate-tokens drop
  fb-context-used 16 = s" exact cap=16 boundary reached" check
  s" exact cap=16 boundary B=8 vs B=1" verify-bs
  t-ids 13 5 ['] fb-generate-tokens catch 0<> s" over-cap 13+4>16 rejected" check
  2drop drop
  free-bs
  fb-close ;

run-all-08b-tests
." 009I4D_QWEN08B_INTEGRATION_OK" cr
bye
