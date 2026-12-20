\ R003.D.3 failure, exception, backend-switch, model-replacement, and
\ cancellation safety test with incremental Metal state reuse enabled.

require ../../../forthbrain.fs
require ../../../tests/test-paths.fs

512 constant MAX-TOK
Create pbuf1 MAX-TOK cells allot
Create pbuf2 MAX-TOK cells allot
Create ref-logits 248320 4 * allot
Create cur-logits 248320 4 * allot

Variable orig-f16-mm 0 orig-f16-mm !
Variable orig-q8-mm 0 orig-q8-mm !
Variable q8-mm-count 0 q8-mm-count !
Variable q8-mm-fail-at 0 q8-mm-fail-at !

: check ( flag a u -- ) rot if 2drop else type cr -1 throw then ;

: make-seq ( dst start-tok count -- )
  { dst st cnt }
  cnt 0 ?do st i 100 mod + 1000 + dst i cells + ! loop ;

: extend-seq ( dst base-n extra -- )
  { dst bn ex }
  ex 0 ?do 2000 bn i + 100 mod + dst bn i + cells + ! loop ;

: throw-mid-cpu-mm ( W X Y B M K -- )
  2drop 2drop 2drop
  s" injected mid-batch CPU exception after async GPU commit" exception throw ;

: throw-nth-q8-mm ( W X Y B M K -- )
  1 q8-mm-count +!
  q8-mm-count @ q8-mm-fail-at @ >= if
    2drop 2drop 2drop
    s" injected mid-prefill batched Q8_0 exception" exception throw
  then
  orig-q8-mm @ execute ;

: save-ref ( -- )
  cgen-logits-buf ref-logits fb-model-vocab 4 * move ;

: logits-match-ref? ( -- flag )
  cgen-logits-buf fb-model-vocab 4 * ref-logits fb-model-vocab 4 * compare 0= ;

: check-clean-stacks ( a u -- )
  { la lu }
  depth 0= la lu check
  fdepth 0= la lu check ;

: verify-recovered-t2 ( label-a label-u -- )
  { la lu }
  pbuf1 25 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" recovery performed full replay" check
  fb-last-replay-reason CGEN-REPLAY-INVALID = s" recovery reason is state-invalidated" check
  fb-last-reused-tokens 0= s" recovery reused 0 tokens" check
  fb-gpu-live-groups 0= s" zero live groups after recovery" check
  logits-match-ref? la lu check ;

: test-seed-and-ref ( -- )
  fb-use-metal
  8 fb-set-workers
  16 fb-set-batch-size
  fb-test-qwen08b$ 512 fb-load
  0 fb-set-stream
  fb-sampler-greedy
  1 fb-set-state-reuse
  fb-state-reuse? s" Metal state reuse enabled" check

  pbuf1 100 17 make-seq
  pbuf1 17 8 extend-seq
  \ Capture fresh 25-token reference logits
  pbuf1 25 2 fb-generate-tokens drop
  save-ref
  \ Confirm Turn 1 -> Turn 2 reuses cleanly
  pbuf1 17 1 fb-generate-tokens-incremental drop
  pbuf1 25 2 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 17 = s" Turn 2 reused 17 tokens" check
  fb-last-new-prompt-tokens 8 = s" Turn 2 evaluated 8 new tokens" check
  fb-last-full-replay? 0= s" Turn 2 was incremental" check
  logits-match-ref? s" Turn 2 baseline matches fresh ref" check ;

: test-mid-batch-cpu-exceptions ( -- )
  \ 1. Mid-batch CPU exception after async GPU commit in q35r-block-batch at pos=17
  pbuf1 17 1 fb-generate-tokens-incremental drop
  s" 8 q35m-ensure-batch" evaluate
  s" action-of op-matmul-f16" evaluate orig-f16-mm !
  ['] throw-mid-cpu-mm s" is op-matmul-f16" evaluate
  s" q35b-xa q35b-xb 17 8 0" evaluate
  s" q35r-block-batch" find-name name>interpret catch 0<>
    s" mid-batch recurrent CPU exception threw after async GPU commit" check
  2drop 2drop drop
  orig-f16-mm @ s" is op-matmul-f16" evaluate
  fb-cache-valid? 0= s" cache invalidated after recurrent mid-batch exception" check
  fb-gpu-live-groups 0= s" zero live groups after recurrent mid-batch exception" check
  s" recovery after recurrent mid-batch exception matches ref" verify-recovered-t2

  \ 2. Mid-batch CPU exception after async GPU commit in q35-block-batch (blk.3 attn_v committed -> attn_q throws) at pos=17
  pbuf1 17 1 fb-generate-tokens-incremental drop
  s" 8 q35m-ensure-batch" evaluate
  ['] throw-mid-cpu-mm s" is op-matmul-f16" evaluate
  s" q35b-xa q35b-xb 17 4 3" evaluate
  s" q35-block-batch" find-name name>interpret catch 0<>
    s" mid-batch full-attn CPU exception threw after async GPU commit" check
  2drop 2drop drop
  orig-f16-mm @ s" is op-matmul-f16" evaluate
  fb-cache-valid? 0= s" cache invalidated after full-attn mid-batch exception" check
  fb-gpu-live-groups 0= s" zero live groups after full-attn mid-batch exception" check
  s" recovery after full-attn mid-batch exception matches ref" verify-recovered-t2 ;

: test-mid-prefill-and-batch-failures ( -- )
  \ 3. Batch failure on 1st GEMM call of incremental Turn 2 (calling q35m-prefill-batched directly)
  pbuf1 17 1 fb-generate-tokens-incremental drop
  s" action-of op-matmul-q8_0" evaluate orig-q8-mm !
  0 q8-mm-count !  1 q8-mm-fail-at !
  ['] throw-nth-q8-mm s" is op-matmul-q8_0" evaluate
  pbuf1 17 cells + 8 cgen-logits-buf 8
  s" q35m-prefill-batched" find-name name>interpret catch 0<>
    s" batch failure #1 threw" check
  2drop 2drop
  orig-q8-mm @ s" is op-matmul-q8_0" evaluate
  fb-cache-valid? 0= s" cache invalidated after batch failure #1" check
  fb-gpu-live-groups 0= s" zero live groups after batch failure #1" check
  s" recovery after batch failure #1 matches ref" verify-recovered-t2

  \ 4. Mid-prefill interruption on 2nd chunk (call 100 > 93) with B=8 and new=20
  8 fb-set-batch-size
  pbuf1 17 1 fb-generate-tokens-incremental drop
  pbuf1 17 20 extend-seq
  pbuf1 37 2 fb-generate-tokens drop
  save-ref
  pbuf1 17 1 fb-generate-tokens-incremental drop
  0 q8-mm-count !  100 q8-mm-fail-at !
  ['] throw-nth-q8-mm s" is op-matmul-q8_0" evaluate
  pbuf1 17 cells + 20 cgen-logits-buf 8
  s" q35m-prefill-batched" find-name name>interpret catch 0<>
    s" mid-prefill chunk-2 interruption threw" check
  2drop 2drop
  orig-q8-mm @ s" is op-matmul-q8_0" evaluate
  fb-cache-valid? 0= s" cache invalidated after mid-prefill interruption" check
  fb-gpu-live-groups 0= s" zero live groups after mid-prefill interruption" check
  pbuf1 37 2 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" recovery after mid-prefill replayed" check
  fb-last-replay-reason CGEN-REPLAY-INVALID = s" mid-prefill recovery reason state-invalidated" check
  logits-match-ref? s" recovery after mid-prefill matches fresh ref" check
  \ Restore 25-token ref
  16 fb-set-batch-size
  pbuf1 17 8 extend-seq
  pbuf1 25 2 fb-generate-tokens drop
  save-ref ;

: test-unload-with-pending-group ( -- )
  \ 5. Model unload (fb-close) while an async GPU group is committed & unwaited
  pbuf1 17 2 fb-generate-tokens-incremental drop
  s" mt-group-begin" fb-run-word? drop
  \ Encode one real Q8_0 projection via layer 0 attn_qkv weight
  0 2 s" attn_qkv.weight" s" q35r-rtid" find-name name>interpret execute brain-tensor-data drop
  s" q35-b-q8" evaluate s" q35r-b-qkv" evaluate 1 6144 1024
  s" (metal-gemm)" find-name name>interpret execute
  s" mt-group-commit" fb-run-word? drop
  fb-gpu-live-groups 1 = s" pending committed group is live before fb-close" check
  fb-cache-valid? 0= s" pending group marks cache non-quiescent/invalid" check
  fb-close
  fb-gpu-live-groups 0= s" fb-close drained pending committed group" check
  fb-gpu-live-buffers 0= s" fb-close freed all GPU buffers" check ;

: test-backend-switch-and-model-replace ( -- )
  \ 6. Backend switch metal -> native -> portable -> metal
  fb-use-metal
  16 fb-set-batch-size
  fb-test-qwen08b$ 512 fb-load
  1 fb-set-state-reuse
  0 fb-set-stream
  fb-sampler-greedy
  pbuf1 17 2 fb-generate-tokens-incremental drop
  fb-use-native
  fb-cache-valid? 0= s" metal->native invalidates cache" check
  s" op-backend-exec-id" find-name name>interpret execute 0=
    s" native restores exec-id=0" check
  pbuf1 25 2 fb-generate-tokens-incremental drop
  fb-last-replay-reason CGEN-REPLAY-INVALID = s" native replay after metal switch" check
  fb-use-portable
  fb-cache-valid? 0= s" native->portable invalidates cache" check
  fb-use-metal
  fb-cache-valid? 0= s" portable->metal invalidates cache" check
  pbuf1 25 2 fb-generate-tokens-incremental drop
  fb-last-replay-reason CGEN-REPLAY-INVALID = s" metal replay after portable switch" check
  logits-match-ref? s" metal recovery after switches matches fresh ref" check

  \ 7. Model replacement: reload Qwen3.5-0.8B (new brain-gen-id) + cross-arch refusal
  fb-test-qwen08b$ 512 fb-load
  fb-gpu-live-groups 0= s" zero live groups after model reload" check
  1 fb-set-state-reuse
  0 fb-set-stream
  fb-sampler-greedy
  pbuf1 17 1 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" reloaded Qwen3.5-0.8B started with full replay" check
  pbuf1 25 2 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 17 = s" reloaded Qwen3.5-0.8B reuses Turn 1 prefix" check
  logits-match-ref? s" reloaded Qwen3.5-0.8B matches fresh ref" check
  fb-test-smollm2$ 512 ['] fb-load catch { err }
  err 0<> s" cross-architecture swap rejected cleanly" check
  2drop drop
  fb-close
  fb-gpu-live-groups 0= s" final zero live groups" check
  fb-gpu-live-buffers 0= s" final zero live buffers" check ;

: run-fault-t2 ( -- )
  \ Fault phase injected strictly during incremental Turn 2 via setenv!
  s" FORTHBRAIN_FAULT_PHASE" getenv { pa pu }
  s" unsetenv" find-name ?dup 0= if s" unsetenv missing" exception throw then drop
  fb-use-metal
  8 fb-set-workers
  16 fb-set-batch-size
  pa pu s" dispatch" str= if
    s" metal-use-sync" fb-run-word? drop
    1 fb-set-batch-size
  then
  fb-test-qwen08b$ 512 fb-load
  1 fb-set-state-reuse
  0 fb-set-stream
  fb-sampler-greedy
  pbuf1 100 17 make-seq
  pbuf1 17 8 extend-seq
  pbuf1 25 2 fb-generate-tokens drop
  save-ref
  pbuf1 17 1 fb-generate-tokens-incremental drop
  \ Inject fault now
  s" FORTHBRAIN_METAL_FAIL" pa pu 1 s" setenv" find-name name>interpret execute drop
  pbuf1 25 2 ['] fb-generate-tokens-incremental catch 0<>
    s" injected GPU fault threw during incremental Turn 2" check
  2drop drop
  \ Clear fault and verify state invalidation + leak freedom + exact recovery
  s" FORTHBRAIN_METAL_FAIL" s" unsetenv" find-name name>interpret execute drop
  fb-cache-valid? 0= s" cache invalidated after Turn 2 GPU fault" check
  fb-gpu-live-groups 0= s" zero live groups after Turn 2 GPU fault" check
  s" recovery after Turn 2 GPU fault matches fresh ref" verify-recovered-t2
  fb-close
  fb-gpu-live-groups 0= s" zero live groups after close" check
  fb-gpu-live-buffers 0= s" zero live buffers after close" check
  s" fault stack balanced" check-clean-stacks
  ." R003D3_FAULT_T2_OK phase=" pa pu type cr ;

: run-all ( -- )
  s" FORTHBRAIN_FAULT_PHASE" getenv nip 0> if
    run-fault-t2
  else
    test-seed-and-ref
    test-mid-batch-cpu-exceptions
    test-mid-prefill-and-batch-failures
    test-unload-with-pending-group
    test-backend-switch-and-model-replace
    s" normal stack balanced" check-clean-stacks
    ." R003D3_FAILURE_CANCEL_OK" cr
  then ;

run-all bye
