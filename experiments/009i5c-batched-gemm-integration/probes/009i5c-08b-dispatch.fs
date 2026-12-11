\ FORTHBrain 009I.5C — Real-model (Qwen3.5-0.8B) production dispatch, actual
\ candidate invocation via counting proxies, custom-op fallback, and decode parity.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B

fb-use-native 8 fb-set-workers 8 fb-set-batch-size
M08B 512 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

\ Non-EOG ChatML prompt tokenized dynamically via fb-tokenize
Create prompt-w2 256 cells allot
Variable prompt-len
s\" <|im_start|>user\nExplain the water cycle in three clear sentences.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
prompt-w2 256 fb-tokenize prompt-len !
prompt-len @ 12 >= s" prompt-w2 >= 12 tokens" check
: n-prompt ( -- n ) prompt-len @ ;

248320 4 * constant LOGIBS
Create inc-pre LOGIBS allot
Create inc-dec LOGIBS allot
Create cand-pre LOGIBS allot
Create cand-dec LOGIBS allot

: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

\ 1. Incumbent baseline (prefill + 4 committed decode tokens -> >=3 decode forward steps)
prompt-w2 n-prompt 0 fb-generate-tokens 0= s" inc prefill ok" check
cgen-logits-buf inc-pre LOGIBS move
fb-last-effective-batch 8 = s" inc eff_batch=8" check
fb-last-batch-fallback ARCH-BATCH-FB-NONE = s" inc fb=none" check
prompt-w2 n-prompt 4 fb-generate-tokens 4 = s" inc 4 gen tokens" check
cgen-logits-buf inc-dec LOGIBS move
inc-pre inc-dec LOGIBS bytes-diff 0> s" decode steps actually changed logits" check
." DISP_INC prompt_toks=" n-prompt . ." eff=" fb-last-effective-batch . ." fb=" fb-last-batch-fallback$ type
."  pre_vs_dec_diff=" inc-pre inc-dec LOGIBS bytes-diff . cr

\ 2. Production r002-gemm selection with counting proxies
Variable f16-raw-calls 0 f16-raw-calls !
Variable f16-inl-calls 0 f16-inl-calls !
Variable bf16-raw-calls 0 bf16-raw-calls !
: proxy-f16-raw  ( W X Y B M K ldy -- ) 1 f16-raw-calls  atomic+!@ drop r002-gemm-f16-raw ;
: proxy-f16-inl  ( W X Y B M K -- )     1 f16-inl-calls  atomic+!@ drop r002-gemm-f16-forth-neon ;
: proxy-bf16-raw ( W X Y B M K ldy -- ) 1 bf16-raw-calls atomic+!@ drop r002-gemm-bf16-raw ;

kernel-contract-f16  CONTRACT-RAW    ' proxy-f16-raw  TIER-FUSED2 contract-qualify-kernel
kernel-contract-f16  CONTRACT-INLINE ' proxy-f16-inl  TIER-FUSED2 contract-qualify-kernel
kernel-contract-bf16 CONTRACT-RAW    ' proxy-bf16-raw TIER-FUSED2 contract-qualify-kernel

: run-proxies ( -- )
  8 forthbrain-parallel-r002-gemm
  ['] proxy-f16-inl pool-f16-gemm-kernel !
  kernel-contract-f16 ['] pool-gemv-f16 ['] proxy-f16-raw ['] proxy-f16-inl
  ['] pool-gemm-f16 pool-f16-kernel s" pool-gemv-f16" s" pool-gemm-f16" contract-publish-pooled-fused2
  q35m-snapshot
  q35m-ops-batch-compatible? s" r002-gemm gate compatible" check

  0 f16-raw-calls ! 0 f16-inl-calls !
  prompt-w2 n-prompt 0 fb-generate-tokens 0= s" cand prefill ok" check
  cgen-logits-buf cand-pre LOGIBS move
  fb-last-effective-batch 8 = s" cand eff_batch=8" check
  fb-last-batch-fallback ARCH-BATCH-FB-NONE = s" cand fb=none" check
  f16-raw-calls @ 0> s" r002-gemm-f16-raw actually invoked on M>64" check
  f16-inl-calls @ 0> s" r002-gemm-f16-forth-neon actually invoked on M<=64" check
  prompt-w2 n-prompt 4 fb-generate-tokens 4 = s" cand 4 gen tokens" check
  cgen-logits-buf cand-dec LOGIBS move
  inc-pre cand-pre LOGIBS bytes-diff 0= s" prefill complete logits byte-identical" check
  inc-dec cand-dec LOGIBS bytes-diff 0= s" decode complete logits byte-identical" check
  ." DISP_CAND eff=" fb-last-effective-batch . ." fb=" fb-last-batch-fallback$ type
  ."  f16_raw_calls=" f16-raw-calls @ . ." f16_inl_calls=" f16-inl-calls @ .
  ."  pre_diff=" inc-pre cand-pre LOGIBS bytes-diff .
  ."  dec_diff=" inc-dec cand-dec LOGIBS bytes-diff . cr ;
run-proxies

\ 3. Unqualified GEMM token must fail closed to ARCH-BATCH-FB-CUSTOM-OP
: custom-unqual-f16-mm ( W X Y B M K -- ) r002-gemm-f16-forth-neon ;
: run-unqual ( -- )
  ['] custom-unqual-f16-mm pool-f16-gemm-kernel !
  kernel-contract-f16 ['] pool-gemv-f16 ['] r002-gemm-f16-raw pool-f16-gemm-kernel @
  ['] pool-gemm-f16 pool-f16-kernel s" pool-gemv-f16" s" pool-gemm-f16" contract-publish-pooled-fused2
  q35m-ops-batch-compatible? 0= s" unqualified gemm token refused" check
  ." DISP_UNQUAL diag=" q35m-gate-diagnostic$ type
  prompt-w2 n-prompt 0 fb-generate-tokens 0= s" custom fallback prefill ok" check
  fb-last-effective-batch 1 = s" custom fallback eff_batch=1" check
  fb-last-batch-fallback ARCH-BATCH-FB-CUSTOM-OP = s" custom fallback fb=custom-op" check
  cgen-logits-buf inc-pre LOGIBS bytes-diff 0= s" custom fallback logits byte-identical" check
  ."  eff=" fb-last-effective-batch . ." fb=" fb-last-batch-fallback$ type
  ."  pre_diff=" cgen-logits-buf inc-pre LOGIBS bytes-diff . cr ;
run-unqual

fb-close
depth 0= fdepth 0= and s" stack balanced" check
." 009I5C_08B_DISPATCH_OK" cr bye
