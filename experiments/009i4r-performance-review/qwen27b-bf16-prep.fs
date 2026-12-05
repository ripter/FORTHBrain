\ Only the target BF16-heavy trunk is needed here; four three-token passes.
require ../../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: target$ ( -- a n )
  s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
    2drop s" ../localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then ;
fb-use-native
10 fb-set-workers
target$ 8 fb-open-experimental-27b

Create input-ids 760 , 123 , 42 ,
Create saved-logits fb-model-vocab 4 * allot
Create zero-vector 32768 4 * allot
Variable prep-calls
: prepare-zero-vector ( x scratch k -- x' )
  nip 32768 <= s" fixture width" check
  1 prep-calls +!
  \ Keep the LM head unchanged so it does not mask trunk differences.
  dup q35m-x <> if drop zero-vector then ;

: save-logits ( -- ) cgen-logits-buf saved-logits fb-model-vocab 4 * move ;
: same-logits? ( -- flag )
  saved-logits fb-model-vocab 4 * cgen-logits-buf fb-model-vocab 4 * compare 0= ;
: prefill ( B -- )
  fb-set-batch-size input-ids 3 0 fb-generate-tokens drop ;

: run-review ( -- )
  0 fb-set-stream
  zero-vector 32768 4 * erase
  1 prefill save-logits
  3 prefill
  fb-last-effective-batch 3 = s" built-in precision batched" check
  same-logits? s" baseline built-in batch matches sequential" check
  ." BUILTIN_27B_BATCH_LOGITS_EXACT=1" cr
  ['] prepare-zero-vector is op-bf16-prepare
  fb-cache-valid? 0= s" custom prepare installation invalidates old state" check
  1 prefill
  same-logits? 0= s" custom prepare changes sequential results" check
  save-logits
  ." CUSTOM_BF16_SEQ_PREP_CALLS=" prep-calls @ . cr
  0 prep-calls !
  3 prefill
  ." CUSTOM_BF16_EFFECTIVE_BATCH=" fb-last-effective-batch .
  ."  FALLBACK=" fb-last-batch-fallback$ type
  ."  PREP_CALLS=" prep-calls @ .
  ."  LOGITS_EQUAL_SEQ=" same-logits? abs . cr
  fb-close ;

run-review
." QWEN27B_BF16_PREP_COMPLETE" cr
bye
