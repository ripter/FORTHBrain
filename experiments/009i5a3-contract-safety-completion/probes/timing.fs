\ Bounded before/after sanity through fb-generate-tokens (native, 8 workers).
\ Load forthbrain.fs first; REVIEW_MODEL names the same local 0.8B model.
fb-use-native 8 fb-set-workers 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
fb-sampler-greedy 0 fb-set-stream
Create ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
           198 , 248068 , 271 , 248069 , 271 ,

: measure ( index -- )
  ids 13 8 fb-generate-tokens 8 <> abort" expected eight emitted tokens"
  fb-context-used 20 <> abort" expected seven real decode steps"
  fb-last-effective-batch 8 <> abort" expected effective batch eight"
  fb-last-batch-fallback ARCH-BATCH-FB-NONE <> abort" unexpected fallback"
  ." sample=" . ." prefill_us=" fb-last-prefill-us .
  ." decode_us=" fb-last-decode-us . ." total_us=" fb-last-total-us . cr ;
: samples ( -- ) 5 0 do i measure loop ;
samples
fb-close bye
