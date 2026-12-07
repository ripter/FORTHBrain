\ Load forthbrain.fs first. Start with a genuinely portable Qwen engine.
fb-use-portable 8 fb-set-batch-size
s" REVIEW_MODEL" getenv 64 fb-open
0 fb-set-stream
Create ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,

: observe ( a u -- )
  type
  ids 8 0 fb-generate-tokens drop
  ."  batch=" fb-last-effective-batch .
  ."  compatible=" q35m-ops-batch-compatible? abs .
  ."  diagnostic=" q35m-gate-diagnostic$ type cr
  ."  q8_mv=" action-of op-matvec-q8_0 .xt-name
  ."  record=" kernel-contract-q8 contract-gemv-xt @ .xt-name cr ;

s" portable" observe
s" apple-arm64" backend-load 0= throw
s" loaded Apple, still portable" observe
fb-use-native s" native single" observe
3 fb-set-workers s" native pooled" observe
fb-use-portable s" restored portable" observe
fb-close ." depth=" depth . cr bye
