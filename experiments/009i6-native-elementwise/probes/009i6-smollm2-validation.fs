\ FORTHBrain 009I.6 — SmolLM2-135M Complete-Logit, Production Dispatch & State Validation

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;
: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d } n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" 2constant MSMOL
Create sm-ids 32 cells allot  Variable sm-n
Variable v-cases 0 v-cases !

fb-use-native 4 fb-set-workers 8 fb-set-batch-size
MSMOL 128 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse
fb-model-vocab 4 * Constant SM-LBS
SM-LBS allocate throw Constant sm-inc-pre
SM-LBS allocate throw Constant sm-inc-dec
SM-LBS allocate throw Constant sm-port-pre

s\" <|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n"
sm-ids 32 fb-tokenize sm-n !

\ Capture portable baseline before elem-native
fb-use-portable 8 fb-set-batch-size
sm-ids sm-n @ 0 fb-generate-tokens drop
cgen-logits-buf sm-port-pre SM-LBS move

\ Capture incumbent baseline (nw=4, B=8)
fb-use-native 4 fb-set-workers 8 fb-set-batch-size
sm-ids sm-n @ 0 fb-generate-tokens drop
cgen-logits-buf sm-inc-pre SM-LBS move
sm-ids sm-n @ 4 fb-generate-tokens 4 = s" inc dec4" check
cgen-logits-buf sm-inc-dec SM-LBS move

\ Production invocation counters under forthbrain-elem-on
Variable c-rms 0 c-rms !
Variable c-silu 0 c-silu !
Variable c-add 0 c-add !
: wrap-rms  1 c-rms  +! [ ' op-rmsnorm  defer@ compile, ] ;
: wrap-silu 1 c-silu +! [ ' op-silu-mul defer@ compile, ] ;
: wrap-add  1 c-add  +! [ ' op-vec-add  defer@ compile, ] ;

: test-smollm2 ( -- )
  \ Production dispatch verification
  forthbrain-elem-on
  ['] wrap-rms  is op-rmsnorm
  ['] wrap-silu is op-silu-mul
  ['] wrap-add  is op-vec-add
  sm-ids sm-n @ 2 fb-generate-tokens drop
  forthbrain-elem-on
  c-rms @ 0> c-silu @ 0> c-add @ 0> and and s" smollm2 nonzero dispatch counts" check
  ." SMOLLM2_DISPATCH_COUNTS rmsnorm=" c-rms @ . ." silu_mul=" c-silu @ . ." vec_add=" c-add @ . cr flushout

  \ Verify elem-on / elem-off invalidate kv-sig-matches? and fb-cache-valid?
  4 forthbrain-parallel-on s" kv-sig kv-snapshot-sig" evaluate
  sm-ids sm-n @ 0 fb-generate-tokens drop
  forthbrain-elem-on
  s" kv-sig-matches?" evaluate 0= fb-cache-valid? 0= and s" smollm2 elem-on invalidates kv-sig" check
  s" kv-sig kv-snapshot-sig" evaluate

  \ Complete-logit parity at nw=4 (prefill + 4-step greedy decode)
  sm-ids sm-n @ 0 fb-generate-tokens drop
  sm-inc-pre cgen-logits-buf SM-LBS bytes-diff { db4 }
  1 v-cases +!
  ." LOGIT_CHECK case=smollm2.nw4.pre bytes_differ=" db4 . cr flushout
  db4 0= s" smollm2 nw=4 prefill parity" check

  sm-ids sm-n @ 4 fb-generate-tokens 4 = s" elem nw=4 dec4" check
  sm-inc-dec cgen-logits-buf SM-LBS bytes-diff { db4d }
  1 v-cases +!
  ." LOGIT_CHECK case=smollm2.nw4.dec4 bytes_differ=" db4d . cr flushout
  db4d 0= s" smollm2 nw=4 dec4 parity" check

  \ Incremental continuation parity (split prefix + suffix vs full)
  fb-reset
  sm-ids 8 1 fb-generate-tokens 1 = s" smollm2 incr seed" check
  sm-ids sm-n @ 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 8 = fb-last-full-replay? 0= and s" smollm2 incr reused=8" check
  sm-inc-pre cgen-logits-buf SM-LBS bytes-diff { dbi }
  1 v-cases +!
  ." LOGIT_CHECK case=smollm2.nw4.incr bytes_differ=" dbi . cr flushout
  dbi 0= s" smollm2 incr parity" check

  \ Single-worker parity (nw=1)
  1 fb-set-workers forthbrain-use-native forthbrain-elem-on
  s" kv-sig kv-snapshot-sig" evaluate
  sm-ids sm-n @ 0 fb-generate-tokens drop
  sm-inc-pre cgen-logits-buf SM-LBS bytes-diff { db1 }
  1 v-cases +!
  ." LOGIT_CHECK case=smollm2.nw1.pre bytes_differ=" db1 . cr flushout
  db1 0= s" smollm2 nw=1 parity" check

  \ Switch back to incumbent invalidates kv-sig
  forthbrain-elem-off
  s" kv-sig-matches?" evaluate 0= fb-cache-valid? 0= and s" smollm2 elem-off invalidates kv-sig" check

  \ Portable fallback parity after elem-on
  4 fb-set-workers 4 forthbrain-parallel-on forthbrain-elem-on
  fb-use-portable
  sm-ids sm-n @ 0 fb-generate-tokens drop
  sm-port-pre cgen-logits-buf SM-LBS bytes-diff { dbp }
  1 v-cases +!
  ." LOGIT_CHECK case=smollm2.portable bytes_differ=" dbp . cr flushout
  dbp 0= s" smollm2 portable fallback parity" check ;

test-smollm2
fb-close
sm-inc-pre free throw
sm-inc-dec free throw
sm-port-pre free throw
depth 0= fdepth 0= and s" stack balanced" check
." 009I6_SMOLLM2_VALIDATION_PASS cases=" v-cases @ . cr bye
