\ Exercise the same engine entry points used by /load and /profile.
\ 010A: the Qwen3.8-27B is a supported configuration; the ordinary fb-open
\ path (the engine behind /load) loads it without any experimental opt-in.
require ../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: target$ ( -- a u ) s" FB_27B_TEST_MODEL" getenv ;
: small$ ( -- a u ) s" FORTHBRAIN_QWEN35_08B" getenv ;

: ordinary-27b ( -- ) target$ 64 fb-open ;
: experimental-small ( -- ) small$ 64 fb-open-experimental-27b ;
: failed-load-closed? ( -- flag )
  fb-loaded? 0= brain-open? 0= and fb-experimental-27b? 0= and ;
: check-27b-dims ( -- )
  fb-model-layers 64 = fb-model-width 5120 = and fb-model-vocab 248320 = and
  s" unexpected 27B engine dimensions" check ;
: check-27b-flag ( -- )
  fb-experimental-27b? s" 27B identity flag missing" check ;

: run-gates ( -- )
  \ the 27B-specific experimental selector still refuses foreign configs
  ['] experimental-small catch 0<> s" accepted 0.8B via 27B opt-in" check
  failed-load-closed? s" wrong-model load left state open" check
  \ 010A: the ordinary path now accepts the Qwen3.8-27B configuration
  target$ 64 fb-open
  check-27b-dims
  check-27b-flag
  fb-context-capacity 64 = fb-cache-valid? and s" invalid initial 27B state" check
  fb-close
  \ the legacy experimental selector keeps working for the same target
  target$ 64 fb-open-experimental-27b
  check-27b-dims
  check-27b-flag
  fb-close
  \ after close, the ordinary path loads the 27B again (no inherited flag)
  fb-experimental-27b? 0= s" stale 27B identity after close" check
  target$ 64 fb-open
  check-27b-dims
  check-27b-flag
  fb-close ;

create prompt-id 9419 ,
: seed-history ( -- ) prompt-id 1 1 fb-generate-tokens drop ;
: continue-one ( -- ) 1 fb-continue drop ;

: check-stock-bindings ( -- )
  s" action-of op-bf16-prepare ' bf16-prepare-f32 = action-of op-rmsnorm ' rms-norm-f32 = and" evaluate
  s" precision did not restore stock BF16/RMSNorm" check ;

: run-profiles ( -- )
  small$ 64 fb-open
  fb-use-portable
  false fb-set-stream
  fb-sampler-greedy
  check-stock-bindings
  seed-history
  cgen-pending-tok @ 0>= fb-context-used 1 = and s" generation did not leave live state" check
  fb-use-reference
  fb-profile$ s" reference" str= fb-execution-kind 0= and fb-worker-count 1 = and
  s" reference backend mismatched" check
  s" action-of op-bf16-prepare ' bf16-prepare-bf16 = action-of op-rmsnorm ' rms-norm-f32-ggml-exact = and" evaluate
  s" reference did not select integrated BF16/RMSNorm" check
  ['] fb-use-native catch 0<> s" native silently overrode reference" check
  fb-context-used 0= fb-cache-valid? and cgen-pending-tok @ -1 = and
  s" profile switch left stale state" check
  ['] continue-one catch 0<> s" continued from stale token" check
  seed-history
  fb-use-precision
  check-stock-bindings
  fb-context-used 0= fb-cache-valid? and s" reference state survived precision switch" check
  fb-use-reference fb-close
  small$ 64 fb-open
  fb-profile$ s" precision" str= s" reference leaked across loads" check
  check-stock-bindings
  fb-close ;

depth constant starting-depth
run-gates
run-profiles
depth starting-depth = fdepth 0= and s" stack imbalance" check
." 009I3_ENGINE_OK" cr
bye
