\ Experiment 009I.4A — Engine worker configuration, state invalidation,
\ shared-activation preparation, and parallel SSM bit-identity checks.

require ../forthbrain.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: small$ ( -- a u )
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;

: reject-w0  ( -- ) 0  fb-set-workers ;
: reject-w33 ( -- ) 33 fb-set-workers ;
: reject-ref-w4 ( -- ) 4 fb-set-workers ;

: bytes-eq? ( a b n -- flag )
  { a b n } a n b n compare 0= ;

Create toks3 760 , 3841 , 13477 ,

: run-009i4a-checks ( -- )
  depth { d0 }

  \ 1. Default and pre-load worker configuration
  fb-worker-count 1 = s" default active workers must be 1" check
  fb-configured-workers 1 = s" default configured workers must be 1" check
  ['] reject-w0  catch 0<> s" 0 workers must fail" check
  ['] reject-w33 catch 0<> s" 33 workers must fail" check
  fb-use-native
  6 fb-set-workers
  fb-configured-workers 6 = s" pre-load configured workers=6" check
  fb-worker-count 1 = s" pre-load active workers stays 1" check

  \ 2. Opening Qwen3.5-0.8B applies configured workers automatically
  small$ 64 fb-open
  fb-worker-count 6 = s" open applied 6 workers" check
  fb-cache-valid? s" initial 6-worker cache valid" check
  fb-sampler-greedy
  0 fb-set-stream

  \ Verify historical scratch accounting is unchanged
  s" q35m-recurrent-scratch-bytes" evaluate 242368 = s" 0.8B recurrent scratch unchanged" check
  s" q35m-block-scratch-bytes" evaluate 120544 = s" 0.8B full-attn scratch unchanged" check

  \ 3. Capture 6-worker hidden + logits + recurrent state across 3 tokens
  fb-model-vocab 4 * allocate throw { lo-6w }
  fb-model-vocab 4 * allocate throw { lo-1w }
  1024 4 * allocate throw { hi-6w }
  1024 4 * allocate throw { hi-1w }

  fb-reset
  toks3 3 lo-6w arch-prefill
  s" q35m-hidden" evaluate drop hi-6w 1024 4 * move
  s" q35r-rec-base" evaluate s" q35r-n-linear @ q35r-rec-layer-bytes *" evaluate { st-ptr st-bytes }
  st-bytes allocate throw { st-6w }
  st-ptr st-6w st-bytes move

  \ 4. Switching 6w -> 1w invalidates cache; rebuild restores validity and bit-exactness!
  1 fb-set-workers
  fb-worker-count 1 = s" switched to 1 worker" check
  fb-cache-valid? 0= s" 6w->1w invalidated cache" check
  fb-rebuild
  fb-cache-valid? s" rebuild after 6w->1w restored validity" check
  fb-context-used 3 = s" rebuild preserved 3 committed tokens" check

  fb-reset
  toks3 3 lo-1w arch-prefill
  s" q35m-hidden" evaluate drop hi-1w 1024 4 * move

  hi-6w hi-1w 1024 4 * bytes-eq? s" 6w vs 1w hidden bit-exact" check
  lo-6w lo-1w fb-model-vocab 4 * bytes-eq? s" 6w vs 1w logits bit-exact" check
  st-ptr st-6w st-bytes bytes-eq? s" 6w vs 1w recurrent state bit-exact" check

  \ 5. Profile transitions preserve configured workers on return to precision
  8 fb-set-workers
  fb-reset
  fb-worker-count 8 = s" switched to 8 workers" check
  fb-use-reference
  fb-worker-count 1 = s" reference forces 1 active worker" check
  fb-configured-workers 8 = s" reference preserves configured worker preference" check
  ['] reject-ref-w4 catch 0<> s" setting >1 workers in reference rejected" check
  fb-use-precision
  fb-worker-count 8 = s" precision restored 8 workers" check
  fb-cache-valid? s" precision reset left valid cache" check

  \ 6. Close joins worker pool cleanly and re-open re-applies configured workers
  fb-close
  fb-worker-count 1 = s" close destroyed active worker pool" check
  small$ 32 fb-open
  fb-worker-count 8 = s" reopen re-applied 8 workers" check
  fb-close
  1 fb-set-workers

  lo-6w free throw
  lo-1w free throw
  hi-6w free throw
  hi-1w free throw
  st-6w free throw

  depth d0 = fdepth 0= and s" stack balanced" check ;

run-009i4a-checks
." 009I4A_ENGINE_OK" cr
bye
