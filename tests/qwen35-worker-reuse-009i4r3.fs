\ FORTHBrain 009I.4R.3 — Qwen3.5-0.8B worker-count reuse under align4 (V2, model side).
\
\ The 0.8B model publishes its smallest partitioned matrix height through
\ q35m-alloc; every supported worker count stays inside align4's aligned
\ regime, so a worker-count change must NOT invalidate reusable state, the
\ continuation must still reuse the committed prefix, and the token must read
\ 0 across the change. A non-align4 policy must still invalidate (covered by
\ the archived R4 remediation probe; re-checked here with a plain change).

require ../forthbrain.fs

fb-use-native
s" ../localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 16 fb-open

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;

Create input-ids 151662 , 220 , 198 , 0 ,   \ deterministic small prompt

pool-partition-min-m @ 128 >=
  s" qwen08b published partitioned min-m >= 128" check
." QWEN_MIN_M=" pool-partition-min-m @ . cr

3 fb-set-workers
pool-partition-compat-nw 0 = s" qwen08b: align4 token 0 at nw=3" check
input-ids 3 1 fb-generate-tokens 1 = s" baseline emitted one token at nw=3" check
fb-cache-valid? s" baseline cache valid at nw=3" check

\ Worker change inside the aligned regime (4*16 = 64 <= published min-m).
16 fb-set-workers
pool-partition-compat-nw 0 = s" qwen08b: align4 token 0 at nw=16" check
fb-cache-valid? s" worker-count change kept the cache valid" check
input-ids 4 0 fb-generate-tokens-incremental drop
fb-last-reused-tokens 3 = s" continuation reused the committed prefix" check
." QWEN_ALIGN4_NW3_NW16_REUSE=1" cr

\ A partition-policy change still invalidates.
: switch-uniform ( -- ) ['] partition-uniform pool-set-partitioner ;
switch-uniform
fb-cache-valid? 0= s" non-align4 policy invalidates the cache" check
." QWEN_UNIFORM_INVALIDATES=1" cr

fb-close
." 009I4R3_QWEN35_WORKER_REUSE_OK" cr
mark
bye
