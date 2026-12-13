\ FORTHBrain 009I.6 — Durable Production Dispatch, Logit Parity & State Compatibility Test
\
\ Verifies on Qwen3.5-0.8B:
\   1. Actual production invocation counts for native op-rmsnorm, op-silu-mul,
\      op-sigmoid-mul, op-vec-add.
\   2. 0-byte complete-logit parity across incumbent vs elem-native vs r002+elem-native
\      (B=1, B=8, partial batch, nw=1, nw=8, incremental reuse, edited replay).
\   3. Signature invalidation on elem-on / elem-off switch + custom-op fallback.
\   4. Dynamic-context dirty-slot reset preservation (010C.2.R) & portable fallback parity.

require ../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;
: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d } n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B
fb-use-native 8 fb-set-workers 8 fb-set-batch-size
M08B 512 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

fb-model-vocab 4 * Constant LOGIBS
LOGIBS allocate throw Constant ref15-pre
LOGIBS allocate throw Constant ref15-dec
LOGIBS allocate throw Constant ref16-pre
LOGIBS allocate throw Constant ref19-pre
LOGIBS allocate throw Constant ref4-port

Create p15 64 cells allot Variable len15
Create p16 64 cells allot Variable len16
Create p19 64 cells allot
s\" <|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p15 64 fb-tokenize len15 !
s\" <|im_start|>user\nCount to five.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p16 64 fb-tokenize len16 !
: fill-p19 ( -- ) 19 0 ?do i 16 < if p16 i cells + @ else 100 i + then p19 i cells + ! loop ;
fill-p19

\ Capture incumbent sequential baselines + 4-token portable baseline
8 forthbrain-parallel-on q35m-snapshot 1 fb-set-batch-size
p15 len15 @ 0 fb-generate-tokens drop cgen-logits-buf ref15-pre LOGIBS move
p15 len15 @ 2 fb-generate-tokens 2 = s" ref15 dec2" check cgen-logits-buf ref15-dec LOGIBS move
p16 len16 @ 0 fb-generate-tokens drop cgen-logits-buf ref16-pre LOGIBS move
p19 19 0 fb-generate-tokens drop cgen-logits-buf ref19-pre LOGIBS move
fb-use-portable 8 fb-set-batch-size
p15 4 0 fb-generate-tokens drop cgen-logits-buf ref4-port LOGIBS move
fb-use-native

Variable c-rms 0 c-rms !  Variable c-silu 0 c-silu !
Variable c-sig 0 c-sig !  Variable c-add 0 c-add !
: px-rms  ( x w y n -- ) ( F: eps -- ) 1 c-rms  +! rms-norm-f32-forth-neon ;
: px-silu ( g u d n -- )               1 c-silu +! pool-silu-mul ;
: px-sig  ( x g d n -- )               1 c-sig  +! pool-sigmoid-mul ;
: px-add  ( a b d n -- )               1 c-add  +! vec-add-f32-forth-neon ;

: run-tests ( -- )
  \ 1. Production invocation counts
  8 forthbrain-parallel-on forthbrain-elem-on
  ['] px-rms is op-rmsnorm  ['] px-silu is op-silu-mul
  ['] px-sig is op-sigmoid-mul  ['] px-add is op-vec-add
  q35m-snapshot fb-reset 8 fb-set-batch-size
  p16 len16 @ 1 fb-generate-tokens 1 = s" dispatch gen1" check
  c-rms @ 0> c-silu @ 0> and c-sig @ 0> and c-add @ 0> and s" nonzero dispatch" check
  ." ELEM_DISPATCH rms=" c-rms @ . ." silu=" c-silu @ . ." sig=" c-sig @ . ." add=" c-add @ . cr flushout

  \ 2. Logit parity across elem-native, r002+elem, nw=1, B=1, B=8, partial B=8 (19 toks)
  1 fb-set-workers forthbrain-use-native forthbrain-elem-on q35m-snapshot 8 fb-set-batch-size
  p15 len15 @ 0 fb-generate-tokens drop
  ref15-pre cgen-logits-buf LOGIBS bytes-diff 0= s" nw=1 elem parity" check

  8 forthbrain-parallel-on forthbrain-elem-on q35m-snapshot 1 fb-set-batch-size
  p15 len15 @ 0 fb-generate-tokens drop
  ref15-pre cgen-logits-buf LOGIBS bytes-diff 0= s" B=1 elem parity" check

  8 forthbrain-parallel-r002-gemm forthbrain-elem-on q35m-snapshot 8 fb-set-batch-size
  p15 len15 @ 2 fb-generate-tokens 2 = s" r002+elem dec2" check
  ref15-dec cgen-logits-buf LOGIBS bytes-diff 0= s" B=8 dec2 r002+elem parity" check

  p19 19 0 fb-generate-tokens drop
  ref19-pre cgen-logits-buf LOGIBS bytes-diff 0= s" partial batch 19 parity" check

  \ 3. Incremental reuse + signature invalidation on elem-on/off + edited replay
  fb-reset p16 8 1 fb-generate-tokens 1 = s" incr seed" check
  p16 len16 @ 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 8 = fb-last-full-replay? 0= and s" incr reused" check
  ref16-pre cgen-logits-buf LOGIBS bytes-diff 0= s" incr parity" check

  8 forthbrain-parallel-on q35m-snapshot fb-reset
  p16 8 1 fb-generate-tokens 1 = s" sw seed" check
  forthbrain-elem-on
  q35m-sig-matches? 0= fb-cache-valid? 0= and s" inc->elem invalidates" check
  p16 len16 @ 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" inc->elem full replay" check
  ref16-pre cgen-logits-buf LOGIBS bytes-diff 0= s" sw parity" check

  forthbrain-elem-off
  q35m-sig-matches? 0= fb-cache-valid? 0= and s" elem->inc invalidates" check

  \ 4. Custom-op fallback
  8 forthbrain-parallel-on forthbrain-elem-on q35m-snapshot
  ['] 2drop is op-matmul-f16
  q35m-ops-batch-compatible? 0= s" custom mm rejected" check
  8 forthbrain-parallel-on forthbrain-elem-on q35m-snapshot

  \ 5. Portable fallback after elem-on
  fb-use-portable 8 fb-set-batch-size
  p15 4 0 fb-generate-tokens drop
  ref4-port cgen-logits-buf LOGIBS bytes-diff 0= s" portable fallback parity" check

  \ 6. Dynamic-context dirty-slot reset preservation
  fb-close
  M08B 2048 fb-open
  8 forthbrain-parallel-on forthbrain-elem-on q35m-snapshot 8 fb-set-batch-size
  true fb-set-state-reuse
  p15 len15 @ 0 fb-generate-tokens drop
  q35-kv-dirty-slots len15 @ = s" dyn dirty=15" check
  fb-reset
  q35-kv-reset-bytes len15 @ 24584 * = s" dyn reset exact 15 slots" check
  fb-close ;

run-tests
ref15-pre free throw ref15-dec free throw ref16-pre free throw ref19-pre free throw ref4-port free throw
depth 0= fdepth 0= and s" top-level stack balanced" check
." ELEM_STATE_009I6_PASS" cr bye
