\ FORTHBrain Experiment 007C — Cached Autoregressive Text Generation in Forth
\
\ Preserves all Experiment 007B uncached generation words (`generate-raw`, `generate-chat`,
\ `gen-from-tokens`) intact while adding persistent-KV cached generation:
\   cgen-alloc              ( max-seq -- )
\   cgen-free               ( -- )
\   cgen-reset              ( -- )
\   cgen-from-tokens        ( init-ids n-prompt max-new -- n-gen )
\   cgen-continue           ( max-new -- n-gen )
\   generate-raw-cached     ( prompt-a prompt-u max-new -- n-gen )
\   generate-chat-cached    ( user-a user-u max-new -- n-gen )
\   generate-chat-sys-cached ( sys-a sys-u user-a user-u max-new -- n-gen )
\
\ Emitted vs. committed token accounting:
\   After prefilling `n-prompt` tokens, `kv-length == n-prompt` and `cgen-logits-buf` holds
\   logits for `n-prompt - 1`, predicting emitted token 0. Each subsequent decode step feeds
\   the previously emitted token into `model-cached-step` (committing it to the KV cache) and
\   produces the next logits. The final emitted non-EOG token is stored in `cgen-pending-tok`
\   (not yet fed into the KV cache) so `cgen-continue` feeds it cleanly with zero duplication
\   and zero skipped tokens!

require generation-common.fs
require architectures.fs
require tokenizer.fs
require sampler.fs
require generate.fs

Variable cgen-ready          0 cgen-ready !
Variable cgen-busy           0 cgen-busy !
Variable cgen-max-seq        0 cgen-max-seq !
Variable cgen-prompt-len     0 cgen-prompt-len !
Variable cgen-n-gen          0 cgen-n-gen !
Variable cgen-stop-reason    0 cgen-stop-reason !
Variable cgen-stream-on      1 cgen-stream-on !
Variable cgen-render-special 0 cgen-render-special !
Variable cgen-pending-tok   -1 cgen-pending-tok !   \ last emitted token not yet in KV cache (-1 = none)

\ Separate prefill vs incremental decode diagnostics (microseconds)
Variable cgen-encode-us      0 cgen-encode-us !
Variable cgen-prefill-us     0 cgen-prefill-us !
Variable cgen-decode-us      0 cgen-decode-us !
Variable cgen-ttft-us        0 cgen-ttft-us !
Variable cgen-decode-fwd-us  0 cgen-decode-fwd-us !
Variable cgen-sample-us      0 cgen-sample-us !
Variable cgen-utf8-us        0 cgen-utf8-us !
Variable cgen-total-us       0 cgen-total-us !

0 Value cgen-out-ids         \ [cgen-max-seq] cells: generated token IDs of last call
0 Value cgen-logits-buf      \ [vocab_size] 4B floats
0 Value cgen-fmt-buf         \ [GEN-FMT-CAP] bytes
0 Value cgen-step-us         \ [cgen-max-seq] cells: per-token latency in us
4096 constant CGEN-MAX-CONTEXT

: ?cgen-ready ( -- )
  ?arch-ready
  ?tok-ready
  cgen-ready @ 0= if s" cgen: call cgen-alloc before cached generation" exception throw then ;

: cgen-free-one ( addr -- ) ?dup if free throw then ;

: cgen-free ( -- )
  ?matvec-quiescent
  cgen-busy @ 0<> if s" cgen: cannot free while cached generation is active" exception throw then
  cgen-out-ids    cgen-free-one  0 to cgen-out-ids
  cgen-logits-buf cgen-free-one  0 to cgen-logits-buf
  cgen-fmt-buf    cgen-free-one  0 to cgen-fmt-buf
  cgen-step-us    cgen-free-one  0 to cgen-step-us
  -1 cgen-pending-tok !
  0 cgen-encode-us !  0 cgen-prefill-us !  0 cgen-decode-us !
  0 cgen-ttft-us !    0 cgen-decode-fwd-us !  0 cgen-sample-us !
  0 cgen-utf8-us !    0 cgen-total-us !
  0 cgen-max-seq !  0 cgen-ready !
  arch-free
  sampler-free
  tok-free ;

\ Allocate 1-token model scratch + tokenizer + persistent FP32 KV cache of capacity `max-seq`!
: cgen-alloc ( max-seq -- )
  ?brain-open
  arch-selected? 0= if arch-select then
  ?matvec-quiescent
  cgen-busy @ 0<> if s" cgen: cannot allocate while cached generation is active" exception throw then
  dup 1 < over CGEN-MAX-CONTEXT > or if
    drop s" cgen: max-seq must be in [1, 4096]" exception throw
  then
  cgen-ready @ if cgen-free then
  dup cgen-max-seq !
  dup arch-alloc
  tok-init
  dup cells              allocate throw to cgen-out-ids
  arch-model-vocab 4 *   allocate throw to cgen-logits-buf
  GEN-FMT-CAP            allocate throw to cgen-fmt-buf
  cells                  allocate throw to cgen-step-us
  -1 cgen-pending-tok !
  1 cgen-ready ! ;

: cgen-reset ( -- )
  ?cgen-ready
  arch-reset
  -1 cgen-pending-tok !
  0 cgen-prompt-len !  0 cgen-n-gen ! ;

: cgen-total-scratch-bytes ( -- u )
  arch-model-scratch-bytes tok-mem-usage + arch-context-bytes +
  cgen-max-seq @ 2 * cells +
  arch-model-vocab 4 * +
  GEN-FMT-CAP + ;

\ Internal: given logits already populated in `cgen-logits-buf` (step 0) OR a pending
\ token in `cgen-pending-tok` (continuation), generate up to `max-new` tokens incrementally.
: (cgen-decode-loop) ( max-new have-logits? -- n-gen )
  { maxn have-lo }
  0 cgen-n-gen !
  GEN-STOP-MAX cgen-stop-reason !
  0 cgen-decode-fwd-us !  0 cgen-sample-us !  0 cgen-utf8-us !
  tok-stream-reset
  PROGRESS-DECODE 0 maxn progress

  maxn 0 ?do
    utime drop { t0 }
    i 0= have-lo and 0= if
      \ Feed pending token into KV cache and compute next logits
      cgen-pending-tok @ dup 0< if drop s" cgen: no pending token for decode step" exception throw then
      cgen-logits-buf arch-step
      -1 cgen-pending-tok !
      utime drop t0 - cgen-decode-fwd-us +!
    then

    utime drop { ts0 }
    cgen-logits-buf arch-model-vocab op-select-token { next-tok }
    utime drop ts0 - cgen-sample-us +!

    next-tok cgen-out-ids i cells + !
    1 cgen-n-gen +!
    utime drop t0 - cgen-step-us i cells + !
    PROGRESS-DECODE cgen-n-gen @ maxn progress

    next-tok tok-eog? if
      cgen-render-special @ cgen-stream-on @ and if
        next-tok true tok-stream-push
      then
      -1 cgen-pending-tok !
      GEN-STOP-EOG cgen-stop-reason !
      leave
    then

    next-tok cgen-pending-tok !

    cgen-stream-on @ if
      utime drop { tu0 }
      next-tok cgen-render-special @ tok-stream-push
      utime drop tu0 - cgen-utf8-us +!
    then

    next-tok i on-gen-token if
      GEN-STOP-USER cgen-stop-reason !
      leave
    then
  loop

  cgen-stream-on @ if tok-stream-flush then
  cgen-n-gen @ ;

\ Reset cache, prefill `n-prompt` tokens, and generate up to `max-new` tokens incrementally.
: cgen-from-tokens ( init-ids n-prompt max-new -- n-gen )
  ?cgen-ready
  cgen-busy @ 0<> if 2drop drop s" cgen: reentrant cached generation rejected" exception throw then
  { init-ids np maxn | t-all0 t-decode0 }
  np 1 < if s" cgen: prompt must contain at least 1 token" exception throw then
  maxn 0< if s" cgen: max-new must be >= 0" exception throw then
  \ Note: prefill commits `np` tokens; `maxn > 1` commits `maxn - 1` more decode tokens -> total `np + max(0, maxn-1) <= cap`
  np maxn 1- 0 max + arch-context-capacity > if
    s" cgen: prompt + decode steps exceed KV cache capacity" exception throw
  then

  1 cgen-busy !
  arch-reset
  -1 cgen-pending-tok !
  np cgen-prompt-len !
  utime drop to t-all0

  init-ids np cgen-logits-buf ['] arch-prefill catch ?dup if
    0 cgen-busy ! throw
  then
  utime drop t-all0 - cgen-prefill-us !

  utime drop to t-decode0
  maxn true ['] (cgen-decode-loop) catch ?dup if
    0 cgen-busy ! throw
  then
  { ng }
  utime drop t-decode0 - cgen-decode-us !
  utime drop t-all0 - cgen-total-us !
  ng 0> if cgen-prefill-us @ cgen-step-us @ + cgen-ttft-us ! else cgen-prefill-us @ cgen-ttft-us ! then
  0 cgen-busy !
  ng ;

\ Continue generating from the current valid KV cache (without duplicating or skipping pending token!).
\ Works after `cgen-from-tokens` OR after `arch-rebuild` (when `cgen-logits-buf` was refreshed)!
: cgen-continue ( max-new -- n-gen )
  ?cgen-ready
  ?arch-cache-valid
  cgen-busy @ 0<> if drop s" cgen: reentrant cached continuation rejected" exception throw then
  { maxn }
  maxn 0< if s" cgen: max-new must be >= 0" exception throw then
  cgen-pending-tok @ 0< if s" cgen: no active sequence to continue (call cgen-from-tokens first)" exception throw then
  arch-context-used maxn + arch-context-capacity > if s" cgen: continuation exceeds KV cache capacity" exception throw then
  1 cgen-busy !
  utime drop { t0 }
  maxn false ['] (cgen-decode-loop) catch ?dup if
    0 cgen-busy ! throw
  then
  utime drop t0 - cgen-total-us !
  cgen-total-us @ cgen-decode-us !
  0 cgen-prefill-us !  0 cgen-encode-us !
  cgen-n-gen @ 0> if cgen-step-us @ cgen-ttft-us ! else 0 cgen-ttft-us ! then
  0 cgen-busy ! ;

\ High-level cached raw text completion
: generate-raw-cached ( prompt-a prompt-u max-new -- n-gen )
  ?cgen-ready
  { pa pu maxn }
  arch-context-capacity cells allocate throw { pbuf }
  utime drop { te0 }
  pa pu pbuf arch-context-capacity false false ['] tok-encode catch ?dup if
    pbuf free throw throw
  then
  { np }
  utime drop te0 - cgen-encode-us !
  pbuf np maxn ['] cgen-from-tokens catch ?dup if
    pbuf free throw throw
  then
  pbuf free throw ;

\ High-level cached SmolLM2 chat completion (with explicit system prompt)
: generate-chat-sys-cached ( sys-a sys-u user-a user-u max-new -- n-gen )
  ?cgen-ready
  { sa su ua uu maxn }
  utime drop { te0 }
  sa su ua uu true cgen-fmt-buf GEN-FMT-CAP chat-format-smollm2 { flen }
  arch-context-capacity cells allocate throw { pbuf }
  cgen-fmt-buf flen pbuf arch-context-capacity true false ['] tok-encode catch ?dup if
    pbuf free throw throw
  then
  { np }
  utime drop te0 - cgen-encode-us !
  pbuf np maxn ['] cgen-from-tokens catch ?dup if
    pbuf free throw throw
  then
  pbuf free throw ;

: generate-chat-cached ( user-a user-u max-new -- n-gen )
  { ua uu maxn }
  0 0 ua uu maxn generate-chat-sys-cached ;
