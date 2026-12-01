\ FORTHBrain Experiment 007B — Uncached Autoregressive Text Generation in Forth
\
\ Connects:
\   text -> tok-encode (src/tokenizer.fs)
\        -> model-forward-last (src/model-forward.fs + Exp 007A native kernels)
\        -> op-select-token (src/sampler.fs)
\        -> tok-stream-push (incremental UTF-8 decoder)
\
\ Scope & Practical Limits (uncached full-sequence recomputation):
\   - GEN-DEFAULT-MAX-SEQ = 128, GEN-HARD-MAX-SEQ = 256.
\   - Rejects unsupported sequence lengths (prompt_len < 1, max_new < 0,
\     prompt_len + max_new > gen-max-seq) BEFORE executing the model.
\   - Preserves single-controller ownership, quiescent boundaries, and reentrancy rejection.

require model-forward.fs
require tokenizer.fs
require sampler.fs

128 constant GEN-DEFAULT-MAX-SEQ
256 constant GEN-HARD-MAX-SEQ
16384 constant GEN-FMT-CAP

0 constant GEN-STOP-MAX
1 constant GEN-STOP-EOG
2 constant GEN-STOP-USER

Variable gen-ready          0 gen-ready !
Variable gen-busy           0 gen-busy !
Variable gen-max-seq        0 gen-max-seq !
Variable gen-prompt-len     0 gen-prompt-len !
Variable gen-n-gen          0 gen-n-gen !
Variable gen-stop-reason    0 gen-stop-reason !
Variable gen-render-special 0 gen-render-special !
Variable gen-stream-on      1 gen-stream-on !

\ Timing diagnostics (microseconds, populated on every generation run)
Variable gen-encode-us      0 gen-encode-us !
Variable gen-ttft-us        0 gen-ttft-us !
Variable gen-total-us       0 gen-total-us !
Variable gen-fwd-us         0 gen-fwd-us !
Variable gen-sample-us      0 gen-sample-us !
Variable gen-decode-us      0 gen-decode-us !

0 Value gen-seq-buf         \ [gen-max-seq] cells: prompt + generated token IDs
0 Value gen-logits-buf      \ [vocab_size] 4B floats: final-position logits
0 Value gen-fmt-buf         \ [GEN-FMT-CAP] bytes: chat formatting buffer
0 Value gen-step-us         \ [gen-max-seq] cells: per-step latency in us

\ Optional user stop/inspection hook called after each generated token
Defer on-gen-token ( tok-id step -- stop? )
: gen-hook-noop ( tok-id step -- stop? ) 2drop false ;
' gen-hook-noop is on-gen-token

: ?gen-ready ( -- )
  ?model-ready
  ?tok-ready
  gen-ready @ 0= if s" gen: call gen-alloc before generating" exception throw then ;

: gen-free-one ( addr -- ) ?dup if free throw then ;

: gen-free ( -- )
  ?matvec-quiescent
  gen-busy @ 0<> if s" gen: cannot free while generation is active" exception throw then
  gen-seq-buf    gen-free-one  0 to gen-seq-buf
  gen-logits-buf gen-free-one  0 to gen-logits-buf
  gen-fmt-buf    gen-free-one  0 to gen-fmt-buf
  gen-step-us    gen-free-one  0 to gen-step-us
  0 gen-max-seq !  0 gen-ready !
  sampler-free
  tok-ready @ if tok-free then
  m-ready @ if model-free then ;

\ Initialize model, tokenizer, and generation scratch for up to max-seq total tokens.
: gen-alloc ( max-seq -- )
  ?brain-open
  ?matvec-quiescent
  gen-busy @ 0<> if s" gen: cannot re-allocate while generation is active" exception throw then
  dup 2 < over GEN-HARD-MAX-SEQ > or if
    drop s" gen: max-seq must be in [2, 256] for uncached generation" exception throw
  then
  gen-ready @ if gen-free then
  dup gen-max-seq !
  model-alloc
  tok-init
  gen-max-seq @ cells     allocate throw to gen-seq-buf
  model-vocab-size 4 *    allocate throw to gen-logits-buf
  GEN-FMT-CAP             allocate throw to gen-fmt-buf
  gen-max-seq @ cells     allocate throw to gen-step-us
  1 gen-ready ! ;

: gen-total-scratch-bytes ( -- u )
  model-scratch-bytes tok-mem-usage +
  gen-max-seq @ 2 * cells +
  model-vocab-size 4 * +
  GEN-FMT-CAP + ;

\ Core uncached autoregressive loop starting from `n-prompt` validated token IDs in `init-ids`.
\ Leaves full sequence in `gen-seq-buf[0 .. gen-prompt-len + gen-n-gen - 1]`.
: (gen-loop) ( init-ids n-prompt max-new -- n-gen )
  { init-ids np maxn }
  np 1 < if s" gen: prompt must contain at least 1 token" exception throw then
  maxn 0< if s" gen: max-new must be >= 0" exception throw then
  np maxn + gen-max-seq @ > if
    s" gen: prompt_len + max_new exceeds gen-max-seq" exception throw
  then
  \ Validate all initial prompt token IDs upfront
  np 0 do
    init-ids i cells + @ dup 0< swap model-vocab-size >= or if
      s" gen: prompt token id out of range" exception throw
    then
  loop

  init-ids gen-seq-buf np cells move
  np gen-prompt-len !
  0 gen-n-gen !
  GEN-STOP-MAX gen-stop-reason !
  0 gen-ttft-us !  0 gen-fwd-us !  0 gen-sample-us !  0 gen-decode-us !
  tok-stream-reset

  utime drop { t-loop0 }
  np { cur-len }

  maxn 0 ?do
    utime drop { t-step0 }

    \ 1. Uncached full-sequence forward pass (recomputes all cur-len tokens)
    gen-seq-buf gen-logits-buf 0 cur-len model-forward-last
    utime drop { t-after-fwd }
    t-after-fwd t-step0 - gen-fwd-us +!

    \ 2. Select next token via replaceable deferred op-select-token
    gen-logits-buf model-vocab-size op-select-token { next-tok }
    utime drop { t-after-samp }
    t-after-samp t-after-fwd - gen-sample-us +!

    \ 3. Append token to sequence
    next-tok gen-seq-buf cur-len cells + !
    cur-len 1+ to cur-len
    1 gen-n-gen +!

    \ 4. Record TTFT on step 0 & per-step latency
    i 0= if t-after-samp t-loop0 - gen-ttft-us ! then
    t-after-samp t-step0 - gen-step-us i cells + !

    \ 5. Check reference-model EOG tokens (0 <|endoftext|>, 2 <|im_end|>, 4 <reponame>)
    next-tok tok-eog? if
      gen-render-special @ gen-stream-on @ and if
        next-tok true tok-stream-push
      then
      GEN-STOP-EOG gen-stop-reason !
      leave
    then

    \ 6. Stream decoded UTF-8 bytes incrementally
    gen-stream-on @ if
      utime drop { td0 }
      next-tok gen-render-special @ tok-stream-push
      utime drop td0 - gen-decode-us +!
    then

    \ 7. Optional user hook
    next-tok i on-gen-token if
      GEN-STOP-USER gen-stop-reason !
      leave
    then
  loop

  gen-stream-on @ if tok-stream-flush then
  utime drop t-loop0 - gen-total-us !
  gen-n-gen @ ;

: gen-from-tokens ( init-ids n-prompt max-new -- n-gen )
  ?gen-ready
  gen-busy @ 0<> if 2drop drop s" gen: reentrant generation call rejected" exception throw then
  1 gen-busy !
  ['] (gen-loop) catch ?dup if
    0 gen-busy !
    throw
  then
  0 gen-busy ! ;

\ High-level raw text completion: encode raw text (parse-special=0, add-special=0) and generate.
: generate-raw ( prompt-a prompt-u max-new -- n-gen )
  ?gen-ready
  { pa pu maxn }
  gen-max-seq @ cells allocate throw { pbuf }
  utime drop { te0 }
  pa pu pbuf gen-max-seq @ false false ['] tok-encode catch ?dup if
    pbuf free throw throw
  then
  { np }
  utime drop te0 - gen-encode-us !
  pbuf np maxn ['] gen-from-tokens catch ?dup if
    pbuf free throw throw
  then
  pbuf free throw ;

\ High-level chat completion using verified SmolLM2 chat template (parse-special=1, add-special=0).
: generate-chat-sys ( sys-a sys-u user-a user-u max-new -- n-gen )
  ?gen-ready
  { sa su ua uu maxn }
  utime drop { te0 }
  sa su ua uu true gen-fmt-buf GEN-FMT-CAP chat-format-smollm2 { flen }
  gen-max-seq @ cells allocate throw { pbuf }
  gen-fmt-buf flen pbuf gen-max-seq @ true false ['] tok-encode catch ?dup if
    pbuf free throw throw
  then
  { np }
  utime drop te0 - gen-encode-us !
  pbuf np maxn ['] gen-from-tokens catch ?dup if
    pbuf free throw throw
  then
  pbuf free throw ;

: generate-chat ( user-a user-u max-new -- n-gen )
  { ua uu maxn }
  0 0 ua uu maxn generate-chat-sys ;
