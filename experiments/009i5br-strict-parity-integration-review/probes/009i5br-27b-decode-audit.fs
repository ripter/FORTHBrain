\ FORTHBrain 009I.5B.R — bounded 27B decode-step evidence audit.
\
\ Purpose: the archived 27B long32 "decode" capture is byte-identical to the
\ archived 27B long32 "prefill" capture, while the archived 27B w2 decode and
\ prefill captures differ. This probe determines, through the production entry
\ points, how many decode FORWARD steps actually ran on each 27B fixture.
\
\ Mechanism under test (src/generate-cached.fs `(cgen-decode-loop)`):
\   cgen-from-tokens calls `(cgen-run-decode)` with have-logits? = true, so
\   iteration 0 samples from the prefill logits WITHOUT running `arch-step`.
\   If that first sampled token satisfies `tok-eog?`, the loop `leave`s before
\   any `arch-step`, so `cgen-logits-buf` still holds the prefill logits and a
\   "decode" capture written afterwards equals the prefill capture.
\
\ The probe reports, per prompt fixture: the number of generated tokens, the
\ stop reason (0=MAX, 1=EOG, 2=USER), the generated token ids, and the byte
\ difference between the prefill logit vector and the post-decode logit vector.
\ It also writes both vectors for comparison against the archived captures.
\
\ No `{ }` locals are used in `audit` (this Gforth miscompiles multiple local
\ groups in one definition; see the archived kernel-contract.fs note).
\
\ Invoke from the repository root:
\   gforth experiments/009i5br-strict-parity-integration-review/probes/009i5br-27b-decode-audit.fs

require ../../../forthbrain.fs

Create pids-w2
  248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 , 198 , 248068 , 271 , 248069 , 271 ,
Create pids-long32
  248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
  198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
  198 , 846 , 271 , 12675 , 198 , 846 , 271 , 12675 ,
  198 , 248068 , 271 , 248069 , 271 , 846 , 271 , 271 ,

Variable p-ids   Variable p-np
Variable pre-buf  Variable pre-len
Variable post-buf Variable post-len
Variable a-tag   Variable a-tag-u
Variable a-bd    Variable a-ngen  Variable a-stop

Create name-buf 256 allot
Variable name-len 0 name-len !

: name+ ( a u -- )
  dup >r name-buf name-len @ + swap move r> name-len +! ;

Variable sfx-a Variable sfx-u

: build-name ( suffix-a suffix-u -- name-a name-u )
  sfx-u ! sfx-a !
  0 name-len !
  s" build/tmp/009i5br/captures/i5br-27b-" name+
  a-tag @ a-tag-u @ name+
  sfx-a @ sfx-u @ name+
  name-buf name-len @ ;

: write-bin ( addr bytes name-a name-u -- )
  w/o create-file throw >r
  r@ write-file throw
  r> close-file throw ;

Variable bd-a Variable bd-b Variable bd-n Variable bd-c

\ Note: this Gforth's ?do takes ( limit start ), so the count is pushed first.
: bytes-differ ( a1 a2 n -- n )
  bd-n ! bd-b ! bd-a !
  0 bd-c !
  bd-n @ 0 ?do
    bd-a @ i + c@ bd-b @ i + c@ <> if 1 bd-c +! then
  loop
  bd-c @ ;

: dump-prefill ( -- )
  fb-reset
  p-ids @ p-np @ 0 fb-generate-tokens drop
  cgen-logits-buf fb-model-vocab 4 * pre-len !
  pre-len @ allocate throw pre-buf !
  \ move is ( src dst n ): copy the model logits OUT into the audit buffer.
  cgen-logits-buf pre-buf @ pre-len @ move ;

: dump-postdecode ( -- )
  fb-reset
  p-ids @ p-np @ 8 fb-generate-tokens drop
  cgen-logits-buf fb-model-vocab 4 * post-len !
  post-len @ allocate throw post-buf !
  cgen-logits-buf post-buf @ post-len @ move
  fb-last-token-count a-ngen !
  fb-stop-reason a-stop ! ;

: audit ( tag-a tag-u -- )
  a-tag-u ! a-tag !
  a-tag @ a-tag-u @ type ." :" cr
  dump-prefill
  ."    prefill_vector_bytes=" pre-len @ . cr
  dump-postdecode
  ."    post_decode_vector_bytes=" post-len @ . cr
  ."    generated_tokens=" a-ngen @ . cr
  ."    stop_reason=" a-stop @ .
  a-stop @ 0 = if ."  (MAX)" else a-stop @ 1 = if ."  (EOG)" else ."  (USER)" then then cr
  ."    generated_ids=" a-ngen @ 0 ?do cgen-out-ids i cells + @ . loop cr
  pre-buf @ post-buf @ pre-len @ bytes-differ a-bd !
  ."    prefill_vs_post_decode_bytes_differ=" a-bd @ . cr
  a-bd @ 0= a-stop @ 1 = and if
    ."    decode_forward_steps=0  (first sampled token was EOG; arch-step never ran)" cr
  else
    ."    decode_forward_steps>=1" cr
  then
  pre-buf  @ pre-len  @ s" -prefill.bin"    build-name write-bin
  post-buf @ post-len @ s" -postdecode.bin" build-name write-bin ;

10 fb-set-workers
fb-use-native
8 fb-set-batch-size
s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 128 fb-open-experimental-27b
10 forthbrain-parallel-r002-strict
fb-reset
fb-sampler-greedy 0 fb-set-stream

." 009I5BR_27B_AUDIT_START model=Qwen3.8-27B-UD-Q8_K_XL nw=10 cfg=candidate req_batch=8 max_new=8" cr

pids-w2 p-ids ! 13 p-np !
s" w2" audit
pids-long32 p-ids ! 32 p-np !
s" long32" audit

." 009I5BR_27B_AUDIT_DONE" cr
fb-close bye
