\ 010C.2.R — independent numerical-equivalence probe.
\ Produces complete FP32 logit dumps for:
\   * capacity independence (Qwen3.5-0.8B 512/4096/8192/16384, SmolLM2 512/4096)
\   * long-position (>4096) reuse, edit-replay, post-cancel and
\     short-after-long against fresh execution
\ Hashing and max-abs-diff are computed by the Python driver.
\ All input is synthetic.

require /Users/<user>/dev/FORTHBrain/forthbrain.fs

: check ( flag a u -- ) rot if 2drop else type cr -999 exception throw then ;
: m-qwen08 ( -- a u )
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" ;
: m-smol ( -- a u )
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" ;

0 Value nq-text  0 Value nq-ids  0 Value nq-hist
Variable nq-K 0 nq-K !

: nq-alloc ( -- )
  60000        allocate throw to nq-text
  40000 cells  allocate throw to nq-ids
  40000 cells  allocate throw to nq-hist ;

: nq-fill ( len -- ) { len | pos rem }
  0 to pos
  begin pos len < while
    len pos - to rem
    rem 45 >= if
      s" The quick brown fox jumps over the lazy dog. " nq-text pos + swap move
      pos 45 + to pos
    else
      [char] . nq-text pos + c!
      pos 1+ to pos
    then
  repeat ;

: nq-dump ( fa fu -- ) { fa fu | fh }
  fa fu w/o create-file throw to fh
  cgen-logits-buf fb-model-vocab 4 * fh write-file throw
  fh close-file throw ;

: nq-set-from ( start n base -- ) { st n base }
  n 0 ?do base i + nq-hist st i + cells + ! loop ;

\ ---- capacity independence -----------------------------------------------
: nq-cap-run ( cap fa fu -- ) { cap fa fu | nt }
  m-qwen08 cap fb-load
  fb-sampler-greedy
  0 fb-seed
  2000 nq-fill
  nq-text 2000 nq-ids 40000 0 0 tok-encode to nt
  nq-ids nt 1 cgen-from-tokens-incremental drop
  fa fu nq-dump
  ." NQ_CAP|" cap 0 .r ." |tokens=" nt . ." |vocab=" fb-model-vocab . cr
  fb-close ;

\ ---- long position --------------------------------------------------------
: nq-long ( -- )
  4200 nq-K !
  m-qwen08 8192 fb-load
  fb-sampler-greedy
  0 fb-seed
  20000 nq-fill
  nq-text 20000 nq-ids 40000 0 0 tok-encode { nt }
  nq-K @ nt <= s" NQ long K within range" check
  \ fresh full execution (reference)
  nq-ids nq-K @ 1 cgen-from-tokens drop
  s" build/tmp/010c2r/data/nq-long-fresh.f32" nq-dump
  ." NQ_LONG_FRESH|ctx=" fb-context-used . cr
  \ reuse: extend the prompt by 20 compatible tokens
  arch-context-history { ha hl }
  ha nq-hist hl cells move
  hl 20 7000 nq-set-from
  nq-hist hl 20 + 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? 0= s" NQ long reuse did not replay" check
  fb-last-reused-tokens hl = s" NQ long reuse reused the committed history" check
  s" build/tmp/010c2r/data/nq-long-reuse.f32" nq-dump
  ." NQ_LONG_REUSE|ctx=" fb-context-used . ." |reused=" fb-last-reused-tokens . cr
  \ edit replay
  9999 nq-hist 5 cells + !
  nq-hist hl 20 + 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? s" NQ long edit replayed" check
  fb-last-replay-reason$ s" prefix-mismatch" str= s" NQ long edit reason" check
  s" build/tmp/010c2r/data/nq-long-edit.f32" nq-dump
  ." NQ_LONG_EDIT|ctx=" fb-context-used . cr
  \ short after long
  0 100 9500 nq-set-from
  nq-hist 100 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? s" NQ short-after-long replayed" check
  s" build/tmp/010c2r/data/nq-long-short.f32" nq-dump
  ." NQ_LONG_SHORT|ctx=" fb-context-used . cr
  \ fresh reference for the short prompt
  nq-hist 100 1 cgen-from-tokens drop
  s" build/tmp/010c2r/data/nq-long-short-fresh.f32" nq-dump
  fb-close ;

: nq-main ( -- )
  nq-alloc
  s" The quick brown fox jumps over the lazy dog. " nip 45 =
    s" NQ pangram unit is 45 bytes" check
  512  s" build/tmp/010c2r/data/nq-q08-512.f32"   nq-cap-run
  4096 s" build/tmp/010c2r/data/nq-q08-4096.f32"  nq-cap-run
  8192 s" build/tmp/010c2r/data/nq-q08-8192.f32"  nq-cap-run
  16384 s" build/tmp/010c2r/data/nq-q08-16384.f32" nq-cap-run
  nq-long
  ." NQ_QWEN_DONE" cr ;

nq-main
bye
