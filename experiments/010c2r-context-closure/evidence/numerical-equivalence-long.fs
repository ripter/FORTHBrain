\ 010C.2.R — supplementary long-position probe: produces forced fresh-replay
\ references for the exact same token sequences used by the incremental
\ reuse and edit-replay cases.

require /Users/<user>/dev/FORTHBrain/forthbrain.fs

: check ( flag a u -- ) rot if 2drop else type cr -999 exception throw then ;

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

: nq-long ( -- )
  4200 nq-K !
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 8192 fb-load
  fb-sampler-greedy
  0 fb-seed
  20000 nq-fill
  nq-text 20000 nq-ids 40000 0 0 tok-encode { nt }
  nq-K @ nt <= s" NQ long K within range" check

  \ reference: fresh full execution of the K-token prompt
  nq-ids nq-K @ 1 cgen-from-tokens drop
  s" build/tmp/010c2r/data/nq2-long-fresh.f32" nq-dump
  ." NQ2_LONG_FRESH|ctx=" fb-context-used . cr

  \ build the continuation prompt: committed history + 20 compatible tokens
  arch-context-history { ha hl }
  hl nq-K @ = s" NQ2 committed history is K" check
  ha nq-hist hl cells move
  hl 20 7000 nq-set-from
  nq-hist hl 20 + { np2 }

  \ incremental reuse
  nq-hist np2 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? 0= s" NQ2 reuse did not replay" check
  fb-last-reused-tokens hl = s" NQ2 reuse reused committed history" check
  s" build/tmp/010c2r/data/nq2-long-reuse.f32" nq-dump
  ." NQ2_LONG_REUSE|ctx=" fb-context-used . ." |reused=" fb-last-reused-tokens . cr
  \ forced fresh replay of the SAME np2-token prompt
  nq-hist np2 1 cgen-from-tokens drop
  s" build/tmp/010c2r/data/nq2-long-reuse-fresh.f32" nq-dump
  ." NQ2_LONG_REUSE_FRESH|ctx=" fb-context-used . cr

  \ edited history -> prefix-mismatch replay
  9999 nq-hist 5 cells + !
  nq-hist np2 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? s" NQ2 edit replayed" check
  fb-last-replay-reason$ s" prefix-mismatch" str= s" NQ2 edit reason" check
  s" build/tmp/010c2r/data/nq2-long-edit.f32" nq-dump
  ." NQ2_LONG_EDIT|ctx=" fb-context-used . cr
  \ forced fresh replay of the SAME edited prompt
  nq-hist np2 1 cgen-from-tokens drop
  s" build/tmp/010c2r/data/nq2-long-edit-fresh.f32" nq-dump
  ." NQ2_LONG_EDIT_FRESH|ctx=" fb-context-used . cr

  \ shorter request after longer
  0 100 9500 nq-set-from
  nq-hist 100 1 cgen-from-tokens-incremental drop
  fb-last-full-replay? s" NQ2 short-after-long replayed" check
  s" build/tmp/010c2r/data/nq2-long-short.f32" nq-dump
  ." NQ2_LONG_SHORT|ctx=" fb-context-used . cr
  nq-hist 100 1 cgen-from-tokens drop
  s" build/tmp/010c2r/data/nq2-long-short-fresh.f32" nq-dump
  ." NQ2_LONG_SHORT_FRESH|ctx=" fb-context-used . cr
  fb-close ;

nq-alloc
s" The quick brown fox jumps over the lazy dog. " nip 45 =
  s" NQ2 pangram unit is 45 bytes" check
nq-long
." NQ2_DONE" cr
bye
