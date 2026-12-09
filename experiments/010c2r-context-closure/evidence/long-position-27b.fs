\ 010C.2.R — bounded real Qwen3.8-27B long-position validation.
\ Allocated capacity 8192, 10 workers, batch 8, deterministic (greedy) sampling.
\ Verifies actual prefill beyond position 4096, actual committed decode beyond
\ that position, a small compatible continuation with correct state reuse, and
\ bitwise equality of the reuse result against a forced fresh full replay.
\ All input is synthetic (a repeated pangram sentence). No owner content.
\
\ File order matters: the q35 words only exist after `lp-load` selects the
\ qwen35 architecture package, so `lp-report` and the phases are defined after
\ the model is loaded.

require /Users/<user>/dev/FORTHBrain/forthbrain.fs

: check ( flag a u -- ) rot if 2drop else type cr -999 exception throw then ;
: m-27b ( -- a u )
  s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" ;

0 Value lp-text  0 Value lp-ids  0 Value lp-hist
0 Value lp-la  0 Value lp-lb  0 Value lp-lc

Variable lp-K    0 lp-K !
Variable lp-NP2  0 lp-NP2 !
Variable lp-HL   0 lp-HL !
Variable lp-nt   0 lp-nt !

: lp-alloc ( -- )
  40000        allocate throw to lp-text
  100000 cells allocate throw to lp-ids
  100000 cells allocate throw to lp-hist ;

: lp-fill ( len -- ) { len | pos rem }
  0 to pos
  begin pos len < while
    len pos - to rem
    rem 45 >= if
      s" The quick brown fox jumps over the lazy dog. " lp-text pos + swap move
      pos 45 + to pos
    else
      [char] . lp-text pos + c!
      pos 1+ to pos
    then
  repeat ;

: lp-set-from ( start n base -- ) { st n base }
  n 0 ?do base i + lp-hist st i + cells + ! loop ;

: lp-dump ( addr n fa fu -- ) { addr n fa fu | fh }
  fa fu w/o create-file throw to fh
  addr n fh write-file throw
  fh close-file throw ;

: lp-setup ( -- )
  lp-alloc
  s" The quick brown fox jumps over the lazy dog. " nip 45 =
    s" LP pangram unit is 45 bytes" check
  fb-use-auto
  10 fb-set-workers
  8 fb-set-batch-size
  fb-sampler-greedy
  0 fb-seed
  ." LP config: workers=" fb-configured-workers .
  ."  batch=" arch-prefill-batch-cfg @ . cr ;

: lp-load ( -- )
  utime drop { t0 }
  m-27b 8192 fb-load
  utime drop t0 - { dt }
  ." LP load_us=" dt . cr
  fb-context-capacity 8192 = s" LP allocated capacity is 8192" check
  fb-max-context 32768 = s" LP max_supported is 32768" check
  fb-model-context 262144 = s" LP model metadata is 262144" check
  arch-model-vocab 4 * allocate throw to lp-la
  arch-model-vocab 4 * allocate throw to lp-lb
  arch-model-vocab 4 * allocate throw to lp-lc
  20000 lp-fill
  lp-text 20000 lp-ids 100000 0 0 tok-encode lp-nt !
  ." LP tokenized 20000 bytes -> " lp-nt @ . ." tokens" cr
  lp-nt @ 4200 >= s" LP synthetic text yields >= 4200 tokens" check
  4110 lp-K !
  lp-K @ lp-nt @ <= s" LP K within tokenized range" check ;

lp-setup
lp-load

: lp-report ( ta tu -- ) { ta tu } ta tu type
  ."  ctx_used=" fb-context-used .
  ."  ctx_cap=" fb-context-capacity .
  ."  pos0=" arch-context-pos0 .
  ."  dirty=" q35-kv-dirty-slots .
  ."  reset_bytes=" q35-kv-reset-bytes .
  ."  reused=" fb-last-reused-tokens .
  ."  replay=" fb-last-replay-reason$ type
  ."  prefill_us=" cgen-prefill-us @ .
  ."  decode_us=" cgen-decode-us @ .
  cr ;

: lp-phase-a ( -- )
  utime drop { t0 | ng }
  lp-ids lp-K @ 4 cgen-from-tokens-incremental to ng
  utime drop t0 - { dt }
  s" [A-prefill]" lp-report
  ." LP A: prompt=" lp-K @ . ."  gen=" ng . ."  total_us=" dt . cr
  fb-context-used lp-K @ 3 + = s" LP A committed K+3 tokens" check
  fb-context-used 4096 > s" LP A context used beyond position 4096" check
  cgen-logits-buf lp-la arch-model-vocab 4 * move
  lp-la arch-model-vocab 4 * s" build/tmp/010c2r/data/lp-A.f32" lp-dump ;

: lp-phase-b ( -- )
  arch-context-history { ha hl | ng }
  hl lp-K @ 3 + = s" LP committed history is K+3" check
  hl lp-HL !
  ha lp-hist hl cells move
  hl 20 7000 lp-set-from
  hl 20 + lp-NP2 !
  utime drop { t0 }
  lp-hist lp-NP2 @ 1 cgen-from-tokens-incremental to ng
  utime drop t0 - { dt }
  s" [B-reuse]" lp-report
  ." LP B: prompt=" lp-NP2 @ . ."  gen=" ng . ."  total_us=" dt . cr
  fb-last-full-replay? 0= s" LP B reused state instead of replaying" check
  fb-last-reused-tokens lp-HL @ = s" LP B reused exactly the committed history" check
  fb-context-used lp-NP2 @ = s" LP B context used == NP2" check
  cgen-logits-buf lp-lb arch-model-vocab 4 * move
  lp-lb arch-model-vocab 4 * s" build/tmp/010c2r/data/lp-B.f32" lp-dump ;

: lp-phase-c ( -- )
  utime drop { t0 | ng }
  lp-hist lp-NP2 @ 1 cgen-from-tokens to ng
  utime drop t0 - { dt }
  s" [C-fresh-replay]" lp-report
  ." LP C: prompt=" lp-NP2 @ . ."  gen=" ng . ."  total_us=" dt . cr
  cgen-logits-buf lp-lc arch-model-vocab 4 * move
  lp-lc arch-model-vocab 4 * s" build/tmp/010c2r/data/lp-C.f32" lp-dump
  lp-lb arch-model-vocab 4 * lp-lc arch-model-vocab 4 * compare 0=
    s" LP long-position reuse logits == forced fresh full replay" check ;

lp-phase-a
lp-phase-b
lp-phase-c
." LP K=" lp-K @ . ."  HL=" lp-HL @ . ."  NP2=" lp-NP2 @ .
."  vocab=" arch-model-vocab . cr
." LP_A_OK=1" cr
fb-close
." LONG_POSITION_27B_DONE" cr
bye
