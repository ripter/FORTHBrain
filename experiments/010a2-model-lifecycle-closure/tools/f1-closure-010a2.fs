\ 010A.2 — independent F1 closure probe.
\
\ Written for this closure verification (not a copy of the 010A.1 durable
\ suite). Engine-level, SmolLM2 process, public engine words only.
\
\ Verifies the F1 closure requirements:
\   V0  every public information word is safe and consistent in a fresh,
\       never-loaded process (the previously aborting fb-support-class$)
\   V1  loaded-state indicators accurately reflect the current engine state
\   V2  a failed *replacement* leaves the documented recoverable unloaded
\       state, reports no previous model identity, and preserves the
\       original loading diagnostic
\   V3  the same failure through fb-open preserves the same diagnostic
\       (the review observed corrupted, differing codes)
\   V4  subsequent valid loading and generation work
\   V5  normal unloading publishes the *same* unloaded information surface
\       as the failed replacement (byte-compared)
\   V6  execution-configuration words still work in the unloaded state
require /Users/<user>/dev/FORTHBrain/forthbrain.fs

: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path { a u } a u getenv dup 0= if 2drop s" " then ;
: m-sm ( -- a u ) s" FB2_SMOLLM2" env-path ;
: m-out ( -- a u ) s" FB2_OUT" env-path ;
: no-emit ( a u -- ) 2drop ;
' no-emit fb-set-emit

Create ids 512 cells allot
: P ( -- n ) s" Hello world" ids 512 fb-tokenize ;

\ --- full public information surface, captured as one comparable string -----
Create surf 4096 allot
Variable surflen 0 surflen !
: s-cat ( a u -- ) { a u }
  surflen @ u + 4096 > if 2drop exit then
  a surf surflen @ + u move  u surflen +! ;
Create chbuf 2 allot
: s-ch ( c -- ) chbuf c! chbuf 1 s-cat ;
: s-num ( n -- ) dup 0< if [char] - s-ch negate then s>d <# #s #> s-cat ;
: s-brk ( a u -- ) [char] [ s-ch s-cat [char] ] s-ch ;

: dump-surface ( -- )
  0 surflen !
  s" loaded=" s-cat        fb-loaded? s-num
  s" open=" s-cat          brain-open? s-num
  s" class=" s-cat         fb-support-class s-num
  s" class$=" s-cat        fb-support-class$ s-brk
  s" config=" s-cat        fb-model-config$ s-brk
  s" arch=" s-cat          fb-model-architecture$ s-brk
  s" name=" s-cat          fb-model-name$ s-brk
  s" quant=" s-cat         fb-model-quant$ s-brk
  s" lim=" s-cat           fb-model-limitations$ s-brk
  s" params=" s-cat        fb-model-params s-num
  s" bytes=" s-cat         fb-model-bytes s-num
  s" dims=" s-cat          fb-model-layers s-num s" /" s-cat
                           fb-model-width s-num s" /" s-cat
                           fb-model-vocab s-num s" /" s-cat
                           fb-model-context s-num
  s" ctx=" s-cat           fb-context-used s-num s" /" s-cat
                           fb-context-capacity s-num
  s" cache=" s-cat         fb-cache-valid? s-num
  s" exp27b=" s-cat        fb-experimental-27b? s-num
  s" lasttok=" s-cat       fb-last-token-count s-num
  s" exec=" s-cat          fb-execution-kind s-num
  s" profile=" s-cat       fb-profile$ s-brk ;
: show-surface ( -- ) ."  SURFACE " surf surflen @ type cr ;

Create capA 4096 allot  Variable capAlen 0 capAlen !
Create capB 4096 allot  Variable capBlen 0 capBlen !
: cap-to-A ( -- ) surf capA surflen @ move  surflen @ capAlen ! ;
: cap-to-B ( -- ) surf capB surflen @ move  surflen @ capBlen ! ;
: cap-eq ( -- flag )
  capAlen @ capBlen @ = if
    capA capAlen @ capB capBlen @ compare 0=
  else false then ;

\ --- diagnostic capture ------------------------------------------------------
Create diag1 256 allot  Variable diag1len 0 diag1len !
: save-diag1 ( a u -- ) { a u | n } u 256 min to n  a diag1 n move  n diag1len ! ;
: diag1-has ( a u -- flag ) diag1 diag1len @ 2swap search nip nip ;

\ --- logit capture ----------------------------------------------------------
Create pb 320 allot
: dump-logits ( name-a name-u -- )
  { na nu | ea eu }
  m-out to eu to ea
  eu 0= if 2drop exit then
  ea pb eu move
  [char] / pb eu + c!
  na pb eu 1+ + nu move
  pb eu nu + 1+ w/o create-file throw dup >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw
  r> close-file throw ;

\ --- V0 ---------------------------------------------------------------------
: v0 ( -- )
  ." V0 fresh process, never loaded" cr
  dump-surface show-surface
  fb-loaded? 0= s" V0 fb-loaded? 0" check
  brain-open? 0= s" V0 brain-open? 0" check
  fb-support-class 0= s" V0 class 0" check
  fb-support-class$ s" none" str= s" V0 class$ none (no abort)" check
  fb-model-config$ nip 0= s" V0 config empty" check
  fb-model-architecture$ nip 0= s" V0 arch empty" check
  fb-model-name$ nip 0= s" V0 name empty" check
  fb-model-quant$ nip 0= s" V0 quant empty" check
  fb-model-limitations$ nip 0= s" V0 limitations empty" check
  fb-model-params 0= s" V0 params 0" check
  fb-model-bytes 0= s" V0 bytes 0" check
  fb-model-layers 0= s" V0 layers 0" check
  fb-model-width 0= s" V0 width 0" check
  fb-model-vocab 0= s" V0 vocab 0" check
  fb-model-context 0= s" V0 context 0" check
  fb-context-used 0= s" V0 context used 0" check
  fb-context-capacity 0= s" V0 context capacity 0" check
  fb-cache-valid? 0= s" V0 cache invalid" check
  fb-profile$ s" none" str= s" V0 profile none" check
  fb-load-check-count 0= s" V0 zero inspections" check
  fb-info ;

\ --- V1 ---------------------------------------------------------------------
: v1 ( -- )
  ." V1 load SmolLM2 and generate" cr
  m-sm 2048 ['] fb-load catch 0= s" V1 load succeeds" check
  fb-loaded? s" V1 fb-loaded? 1" check
  brain-open? s" V1 brain-open? 1" check
  fb-support-class 1 = s" V1 class 1 (supported)" check
  fb-support-class$ s" supported" str= s" V1 class$ supported" check
  fb-model-config$ s" smollm2-135m" str= s" V1 config smollm2-135m" check
  fb-model-architecture$ s" llama" str= s" V1 arch llama" check
  fb-model-name$ nip 0> s" V1 name present" check
  fb-model-quant$ nip 0> s" V1 quant present" check
  fb-model-limitations$ nip 0> s" V1 limitations present" check
  fb-model-bytes 0> s" V1 working set present" check
  fb-model-layers 30 = s" V1 layers 30" check
  fb-model-width 576 = s" V1 width 576" check
  fb-model-vocab 49152 = s" V1 vocab 49152" check
  fb-context-capacity 2048 = s" V1 context capacity 2048" check
  fb-sampler-greedy
  ids P 4 fb-generate-tokens drop
  fb-last-token-count 1 >= s" V1 generation produced tokens" check
  dump-surface show-surface
  fb-load-check-count 1 = s" V1 one inspection per fb-load" check
  s" f1-baseline-logits.bin" dump-logits ;

\ --- V2 ---------------------------------------------------------------------
: v2 ( -- )
  ." V2 failed replacement while a model is loaded (the F1 window)" cr
  m-sm 5000 ['] fb-load catch { c1 }
  c1 0<> s" V2 replacement must fail" check
  ."  code1=" c1 . cr
  c1 error$ save-diag1
  ."  diag1=[" diag1 diag1len @ type ." ]" cr
  s" max-seq" diag1-has s" V2 original cgen diagnostic preserved" check
  dump-surface cap-to-B show-surface
  fb-loaded? 0= s" V2 fb-loaded? 0" check
  brain-open? 0= s" V2 brain-open? 0" check
  fb-support-class 0= s" V2 class 0" check
  fb-support-class$ s" none" str= s" V2 class$ none (safe)" check
  fb-model-config$ nip 0= s" V2 no stale config identity" check
  fb-model-architecture$ nip 0= s" V2 no stale architecture identity" check
  fb-model-name$ nip 0= s" V2 no stale model name" check
  fb-model-quant$ nip 0= s" V2 no stale tensor histogram" check
  fb-model-limitations$ nip 0= s" V2 no stale limitations" check
  fb-model-params 0= s" V2 params 0" check
  fb-model-bytes 0= s" V2 bytes 0" check
  fb-context-used 0= s" V2 context cleared" check
  fb-context-capacity 0= s" V2 context capacity 0" check
  fb-cache-valid? 0= s" V2 cache invalid" check ;

\ --- V3 ---------------------------------------------------------------------
: v3 ( -- )
  ." V3 the same failure through fb-open" cr
  m-sm 5000 ['] fb-open catch { c2 }
  c2 0<> s" V3 fb-open must fail" check
  ."  code2=" c2 . cr
  ."  diag2=[" c2 error$ type ." ]" cr
  c2 error$ s" max-seq" search nip nip s" V3 diagnostic preserved" check
  diag1 diag1len @ c2 error$ str= s" V3 identical diagnostic through both paths" check
  dump-surface show-surface
  fb-loaded? 0= s" V3 fb-loaded? 0" check
  fb-support-class$ s" none" str= s" V3 class$ none" check ;

\ --- V4 ---------------------------------------------------------------------
: v4 ( -- )
  ." V4 subsequent valid loading and generation" cr
  m-sm 2048 ['] fb-load catch 0= s" V4 recovery load succeeds" check
  fb-loaded? s" V4 loaded again" check
  fb-model-config$ s" smollm2-135m" str= s" V4 config restored" check
  fb-model-name$ nip 0> s" V4 name present again" check
  fb-sampler-greedy
  ids P 4 fb-generate-tokens drop
  fb-last-token-count 1 >= s" V4 generation works after recovery" check
  dump-surface show-surface
  s" f1-recovered-logits.bin" dump-logits ;

\ --- V5 ---------------------------------------------------------------------
: v5 ( -- )
  ." V5 normal unload publishes the same unloaded surface" cr
  fb-close
  dump-surface cap-to-A show-surface
  cap-eq s" V5 normal-unload surface == failed-replacement surface" check
  fb-loaded? 0= s" V5 fb-loaded? 0" check
  fb-support-class$ s" none" str= s" V5 class$ none" check ;

\ --- V6 ---------------------------------------------------------------------
: v6 ( -- )
  ." V6 execution-configuration words in the unloaded state" cr
  fb-use-auto
  1 fb-set-workers
  1 fb-set-batch-size
  fb-batch-size 1 = s" V6 batch size readable unloaded" check
  fb-configured-workers 1 = s" V6 workers readable unloaded" check
  fb-last-batch-fallback$ nip 0> s" V6 batch fallback$ safe unloaded" check
  fb-last-replay-reason$ nip 0> s" V6 replay reason$ safe unloaded" check
  m-sm 2048 ['] fb-load catch 0= s" V6 reload after config words" check
  fb-loaded? s" V6 loaded" check
  fb-model-config$ s" smollm2-135m" str= s" V6 config" check
  fb-close ;

v0 v1 v2 v3 v4 v5 v6
." F1_CLOSURE_010A2_OK" cr
bye
