\ 010A.R independent verification — process A (llama / smollm2 package).
\
\ Independent of the 010A durable suites. Exercises, through the public engine
\ interface only (fb-load / fb-load-check / fb-* information words):
\   T1  metadata-driven selection with a deliberately misleading file name
\   T2  live-model preservation across every pre-flight failure class
\       (including 40 same-package and 40 cross-package inspection cycles)
\   T3  zero-tensor scratch-parse stress (the reported double-free class)
\   T4  pre-flight tensor-requirement probe (zero-tensor file with valid dims)
\   T5  failed initialization -> recoverable unloaded state
\   T6  replacement invalidates incompatible neural state
\   T7  engine information surface after a failed replacement
require /Users/<user>/dev/FORTHBrain/forthbrain.fs

: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path { a u } a u getenv dup 0= if 2drop s" " then ;
: no-emit ( a u -- ) 2drop ;
' no-emit fb-set-emit

Create ids 512 cells allot
Create obuf 320 allot
Variable olen 0 olen !
: o-append ( a u -- ) { a u }
  olen @ u + 320 > if drop exit then
  a obuf olen @ + u move u olen +! ;
: o-reset ( -- ) 0 olen ! ;
: dump ( name-a name-u -- )
  o-reset s" FB_OUT" env-path o-append s" /" o-append o-append
  obuf olen @ w/o create-file throw dup >r
  cgen-logits-buf fb-model-vocab 4 * r@ write-file throw
  r> close-file throw ;

: P ( -- n ) s" Hello world" ids 512 fb-tokenize ;
: cap ( name-a name-u -- )
  2>r fb-reset fb-sampler-greedy ids P 1 fb-generate-tokens drop 2r> dump ;

: expects-check-fail ( a u -- )
  ['] fb-load-check catch 0<> s" expected this pre-flight to fail" check ;

\ --- live GGUF state snapshot ----------------------------------------------
Variable s-map 0 s-map !   Variable s-size 0 s-size !  Variable s-fd 0 s-fd !
Variable s-kv 0 s-kv !     Variable s-tt 0 s-tt !      Variable s-nkv 0 s-nkv !
Variable s-nt 0 s-nt !     Variable s-base 0 s-base !  Variable s-gs 0 s-gs !
: snap ( -- )
  brain-map-addr @ s-map ! brain-map-size @ s-size ! brain-fd @ s-fd !
  g-kv-tab @ s-kv ! g-t-tab @ s-tt ! g-nkv @ s-nkv ! g-ntensors @ s-nt !
  g-base @ s-base ! g-size @ s-gs ! ;
: same? ( -- flag )
  brain-map-addr @ s-map @ = brain-map-size @ s-size @ = and brain-fd @ s-fd @ = and
  g-kv-tab @ s-kv @ = and g-t-tab @ s-tt @ = and g-nkv @ s-nkv @ = and
  g-ntensors @ s-nt @ = and g-base @ s-base @ = and g-size @ s-gs @ = and ;
: report-state ( a u -- ) 2dup type ."  same=" same? if ." yes" else ." NO" then cr ;

\ --- T1 ---------------------------------------------------------------------
: t1 ( -- )
  ." T1 misnamed-file selection" cr
  s" FB_A_MISNAMED" env-path 2048 ['] fb-load catch 0= s" T1 load" check
  fb-model-config$ s" smollm2-135m" str= s" T1 config from metadata" check
  fb-model-architecture$ s" llama" str= s" T1 architecture from metadata" check
  fb-support-class$ s" supported" str= s" T1 class" check
  fb-model-limitations$ nip 0> s" T1 limitations present" check
  fb-close ;

\ --- T2 ---------------------------------------------------------------------
: t2 ( -- )
  ." T2 preservation across pre-flight failures" cr
  s" FB_A_SMOLLM2" env-path 2048 ['] fb-load catch 0= s" T2 load" check
  snap
  s" T2-base" cap
  40 0 ?do
    s" FB_A_SMOLLM2" env-path ['] fb-load-check catch 0= s" T2 same-package preflight" check
  loop
  s" T2 after 40 same-package preflights:" report-state
  40 0 ?do
    s" FB_A_QWEN08" env-path ['] fb-load-check catch 0<> s" T2 cross-package must fail" check
  loop
  s" T2 after 40 cross-package preflights:" report-state
  s" FB_A_BAD_MAGIC"   env-path expects-check-fail
  s" FB_A_BAD_ARCH"    env-path expects-check-fail
  s" FB_A_TOK_MISMATCH" env-path expects-check-fail
  s" FB_A_BAD_CONFIG"  env-path expects-check-fail
  s" /no/such/file.gguf" expects-check-fail
  s"     " expects-check-fail
  s" ~nosuchuser/x" expects-check-fail
  s" T2 after all failure classes:" report-state
  fb-loaded? s" T2 still loaded" check
  fb-model-config$ s" smollm2-135m" str= s" T2 config preserved" check
  fb-support-class$ s" supported" str= s" T2 class preserved" check
  s" T2-after" cap
  fb-close ;

\ --- T3 ---------------------------------------------------------------------
\ The zero-tensor file is the reported double-free class: the parser leaves
\ g-t-tab stale for zero-tensor files. 60 inspection cycles in one process,
\ then the live model must still be intact and generate identical logits.
Variable t3-accept 0 t3-accept !   Variable t3-reject 0 t3-reject !
: t3 ( -- )
  ." T3 zero-tensor scratch-parse stress" cr
  s" FB_A_SMOLLM2" env-path 2048 ['] fb-load catch 0= s" T3 load" check
  snap
  0 t3-accept ! 0 t3-reject !
  60 0 ?do
    s" FB_A_ZERO_TENSOR" env-path ['] fb-load-check catch if 1 t3-reject +! else 1 t3-accept +! then
  loop
  ." T3 zero-tensor preflights accepted=" t3-accept @ . ."  rejected=" t3-reject @ . cr
  s" T3 after 60 zero-tensor preflights:" report-state
  fb-loaded? s" T3 still loaded" check
  s" T3-after" cap
  fb-close ;

\ --- T4 ---------------------------------------------------------------------
\ Does the pre-flight validate tensor requirements, or only metadata? A file
\ with the exact validated SmolLM2-135M metadata and ZERO tensors is the
\ minimal probe. Outcome is reported, not asserted.
: t4 ( -- )
  ." T4 pre-flight tensor-requirement probe" cr
  s" FB_A_ZERO_TENSOR" env-path ['] fb-load-check catch { n }
  n 0= if
    ." T4_RESULT preflight=ACCEPTED_ZERO_TENSOR_FILE" cr
  else
    ." T4_RESULT preflight=REJECTED msg=" n error$ type cr
  then
  fb-loaded? 0= s" T4 unloaded" check
  s" FB_A_ZERO_TENSOR" env-path 2048 ['] fb-load catch { m }
  m 0= if
    ." T4_RESULT load=SUCCEEDED_ON_ZERO_TENSOR_FILE class=" fb-support-class$ type
    ."  config=" fb-model-config$ type cr
    fb-close
  else
    ." T4_RESULT load=FAILED msg=" m error$ type cr
    fb-loaded? 0= s" T4 clean unloaded after failed load" check
    brain-open? 0= s" T4 no Brain mapped" check
  then ;

\ --- T5 ---------------------------------------------------------------------
: t5 ( -- )
  ." T5 failed initialization recovery" cr
  s" FB_A_SMOLLM2" env-path 5000 ['] fb-load catch 0<> s" T5 oversized ctx must fail" check
  fb-loaded? 0= s" T5 unloaded" check
  brain-open? 0= s" T5 unmapped" check
  s" FB_A_SMOLLM2" env-path 2048 ['] fb-load catch 0= s" T5 recovery load" check
  s" T5-recovered" cap
  fb-close ;

\ --- T6 ---------------------------------------------------------------------
: t6 ( -- )
  ." T6 replacement state invalidation" cr
  s" FB_A_SMOLLM2" env-path 2048 ['] fb-load catch 0= s" T6 load 1" check
  s" The quick brown fox jumps over the lazy dog. " ids 512 fb-tokenize { n }
  ids n 8 fb-generate-tokens drop
  fb-context-used 0> s" T6 context used before replacement" check
  s" FB_A_SMOLLM2" env-path 2048 ['] fb-load catch 0= s" T6 replacement load" check
  fb-context-used 0= s" T6 context cleared by replacement" check
  fb-cache-valid? s" T6 cache valid after replacement" check
  s" T6-after-replace" cap
  fb-close ;

\ --- T7 ---------------------------------------------------------------------
: t7 ( -- )
  ." T7 engine information surface after a failed replacement" cr
  s" FB_A_SMOLLM2" env-path 2048 ['] fb-load catch 0= s" T7 load" check
  s" FB_A_SMOLLM2" env-path 5000 ['] fb-load catch 0<> s" T7 replacement must fail" check
  fb-loaded? 0= s" T7 unloaded" check
  ." T7_STATE class=" fb-support-class$ type
  ."  bytes=" fb-model-bytes .
  ."  config=[" fb-model-config$ type ." ]"
  ."  arch=[" fb-model-architecture$ type ." ]"
  ."  name=[" fb-model-name$ type ." ]"
  ."  quant=[" fb-model-quant$ type ." ]"
  ."  params=" fb-model-params .
  ."  limlen=" fb-model-limitations$ nip . cr
  \ a valid load must still recover
  s" FB_A_SMOLLM2" env-path 2048 ['] fb-load catch 0= s" T7 recovery load" check
  fb-close ;

t1 t2 t3 t4 t5 t6 t7
." INDEP_A_010AR_OK" cr
bye
