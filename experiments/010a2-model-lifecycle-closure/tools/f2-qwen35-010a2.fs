\ 010A.2 — independent F2 admission probe, Qwen3.5-0.8B (qwen35 package).
\
\ Written for this closure verification with independently generated fixtures
\ (build/tmp/010a2/scripts/make_fixtures_010a2.py). Runs in its own process
\ (one architecture package per process; the qwen35 package pulls in the
\ Apple native backend and the kv-cache include-ordering rule).
\
\ B0  the real Qwen3.5-0.8B loads and classifies as supported/qwen35-0.8b
\ B1  metadata-only file (valid 0.8B metadata, zero tensors) is rejected
\ B2  a complete layout missing blk.22.ssm_out.weight is rejected, naming it
\ B3  a complete layout with blk.7.attn_k.weight dims (1024,513) is rejected
\ B4  a complete layout with blk.11.attn_q.weight format Q4_0 is rejected
\ B5  the structurally complete valid layout still passes pre-flight
\ B6  the real 0.8B still passes pre-flight
\ B7  every rejected replacement pre-flight preserves the loaded model
\     (bit-identical live GGUF state) and generation still works
\ B8  the preserved Qwen3.8-27B admission predicate still refuses a file
\     carrying the complete validated 27B profile metadata and zero tensors
require /Users/<user>/dev/FORTHBrain/forthbrain.fs

: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path { a u } a u getenv dup 0= if 2drop s" " then ;
: m-08 ( -- a u ) s" FB2_QWEN08" env-path ;
: no-emit ( a u -- ) 2drop ;
' no-emit fb-set-emit

Create ids 512 cells allot
: P ( -- n ) s" Hello world" ids 512 fb-tokenize ;

\ --- live GGUF state snapshot ----------------------------------------------
Variable s-map 0 s-map !   Variable s-size 0 s-size !  Variable s-fd 0 s-fd !
Variable s-kv 0 s-kv !     Variable s-tt 0 s-tt !     Variable s-nkv 0 s-nkv !
Variable s-nt 0 s-nt !     Variable s-base 0 s-base ! Variable s-gs 0 s-gs !
: snap ( -- )
  brain-map-addr @ s-map ! brain-map-size @ s-size ! brain-fd @ s-fd !
  g-kv-tab @ s-kv ! g-t-tab @ s-tt ! g-nkv @ s-nkv ! g-ntensors @ s-nt !
  g-base @ s-base ! g-size @ s-gs ! ;
: same? ( -- flag )
  brain-map-addr @ s-map @ = brain-map-size @ s-size @ = and
  brain-fd @ s-fd @ = and
  g-kv-tab @ s-kv @ = and g-t-tab @ s-tt @ = and
  g-nkv @ s-nkv @ = and g-ntensors @ s-nt @ = and
  g-base @ s-base @ = and g-size @ s-gs @ = and ;

: expect-reject ( a u na nu -- )
  { a u na nu | code }
  a u ['] fb-load-check catch to code
  code 0= if s" expected pre-flight to reject" exception throw then
  ."  REJECT code=" code . cr
  ."    diag=[" code error$ type ." ]" cr
  code error$ na nu search nip nip s" rejection diagnostic category" check
  same? s" live GGUF state preserved after rejected pre-flight" check
  fb-loaded? s" model still loaded after rejected pre-flight" check
  fb-model-config$ s" qwen35-0.8b" str= s" config preserved" check
  fb-support-class$ s" supported" str= s" class preserved" check ;

: expect-accept ( a u -- )
  { a u | code }
  a u ['] fb-load-check catch to code
  code 0<> if
    ."  FAIL pre-flight rejected a file that must pass: [" code error$ type ." ]" cr
    s" expected pre-flight to accept" exception throw
  then
  ."  ACCEPT" cr
  same? s" live GGUF state preserved after accepted pre-flight" check
  fb-loaded? s" model still loaded after accepted pre-flight" check ;

\ --- phases -----------------------------------------------------------------
: b0 ( -- )
  ." B0 load the real Qwen3.5-0.8B" cr
  m-08 2048 ['] fb-load catch 0= s" B0 load" check
  fb-loaded? s" B0 loaded" check
  fb-model-config$ s" qwen35-0.8b" str= s" B0 config qwen35-0.8b" check
  fb-support-class$ s" supported" str= s" B0 class supported" check
  fb-model-architecture$ s" qwen35" str= s" B0 arch qwen35" check
  fb-model-layers 24 = s" B0 layers 24" check
  fb-model-width 1024 = s" B0 width 1024" check
  fb-model-vocab 248320 = s" B0 vocab 248320" check
  snap
  fb-sampler-greedy
  ids P 4 fb-generate-tokens drop
  fb-last-token-count 1 >= s" B0 generation produced tokens" check ;

: b1 ( -- )
  ." B1 metadata-only file (valid 0.8B metadata, zero tensors)" cr
  s" FB2_Q_ZERO" env-path s" required tensor layout" expect-reject ;
: b2 ( -- )
  ." B2 complete layout missing blk.22.ssm_out.weight" cr
  s" FB2_Q_MISSING" env-path s" required tensor layout" expect-reject ;
: b3 ( -- )
  ." B3 complete layout with blk.7.attn_k.weight dims (1024,513)" cr
  s" FB2_Q_WRONGDIM" env-path s" required tensor layout" expect-reject ;
: b4 ( -- )
  ." B4 complete layout with blk.11.attn_q.weight format Q4_0" cr
  s" FB2_Q_WRONGFMT" env-path s" required tensor layout" expect-reject ;
: b5 ( -- )
  ." B5 structurally complete valid layout must still pass" cr
  s" FB2_Q_VALID" env-path expect-accept ;
: b6 ( -- )
  ." B6 the real Qwen3.5-0.8B must still pass" cr
  m-08 expect-accept ;
: b7 ( -- )
  ." B7 generation after all rejected pre-flights" cr
  same? s" B7 live GGUF state unchanged" check
  fb-loaded? s" B7 still loaded" check
  fb-reset
  fb-sampler-greedy
  ids P 4 fb-generate-tokens drop
  fb-last-token-count 1 >= s" B7 generation works" check ;
: b8 ( -- )
  ." B8 preserved Qwen3.8-27B admission predicate" cr
  \ complete validated 27B profile metadata with zero tensors must not pass
  \ admission: the 27B configuration probe validates the tensor layout, so the
  \ file is refused as an unsupported configuration (unchanged 010A behaviour)
  s" FB2_Q27_PROFILE" env-path s" unsupported configuration" expect-reject ;

b0 b1 b2 b3 b4 b5 b6 b7 b8
." F2_QWEN35_010A2_OK" cr
bye
