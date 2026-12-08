\ 010A.2 — independent F2 admission probe, SmolLM2-135M (llama package).
\
\ Written for this closure verification with independently generated fixtures
\ (build/tmp/010a2/scripts/make_fixtures_010a2.py). Engine-level, public
\ words only.
\
\ A1  metadata-only file (valid SmolLM2 metadata, zero tensors) is rejected
\ A2  a complete layout missing one required tensor is rejected, naming it
\ A3  a complete layout with one wrong tensor dimension is rejected
\ A4  a complete layout with one unsupported required format is rejected
\ A5  a complete layout with one wrong tensor rank is rejected
\ A6  the structurally complete valid layout still passes pre-flight
\ A7  the real SmolLM2 model still passes pre-flight
\ A8  every rejected replacement pre-flight preserves the loaded model:
\    bit-identical live GGUF state and byte-identical post-failure logits
\ A9  a rejected replacement through fb-load also preserves the loaded model
require /Users/<user>/dev/FORTHBrain/forthbrain.fs

: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path { a u } a u getenv dup 0= if 2drop s" " then ;
: m-real ( -- a u ) s" FB2_SMOLLM2" env-path ;
: m-out ( -- a u ) s" FB2_OUT" env-path ;
: no-emit ( a u -- ) 2drop ;
' no-emit fb-set-emit

Create ids 512 cells allot
: P ( -- n ) s" Hello world" ids 512 fb-tokenize ;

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

\ --- rejection helper -------------------------------------------------------
\ Runs a pre-flight that must fail; prints the diagnostic and asserts that
\ the loaded model survived untouched.
: expect-reject ( a u label-a label-u -- )
  { a u la lu | code }
  a u ['] fb-load-check catch to code
  code 0= if
    ."  FAIL " la lu type ." : pre-flight ACCEPTED a file that must be rejected" cr
    s" admission rejected" exception throw
  then
  ."  REJECT " la lu type ."  code=" code . cr
  ."    diag=[" code error$ type ." ]" cr
  same? s" live GGUF state preserved after rejected pre-flight" check
  fb-loaded? s" model still loaded after rejected pre-flight" check
  fb-model-config$ s" smollm2-135m" str= s" config preserved" check
  fb-support-class$ s" supported" str= s" class preserved" check ;

: expect-accept ( a u label-a label-u -- )
  { a u la lu | code }
  a u ['] fb-load-check catch to code
  code 0<> if
    ."  FAIL " la lu type ." : pre-flight REJECTED a file that must pass" cr
    ."    diag=[" code error$ type ." ]" cr
    s" admission accepted" exception throw
  then
  ."  ACCEPT " la lu type cr
  same? s" live GGUF state preserved after accepted pre-flight" check
  fb-loaded? s" model still loaded after accepted pre-flight" check
  fb-model-config$ s" smollm2-135m" str= s" config preserved after accept" check ;

\ --- phases -----------------------------------------------------------------
: a0 ( -- )
  ." A0 load the real SmolLM2 model" cr
  m-real 2048 ['] fb-load catch 0= s" A0 load" check
  fb-loaded? s" A0 loaded" check
  snap
  fb-sampler-greedy
  ids P 4 fb-generate-tokens drop
  s" f2-baseline-logits.bin" dump-logits ;

: a1 ( -- )
  ." A1 metadata-only file (valid SmolLM2 metadata, zero tensors)" cr
  s" FB2_SM_ZERO" env-path s" metadata-only" expect-reject ;
: a2 ( -- )
  ." A2 complete layout missing blk.29.attn_v.weight" cr
  s" FB2_SM_MISSING" env-path s" missing-required-tensor" expect-reject ;
: a3 ( -- )
  ." A3 complete layout with blk.17.ffn_gate.weight dims (576,1537)" cr
  s" FB2_SM_WRONGDIM" env-path s" wrong-tensor-dimension" expect-reject ;
: a4 ( -- )
  ." A4 complete layout with blk.8.attn_output.weight format F32" cr
  s" FB2_SM_WRONGFMT" env-path s" unsupported-required-format" expect-reject ;
: a5 ( -- )
  ." A5 complete layout with blk.2.attn_norm.weight rank 2" cr
  s" FB2_SM_WRONGRANK" env-path s" wrong-tensor-rank" expect-reject ;
: a6 ( -- )
  ." A6 structurally complete valid layout must still pass" cr
  s" FB2_SM_VALID" env-path s" valid-complete-layout" expect-accept ;
: a7 ( -- )
  ." A7 the real SmolLM2 model must still pass" cr
  m-real s" real-smollm2" expect-accept ;
: a8 ( -- )
  ." A8 post-rejection generation must be byte-identical to the baseline" cr
  same? s" A8 live GGUF state unchanged" check
  fb-loaded? s" A8 still loaded" check
  fb-reset
  fb-sampler-greedy
  ids P 4 fb-generate-tokens drop
  s" f2-after-logits.bin" dump-logits ;
: a9 ( -- )
  ." A9 a rejected replacement through fb-load preserves the loaded model" cr
  s" FB2_SM_MISSING" env-path 2048 ['] fb-load catch { code }
  code 0<> s" A9 fb-load must fail" check
  ."  code=" code . ."  diag=[" code error$ type ." ]" cr
  same? s" A9 live GGUF state preserved" check
  fb-loaded? s" A9 model still loaded" check
  fb-model-config$ s" smollm2-135m" str= s" A9 config preserved" check
  fb-support-class$ s" supported" str= s" A9 class preserved" check
  fb-model-name$ nip 0> s" A9 name preserved" check
  fb-close ;

a0 a1 a2 a3 a4 a5 a6 a7 a8 a9
." F2_SMOLLM2_010A2_OK" cr
bye
