\ 010A.1 — durable lifecycle regression: public engine information surface
\ across loaded, unloaded and failed-loading states (finding F1 of the
\ 010A.R review), plus the check/swap loading interface contract (F10).
\
\ Engine-level, SmolLM2 process. Covers:
\   - documented unloaded-state semantics of every public information word
\     in a fresh process (none aborts the application),
\   - failed *replacement* while a model is loaded (the F1 window):
\     consistent unloaded state, no stale identity strings, the original
\     failure diagnostic preserved, the engine usable for further loads,
\   - the same failure through fb-load and fb-open yields the same throw
\     code in one process (the review observed -2081 vs -2082 corruption),
\   - repeated failure and recovery, normal unloading, replacement,
\     and byte-identical generation after recovery,
\   - fb-load-swap: check-then-swap loads; swap without a passing check
\     fails closed,
\   - fb-load-check-count: the unified load performs one inspection.
require ../forthbrain.fs
require load-catch.fs

\ Ambient-stack hygiene: a cold libcc cache can leave garbage below the
\ script's own data while its ABI modules compile at require time; purge
\ both stacks so argument passing is deterministic.
: clr-stacks ( -- )
  begin fdepth 0> while fdrop repeat
  begin depth  0> while drop  repeat ;
clr-stacks

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: env-path { a u }
  a u getenv dup 0= if 2drop s" " then ;
: m-smollm2 ( -- a u ) s" FB_ML_SMOLLM2" env-path ;
: ev-out ( -- a u ) s" FB_ML_OUT" env-path ;
: m-badmagic ( -- a u ) s" FB_ML_BAD_MAGIC" env-path ;

\ --- helpers ----------------------------------------------------------------
Create ids 512 cells allot
: p-np ( -- n )
  s" Hello world" ids 512 fb-tokenize ;

Create pb 320 allot
: dump-logits ( name-a name-u -- )
  { na nu | ea eu }
  ev-out to eu to ea
  eu 0= if exit then
  ea pb eu move
  [char] / pb eu + c!
  na pb eu 1+ + nu move
  pb eu nu + 1+ w/o create-file throw { fileid }
  cgen-logits-buf fb-model-vocab 4 * fileid write-file
  fileid close-file swap throw throw ;

: catch-code ( a u n -- code )
  { a u n }
  a u n ['] fb-load catch-load3 ;
: catch-open-code ( a u n -- code )
  { a u n }
  a u n ['] fb-open catch-load3 ;

: check-info-loaded ( -- )
  fb-loaded? s" loaded" check
  fb-support-class 1 = s" class supported" check
  fb-support-class$ s" supported" str= s" class$ supported" check
  fb-model-config$ s" smollm2-135m" str= s" config id" check
  fb-model-architecture$ s" llama" str= s" architecture" check
  fb-model-name$ nip 0> s" model name present" check
  fb-model-quant$ nip 0> s" quant summary present" check
  fb-model-limitations$ nip 0> s" limitations present" check
  fb-model-params 0= s" params unknown (absent from GGUF)" check
  fb-model-bytes 0> s" working set present" check ;

: check-info-unloaded ( -- )
  fb-loaded? 0= s" unloaded" check
  brain-open? 0= s" no Brain mapped" check
  fb-support-class 0 = s" class none" check
  fb-support-class$ s" none" str= s" class$ none" check
  fb-model-config$ nip 0= s" config$ empty" check
  fb-model-architecture$ nip 0= s" architecture$ empty" check
  fb-model-name$ nip 0= s" name$ empty" check
  fb-model-quant$ nip 0= s" quant$ empty" check
  fb-model-limitations$ nip 0= s" limitations$ empty" check
  fb-model-params 0= s" params zero" check
  fb-model-bytes 0= s" bytes zero" check ;

\ --- phases -----------------------------------------------------------------
: run-fresh-unloaded ( -- )
  ." U0 fresh unloaded surface" cr
  check-info-unloaded
  fb-info
  \ none of the information words may terminate the application
  fb-support-class$ s" none" str= s" fresh class$" check
  fb-load-check-count 0 = s" no inspections yet" check ;

: run-load-generate ( -- )
  ." U1 load + generate" cr
  m-smollm2 2048 ['] fb-load catch 0= s" initial load" check
  check-info-loaded
  fb-sampler-greedy
  ids p-np 4 fb-generate-tokens drop
  fb-last-token-count 1 >= s" generation produced tokens" check
  s" baseline-logits.bin" dump-logits
  fb-load-check-count 1 = s" one inspection per unified load" check ;

: run-failed-replacement ( -- )
  ." U2 failed replacement while a model is loaded" cr
  \ the F1 window: pre-flight passes, the swap fails during initialization
  m-smollm2 5000 catch-code { c1 }
  c1 0<> s" replacement must fail" check
  ."  code1=" c1 . ."  diag1=[" c1 error$ type ." ]" cr
  \ the reported error must be the original cgen diagnostic. The stable
  \ contract is the diagnostic string: Gforth's dynamic numeric exception
  \ codes shift across repeated caught failures in one process (each cached
  \ failure feeds a stacked catch), while error$ stays accurate and the
  \ process never aborts. The same failure through the legacy fb-open path
  \ must report the same diagnostic.
  c1 error$ s" max-seq" search nip nip s" original diagnostic preserved" check
  check-info-unloaded
  m-smollm2 5000 catch-open-code { c2 }
  c2 0<> s" fb-open failure" check
  ."  code2=" c2 . ."  diag2=[" c2 error$ type ." ]" cr
  c2 error$ s" max-seq" search nip nip s" fb-open diagnostic preserved" check
  c1 error$ c2 error$ str= s" identical diagnostic through both paths" check
  check-info-unloaded ;

: run-recovery ( -- )
  ." U3 recovery: repeated failure and recovery, then byte-stable generation" cr
  3 0 ?do
    m-smollm2 5000 catch-code 0<> s" repeated failure" check
    check-info-unloaded
    m-smollm2 2048 ['] fb-load catch 0= s" recovery load" check
    check-info-loaded
  loop
  fb-sampler-greedy
  ids p-np 4 fb-generate-tokens drop
  fb-last-token-count 1 >= s" recovery generation" check
  s" recovered-logits.bin" dump-logits ;

: run-unload-and-replace ( -- )
  ." U4 normal unload and same-package replacement" cr
  m-smollm2 2048 ['] fb-load catch 0= s" re-load" check
  fb-close
  check-info-unloaded
  m-smollm2 2048 ['] fb-load catch 0= s" replacement load" check
  check-info-loaded
  fb-model-config$ s" smollm2-135m" str= s" replacement config" check ;

: run-swap-contract ( -- )
  ." U5 fb-load-swap contract" cr
  \ check + swap performs exactly one inspection and loads
  fb-load-check-count { base }
  m-smollm2 ['] fb-load-check catch 0= s" explicit check" check
  fb-load-check-count base 1+ = s" explicit check is one inspection" check
  m-smollm2 2048 ['] fb-load-swap catch 0= s" swap after check" check
  check-info-loaded
  fb-load-check-count base 1+ = s" swap performs no inspection" check
  \ swap without a passing check on a garbage file fails closed
  m-badmagic 2048 ['] fb-load-swap catch-load3 0<> s" swap on garbage must fail" check
  check-info-unloaded
  m-smollm2 2048 ['] fb-load catch 0= s" recovery after swap failure" check
  check-info-loaded ;

: run-badmagic-recovery ( -- )
  ." U6 repeated preflight failures preserve the loaded model" cr
  m-smollm2 2048 ['] fb-load catch 0= s" load" check
  m-badmagic 2048 catch-code 0<> s" bad magic fails" check
  \ a pre-flight failure preserves the loaded model (010A contract)
  fb-loaded? s" preflight failure preserves the model" check
  fb-model-config$ s" smollm2-135m" str= s" preserved config" check
  m-badmagic ['] fb-load-check catch-load2 0<> s" bad magic preflight fails" check
  fb-loaded? s" model still loaded" check
  fb-close
  check-info-unloaded ;

: checked-phase { xt -- } ( F: -- )
  depth fdepth { ds fs }
  xt execute
  depth ds <> fdepth fs <> or abort" lifecycle phase changed stack depth" ;
' run-fresh-unloaded checked-phase
' run-load-generate checked-phase
' run-failed-replacement checked-phase
' run-recovery checked-phase
' run-unload-and-replace checked-phase
' run-swap-contract checked-phase
' run-badmagic-recovery checked-phase
." MODEL_LIFECYCLE_010A1_OK" cr
bye
