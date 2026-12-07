\ FORTHBrain 009I.5B — custom-operation fallback with the strict candidate
\ selected (B1 under the candidate configuration).
\
\ With the candidates selected, an undeclared custom op-matvec-bf16 must fail
\ the gate and force sequential prefill (fb=custom-op, eff_batch=1), exactly
\ like the incumbent configuration; the candidates must not widen eligibility.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if type cr abort" 009I5B CHECK FAILED" else 2drop then ;

: select-candidate ( -- )
  s" forthbrain-parallel-r002-strict" find-name dup 0= if
    2drop s" strict backend word missing" exception throw
  then
  8 swap name>interpret execute
  fb-reset ;

s" REVIEW_MODEL" getenv 64 fb-open
8 fb-set-workers
fb-use-native
8 fb-set-batch-size
select-candidate
fb-sampler-greedy 0 fb-set-stream

\ an undeclared custom GEMV operation (Q8_0 family, as the archived B1 probe)
Variable custom-calls 0 custom-calls !
: custom-q8 ( W x y M K -- )
  1 custom-calls +!
  drop drop drop drop drop ;
' custom-q8 is op-matvec-q8_0

q35m-ops-batch-compatible? 0= s" gate refuses the undeclared custom op" check
13 q35m-batch-fallback-reason arch-batch-fallback$ s" custom-op" str= s" fallback reason is custom-op" check

Create pids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 , 198 , 248068 , 271 , 248069 , 271 ,
pids 13 0 fb-generate-tokens drop
fb-last-effective-batch 1 = s" prefill fell back to sequential" check
fb-last-batch-fallback ARCH-BATCH-FB-CUSTOM-OP = s" fallback recorded" check
custom-calls @ 0<> s" the custom op actually ran (sequential path)" check

fb-close
." 009I5B_CUSTOM_FALLBACK_OK calls=" custom-calls @ . cr bye