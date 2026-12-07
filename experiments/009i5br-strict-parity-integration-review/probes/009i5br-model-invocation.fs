\ FORTHBrain 009I.5B.R — independent model-level candidate-invocation probe.
\
\ The archived invocation probe is model-free. This probe closes the remaining
\ gap for the review: it proves that during a REAL production prefill+decode on
\ Qwen3.5-0.8B, with `forthbrain-parallel-r002-strict` selected, the production
\ pool wrappers dispatch the token installed in the pool GEMV slots, and that
\ the token in those slots is the qualified candidate.
\
\ Method (no production code is modified):
\   1. select the strict candidates through the production backend word;
\   2. assert the pool slots hold `r002-{bf16,f16}-f2-pw-ldnp`;
\   3. install a counting/delegating proxy into the pool slots and republish the
\      pooled records so the declared concrete GEMV equals the proxy, then
\      fb-reset so the state signature snapshots this configuration (a clean
\      run, not a replay);
\   4. run production prefill + decode and write the complete logit vector;
\   5. report the invocation flag (idempotent, race-safe) and the invocation
\      count (a lower bound: concurrent `+!` from pool workers can lose
\      updates);
\   6. the caller compares the dumped logits byte-for-byte against the plain
\      candidate capture. Byte identity proves the proxy delegated to the
\      candidate and that the production path was otherwise unchanged.
\
\ Invoke from the repository root:
\   env I5BR_OUT=<dir> gforth experiments/009i5br-strict-parity-integration-review/probes/009i5br-model-invocation.fs

require ../../../forthbrain.fs
require ../../../src/kernel-contract.fs

: check ( flag a u -- ) rot 0= if type cr abort" 009I5BR CHECK FAILED" else 2drop then ;

Variable bf16-calls 0 bf16-calls !
Variable f16-calls  0 f16-calls  !
Variable bf16-seen  0 bf16-seen  !
Variable f16-seen   0 f16-seen   !

Create prompt-ids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 ,
                   198 , 248068 , 271 , 248069 , 271 ,

8 fb-set-workers
fb-use-native
8 fb-set-batch-size
s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 320 fb-open
fb-worker-count 8 = s" worker count" check

8 forthbrain-parallel-r002-strict

\ The candidate tokens exist only after the apple backend has been loaded and
\ the strict selection word has run, so the delegating proxies are defined here.
: count-bf16 ( W x y M K -- )
  1 bf16-seen !  1 bf16-calls +!
  ['] r002-bf16-f2-pw-ldnp execute ;
: count-f16 ( W x y M K -- )
  1 f16-seen !  1 f16-calls +!
  ['] r002-f16-f2-pw-ldnp execute ;
pool-bf16-kernel @ ' r002-bf16-f2-pw-ldnp = s" bf16 pool slot holds the candidate" check
pool-f16-kernel  @ ' r002-f16-f2-pw-ldnp  = s" f16 pool slot holds the candidate"  check
kernel-contract-bf16 contract-conc-gemv-xt @ ' r002-bf16-f2-pw-ldnp = s" bf16 declared concrete GEMV is the candidate" check
kernel-contract-f16  contract-conc-gemv-xt @ ' r002-f16-f2-pw-ldnp  = s" f16 declared concrete GEMV is the candidate"  check
." 009I5BR_SLOT_BEFORE_PROXY bf16=" pool-bf16-kernel @ >name name>string type
."  f16=" pool-f16-kernel @ >name name>string type cr

' count-bf16 pool-bf16-kernel !
' count-f16  pool-f16-kernel  !
(r002-strict-publish-pooled)

\ Control observation: an unqualified proxy token is refused by the batch gate.
\ `contract-pair-eligible?` requires the declared concrete GEMV to be qualified
\ at the record tier, so the un-qualified proxy below must be ineligible. This
\ is recorded as evidence that the candidate's own TIER-FUSED2 qualification is
\ load-bearing for batch eligibility.
." 009I5BR_GATE_UNQUALIFIED_PROXY bf16_pair_eligible=" kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16 contract-pair-eligible? .
."  f16_pair_eligible=" kernel-contract-f16 action-of op-matvec-f16 action-of op-matmul-f16 contract-pair-eligible? . cr

\ Qualify the proxies at the record tier (process-local, test only) so the
\ batched production path stays eligible and the invocation is observed in
\ batched mode rather than in the sequential fallback.
kernel-contract-bf16 CONTRACT-GEMV ' count-bf16 TIER-FUSED2 contract-qualify-kernel
kernel-contract-f16  CONTRACT-GEMV ' count-f16  TIER-FUSED2 contract-qualify-kernel
." 009I5BR_GATE_QUALIFIED_PROXY bf16_pair_eligible=" kernel-contract-bf16 action-of op-matvec-bf16 action-of op-matmul-bf16 contract-pair-eligible? .
."  f16_pair_eligible=" kernel-contract-f16 action-of op-matvec-f16 action-of op-matmul-f16 contract-pair-eligible? . cr

fb-reset

fb-sampler-greedy 0 fb-set-stream

prompt-ids 13 0 fb-generate-tokens drop

: sig$ ( -- a u ) q35m-sig-matches? if s" match" else s" mismatch" then ;
." 009I5BR_GATE eff_batch=" fb-last-effective-batch .
."  fb=" fb-last-batch-fallback$ type
."  sig=" sig$ type cr

." 009I5BR_INVOCATION bf16_seen=" bf16-seen @ . ." bf16_calls>=" bf16-calls @ .
."  f16_seen=" f16-seen @ . ." f16_calls>=" f16-calls @ . cr
bf16-seen @ f16-seen @ or s" at least one candidate slot was dispatched during production inference" check

\ Write the complete logit vector. Paths are relative to the repository root
\ (the probe must be invoked from there, like the archived tools).
: write-bin ( addr bytes name-a name-u -- )
  { addr bytes na nu }
  na nu w/o create-file throw >r
  addr bytes r@ write-file throw
  r> close-file throw ;

cgen-logits-buf fb-model-vocab 4 * s" build/tmp/009i5br/captures/i5br-proxy-prefill.bin" write-bin
cgen-logits-buf fb-model-vocab 4 * s" build/tmp/009i5br/captures/i5br-proxy-decode.bin"  write-bin

fb-close
." 009I5BR_MODEL_INVOCATION_OK" cr bye
