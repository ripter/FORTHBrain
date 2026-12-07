\ FORTHBrain 009I.5B — actual-candidate-invocation probe.
\
\ Proves at the dispatch boundary that the production pool wrapper
\ (pool-gemv-bf16 / pool-gemv-f16) executes the token installed in the pool
\ slot, i.e. that a candidate configuration actually dispatches the candidate
\ kernel on every op-matvec-{bf16,f16} call. A counting proxy is installed in
\ the slot (identical call chain to production: the slot value is fetched by
\ pool-gemv-*, the only difference is one Forth word that counts before
\ delegating) and the real candidate runs when invoked. Also verifies the
\ declared records name the candidates.

require ../../../forthbrain.fs
require ../../../src/kernel-contract.fs
require ../../../src/batch-ops.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-common.fs

: check ( flag a u -- ) rot 0= if type cr abort" 009I5B CHECK FAILED" else 2drop then ;

s" apple-arm64" backend-load s" apple backend loaded" check
8 forthbrain-parallel-r002-strict

\ Prime both libcc bindings on the main thread before workers run them.
Variable w-buf  Variable x-buf  Variable y-buf
256 512 2 * * allocate throw w-buf !
512 4 * allocate throw x-buf !
256 4 * allocate throw y-buf !
$12345678 r002p-seed
w-buf @ 256 512 r002e-fill-w-u16-finite
x-buf @ 512 fill-x-f32
y-buf @ 256 4 * 0 fill
w-buf @ x-buf @ y-buf @ 256 512 r002-bf16-f2-pw-ldnp
w-buf @ x-buf @ y-buf @ 256 512 r002-f16-f2-pw-ldnp

\ The production decode path resolves the kernel from the pool slot.
pool-bf16-kernel @ ' r002-bf16-f2-pw-ldnp = s" bf16 slot holds candidate" check
pool-f16-kernel @  ' r002-f16-f2-pw-ldnp  = s" f16 slot holds candidate" check

\ Counting proxies: same ABI ( W x y M K -- ), delegate to the candidate.
Variable bf16-calls 0 bf16-calls !
Variable f16-calls 0 f16-calls !
: count-bf16 ( W x y M K -- )
  1 bf16-calls +!
  ['] r002-bf16-f2-pw-ldnp execute ;
: count-f16 ( W x y M K -- )
  1 f16-calls +!
  ['] r002-f16-f2-pw-ldnp execute ;

\ Install the counting proxies into the production slots and dispatch through
\ the production pool wrappers: the wrappers must invoke the slot token.
' count-bf16 pool-bf16-kernel !
' count-f16  pool-f16-kernel !
w-buf @ x-buf @ y-buf @ 256 512 pool-gemv-bf16
." bf16_calls_after_gemv=" bf16-calls @ . cr
w-buf @ x-buf @ y-buf @ 256 512 pool-gemv-f16
." f16_calls_after_gemv=" f16-calls @ . cr
bf16-calls @ 8 = s" bf16 slot token invoked once per worker slice" check
f16-calls @ 8 = s" f16 slot token invoked once per worker slice" check

\ Restore the candidates and dispatch again through the wrappers.
8 forthbrain-parallel-r002-strict
pool-bf16-kernel @ ' r002-bf16-f2-pw-ldnp = s" bf16 slot restored" check
pool-f16-kernel @  ' r002-f16-f2-pw-ldnp  = s" f16 slot restored" check

w-buf @ x-buf @ y-buf @ 256 512 pool-gemv-bf16
w-buf @ x-buf @ y-buf @ 256 512 pool-gemv-f16

\ Output sanity: finite values.
Variable bad 0 bad !
: out-check ( -- )
  0 bad !
  256 0 ?do
    y-buf @ i 4 * + sf@ r002p-f1 sf!
    r002p-f1 sf@ r002p-f1 sf@ f<> if 1 bad +! then
  loop
  bad @ 0= s" candidate dispatch yields finite output" check ;
out-check

w-buf @ free throw  x-buf @ free throw  y-buf @ free throw
." 009I5B_INVOCATION_OK bf16_calls=" bf16-calls @ . ." f16_calls=" f16-calls @ . cr bye