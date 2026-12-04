\ FORTHBrain R001.M — recurrent SiLU buffer-contract regression.
\
\ R001.R found that the recurrent gated-normalisation call site passed
\ `up == dst` to the shared `op-silu-mul` boundary.  The built-in implementations
\ happen to be safe for that alias, but the pre-existing replacement contract never
\ required it.  This test installs replacements that reject aliased buffers and
\ executes real 0.8B model steps in both default portable and opt-in
\ reference-compatible modes.
\
\ It also checks that the replacement preserves the default bit output, that
\ changing the operation invalidates live state, and that restoring portable
\ arithmetic reproduces the original default output.

require ../src/qwen35-model.fs

: env-req ( ca u -- ca2 u2 )
  getenv dup 0= if s" missing env" exception throw then ;

Variable fails 0 fails !
Variable strict-calls 0 strict-calls !
Variable step-exc 0 step-exc !

: check ( flag ca u -- )
  rot if 2drop else ." FAIL: " type cr 1 fails +! then ;

: buf= ( a b n -- flag )
  0 ?do over i + c@ over i + c@ <> if 2drop false unloop exit then loop
  2drop true ;

: ?disjoint ( gate up dst -- )
  { g u d }
  g u = if s" strict-silu: gate == up" exception throw then
  g d = if s" strict-silu: gate == dst" exception throw then
  u d = if s" strict-silu: up == dst" exception throw then ;

: strict-silu-portable ( gate up dst n -- )
  { g u d n }
  g u d ?disjoint
  1 strict-calls +!
  g u d n silu-mul-f32 ;

: strict-silu-ggml ( gate up dst n -- )
  { g u d n }
  g u d ?disjoint
  1 strict-calls +!
  g u d n silu-mul-f32-ggml ;

: try-step ( -- )
  760 0 ['] q35m-step catch step-exc ! ;

: main ( -- )
  s" FB_SMALL_MODEL" env-req brain-open
  q35m-init
  8 q35m-alloc

  q35-d-model @ 4 * allocate throw { h-def }
  q35-d-model @ 4 * allocate throw { h-port }
  q35-d-model @ 4 * allocate throw { h-ref }
  q35-d-model @ 4 * allocate throw { h-ref-strict }

  \ Default portable baseline.
  q35m-reset
  try-step
  step-exc @ 0= s" default portable step completed" check
  q35m-hidden drop h-def q35-d-model @ 4 * move
  q35m-valid? s" default portable state valid" check

  \ A replacement that requires disjoint buffers must be accepted by the
  \ recurrent gate call site.  The strict wrapper delegates to the same built-in,
  \ so the default output must remain bit-identical.
  0 strict-calls !
  ['] strict-silu-portable is op-silu-mul
  q35m-valid? 0= s" op-silu-mul replacement invalidates state" check
  q35m-reset
  try-step
  step-exc @ 0= s" portable step with strict replacement completed" check
  strict-calls @ 0> s" portable strict replacement was called" check
  q35m-hidden drop h-port q35-d-model @ 4 * move
  q35m-valid? s" portable strict state valid" check
  h-def h-port q35-d-model @ 4 * buf= s" portable strict output bit-identical to default" check

  \ The same call site must remain safe under the opt-in reference profile.
  q35m-use-reference-compatible
  q35m-reset
  try-step
  step-exc @ 0= s" reference-compatible baseline step completed" check
  q35m-hidden drop h-ref q35-d-model @ 4 * move
  q35m-valid? s" reference-compatible state valid" check

  0 strict-calls !
  ['] strict-silu-ggml is op-silu-mul
  q35m-valid? 0= s" reference op-silu-mul replacement invalidates state" check
  q35m-reset
  try-step
  step-exc @ 0= s" reference step with strict replacement completed" check
  strict-calls @ 0> s" reference strict replacement was called" check
  q35m-hidden drop h-ref-strict q35-d-model @ 4 * move
  q35m-valid? s" reference strict state valid" check
  h-ref h-ref-strict q35-d-model @ 4 * buf=
    s" reference strict output bit-identical to reference baseline" check

  \ Restore the ordinary defaults and confirm the original output returns.
  q35m-use-portable
  bf16-act-preserve
  q35m-reset
  try-step
  step-exc @ 0= s" restored portable step completed" check
  q35m-hidden drop h-port q35-d-model @ 4 * move
  h-def h-port q35-d-model @ 4 * buf= s" restored portable bit-identical to default" check

  h-ref-strict free throw h-ref free throw h-port free throw h-def free throw
  q35m-free brain-close
  ." R001M_STRICT_CALLS=" strict-calls @ . cr
  ." R001M_SILU_BUFFER_FAILS=" fails @ . cr
  fails @ 0<> if 1 (bye) then ;

main bye
