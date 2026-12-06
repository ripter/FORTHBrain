\ FORTHBrain R002.P — parametric kernel comparison harness (common core).
\
\ Reusable driver comparing an experimental BF16/FP16 projection kernel against
\ an incumbent reference on identical deterministic inputs, with byte-identity,
\ oracle, and timing analysis. No production kernel binding is modified: kernels
\ are invoked directly by xt (single-thread) or through the existing pool
\ dispatch entry points (pool-gemv-rowbytes / pool-gemm-dispatch) which accept
\ an arbitrary kernel xt.
\
\ Usage (from the repository root):
\   export PATH="/Users/<user>/local/gforth-1.0.2/bin:$PATH"
\   export FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009"
\   gforth-fast build/r002p/r002p-harness.fs
\
\ Kernel selection environment:
\   FB_R002P_KERNEL_FILE   optional Forth file to `include` before registration
\                          (may define portable kernels or its own libcc binding
\                          and must call r002p-register for each).
\   FB_R002P_REF           incumbent name (default: bf16.fused2 / f16.fused4).
\   FB_R002P_CANDIDATE     candidate name (default: same as REF -> self-check).
\   FB_R002P_GATE          acceptance gate: byte | oracle | none (default byte).
\   FB_MODEL               model path (default Qwen3.5-0.8B). Optional.

require ../../../src/brain.fs
require ../../../src/backends.fs
require ../../../src/model-native.fs
require ../../../src/f16-native.fs
require ../../../src/bf16-native.fs
require ../../../src/gemm-native.fs
require ../../../src/batch-ops.fs

\ ---------------------------------------------------------------------------
\ Machine-readable output
\ ---------------------------------------------------------------------------
: mark ( -- ) outfile-id flush-file drop ;
: r002p-emit ( a u -- ) ." R002P " type cr mark ;

\ ---------------------------------------------------------------------------
\ Kernel registry: fixed-name table of ( xt, name, kind ).
\ kind: 0 = GEMV ( W x y M K -- ), 1 = raw GEMM ( W X Y B M K ldy -- ).
\ ---------------------------------------------------------------------------
$100 constant R002P-MAX-KERNELS
Create r002p-knames R002P-MAX-KERNELS 32 * allot
Create r002p-kxts   R002P-MAX-KERNELS cells allot
Create r002p-kkinds R002P-MAX-KERNELS allot
Variable r002p-nk  0 r002p-nk !

: r002p-register ( xt name-a name-u kind -- )
  { xt na nu kind }
  nu 0= if 2drop exit then
  nu 31 > if 2drop drop drop s" r002p: kernel name too long" exception throw then
  r002p-nk @ R002P-MAX-KERNELS >= if 2drop drop drop s" r002p: registry full" exception throw then
  r002p-nk @ { i }
  xt r002p-kxts i cells + !
  kind r002p-kkinds i + c!
  nu r002p-knames i 32 * + c!              \ counted string: [len][name..]
  na r002p-knames i 32 * + 1+ nu move
  1 r002p-nk +! ;

: r002p-find ( name-a name-u -- xt kind | 0 0 )
  { na nu }
  r002p-nk @ 0 ?do
    r002p-knames i 32 * + { kp }
    kp c@ nu = if
      na nu kp 1+ nu compare 0= if
        r002p-kxts i cells + @  r002p-kkinds i + c@  unloop exit
      then
    then
  loop  0 0 ;

\ Reverse lookup: xt -> counted name string (first match).
: r002p-name$ ( xt -- c-addr u )
  { tx }
  r002p-nk @ 0 ?do
    r002p-kxts i cells + @ tx = if
      r002p-knames i 32 * + { p }
      p c@ { L }
      p 1+ L unloop exit
    then
  loop  s" <unregistered>" ;

\ ---------------------------------------------------------------------------
\ Deterministic input generation (xorshift64 seeded)
\ ---------------------------------------------------------------------------
Variable r002p-rng  0x9E3779B97F4A7C15 r002p-rng !
: r002p-rand ( -- u )
  r002p-rng @ dup 12 lshift xor dup 25 rshift xor dup 27 lshift xor dup r002p-rng ! ;

: r002p-seed ( u -- ) r002p-rng ! ;

\ Fill a u16 row-major matrix W[M,K] with deterministic values in [-1,1).
: fill-w-u16 ( W M K -- )
  { W M K }
  M 0 ?do K 0 ?do
    r002p-rand $FFFF and  W i K 2 * * + j 2 * + w!
  loop loop ;

\ Fill W with values that are finite in BOTH bf16 and f16: exponent fields
\ are forced into the finite range (0x3800 | mantissa for sign=+; top bit
\ set for sign=-). bf16 exponent bits 15-8 = 0x38, f16 exponent bits 14-10
\ = 11100 (28) -> neither all-ones (Inf/NaN) nor all-zeros (denormal/zero).
: fill-w-u16-finite ( W M K -- )
  { W M K }
  M 0 ?do K 0 ?do
    r002p-rand $3FF and $3800 or
    r002p-rand 1 and if $8000 or then
    W i K 2 * * + j 2 * + w!
  loop loop ;

\ Fill an f32 vector x[K] with deterministic values in [-1,1).
: fill-x-f32 ( x K -- )
  { x K }
  K 0 ?do
    r002p-rand $7FFFFF and s>f 8388608e0 f/ 1e0 f-  x i 4 * + sf!
  loop ;

\ Exceptional-value fills (u16 weights, f32 activations).
: fill-w-u16-special ( W n -- )
  { W n }
  n 0 ?do
    i 8 mod case
      0 of $7FC0 endof   \ f16/bf16 NaN bit pattern (quiet)
      1 of $7C00 endof   \ +Inf
      2 of $FC00 endof   \ -Inf
      3 of $0001 endof   \ subnormal
      4 of $8000 endof   \ -0
      5 of $3C00 endof   \ 1.0
      6 of $BC00 endof   \ -1.0
      7 of $3555 endof   \ ~0.333
    endcase
    W i 2 * + w!
  loop ;

: fill-x-f32-special ( x n -- )
  { x n }
  n 0 ?do
    i 8 mod case
      0 of 1e0 0e0 f/ endof      \ +Inf
      1 of -1e0 0e0 f/ endof     \ -Inf
      2 of 0e0 0e0 f/ endof      \ NaN
      3 of 0e0 endof             \ +0
      4 of -0e0 endof            \ -0
      5 of 1e0 endof
      6 of -1e0 endof
      7 of 0.3333333333e0 endof
    endcase
    x i 4 * + sf!
  loop ;

\ ---------------------------------------------------------------------------
\ Byte / numeric comparison
\ ---------------------------------------------------------------------------
: bytes-differ ( a b n -- n )   \ count of differing bytes
  { a b n }
  0 { d }
  n 0 ?do
    a i + c@  b i + c@  xor if d 1+ to d then
  loop
  d ;

\ Max absolute FP32 difference between two vectors. NaN pairs -> nan-count.
FVariable r002p-mx
Variable r002p-nan
Create r002p-f1 4 allot   \ scratch f32
Create r002p-f2 4 allot   \ scratch f32
: f32-maxabsdiff ( a b n -- maxabs nan-count )
  { a b n }
  0e r002p-mx f!
  0 r002p-nan !
  n 0 ?do
    a i 4 * + sf@ r002p-f1 sf!
    b i 4 * + sf@ r002p-f2 sf!
    r002p-f1 sf@ r002p-f1 sf@ f<>   \ f1 is NaN?
    r002p-f2 sf@ r002p-f2 sf@ f<> or if
      1 r002p-nan +!
    else
      r002p-f1 sf@ r002p-f2 sf@ f- fabs  r002p-mx f@ fmax  r002p-mx f!
    then
  loop
  r002p-mx f@ r002p-nan @ ;

\ ---------------------------------------------------------------------------
\ Timing helpers
\ ---------------------------------------------------------------------------
: med3 ( a b c -- n ) 2dup min -rot 2dup max -rot min max min ;
: min3 ( a b c -- n ) min min ;
: max3 ( a b c -- n ) max max ;

\ ---------------------------------------------------------------------------
\ Selection state
\ ---------------------------------------------------------------------------
0 Value r002p-ref-xt
0 Value r002p-cand-xt
Variable r002p-ref-kind 0 r002p-ref-kind !
Variable r002p-cand-kind 0 r002p-cand-kind !
2Variable r002p-ref-name
2Variable r002p-cand-name
Variable r002p-gate 0 r002p-gate !   \ 0=byte 1=oracle 2=none

: r002p-select-ref ( a u -- )
  r002p-find over 0= if
    2drop s" r002p: unknown reference kernel" exception throw
  then
  r002p-ref-kind !
  to r002p-ref-xt
  r002p-ref-xt r002p-name$ r002p-ref-name 2! ;

: r002p-select-cand ( a u -- )
  r002p-find over 0= if
    2drop s" r002p: unknown candidate kernel" exception throw
  then
  r002p-cand-kind !
  to r002p-cand-xt
  r002p-cand-xt r002p-name$ r002p-cand-name 2! ;

\ Resolve gate from FB_R002P_GATE (byte default).
: r002p-gate-init ( -- )
  s" FB_R002P_GATE" getenv dup 0= if 2drop 0 r002p-gate ! exit then
  2dup s" byte"   str= if 2drop 0 r002p-gate ! exit then
  2dup s" oracle" str= if 2drop 1 r002p-gate ! exit then
  2dup s" none"   str= if 2drop 2 r002p-gate ! exit then
  2drop 0 r002p-gate ! ;

\ Report the registry contents.
: r002p-list ( -- )
  r002p-nk @ 0 ?do
    r002p-knames i 32 * + { p }
    ." R002P KERNEL " p 1+ p c@ type
    ."  kind=" r002p-kkinds i + c@ . cr
  loop mark ;
