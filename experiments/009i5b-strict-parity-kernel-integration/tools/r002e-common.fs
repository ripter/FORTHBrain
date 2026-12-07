\ FORTHBrain R002.E — corrected kernel-comparison harness core.
\
\ This is a CORRECTED COPY of
\   experiments/r002p-hardware-research-preparation/tools/r002p-common.fs
\ (historical file preserved byte-for-byte; see REPORT.md).
\
\ Corrections relative to the historical core:
\
\   1. Pool-safety registry. Every registered kernel carries a pool-safety flag.
\      The historical three-argument registration word `r002p-register` now
\      registers a kernel as NOT pool-safe (fail-closed). A kernel that is safe
\      for worker-pool dispatch must be registered with `r002e-register-safe`.
\      Rationale: R002.V/R002.B showed that dispatching a kernel that does not
\      honour the pooled chunk contract through `pool-gemv-rowbytes` faults the
\      process (SIGSEGV). The harness must reject such configurations before
\      dispatch instead of crashing.
\
\   2. Bandwidth units. The historical core and harness reported
\      `bytes / median_us * 1000` under the label "GB/s", which is 10^6 times
\      the decimal GB/s value. `r002e-gbs` and `r002e-gibs` compute decimal GB/s
\      and binary GiB/s correctly, and `r002e-emit-bw` always echoes the raw
\      (bytes, microseconds) pair so any derived value can be audited.
\
\   3. Re-entrant bf16 conversion. `r002e-bf16>f32` converts a bf16 pattern to
\      binary32 using the calling thread's own data stack instead of the shared
\      `bf16-tmp` scratch cell in src/bf16.fs. It is bit-identical to the
\      production word (verified in evidence/conversion-equivalence.log) and is
\      safe under concurrent execution, which the production word is not.
\
\ All other words keep the historical names and behaviour so that historical
\ kernel files (including the R002.P demonstration file) load unchanged.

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
\ Kernel registry: fixed-name table of ( xt, name, kind, pool-safe ).
\ kind: 0 = GEMV ( W x y M K -- ), 1 = raw GEMM ( W X Y B M K ldy -- ).
\ pool-safe: 0 = must not be dispatched through the worker pool,
\            1 = implements the pooled chunk contract and is re-entrant.
\ ---------------------------------------------------------------------------
$100 constant R002P-MAX-KERNELS
Create r002p-knames R002P-MAX-KERNELS 32 * allot
Create r002p-kxts   R002P-MAX-KERNELS cells allot
Create r002p-kkinds R002P-MAX-KERNELS allot
Create r002e-kpool  R002P-MAX-KERNELS allot
Variable r002p-nk  0 r002p-nk !

: r002e-register-flag ( xt name-a name-u kind pool-safe -- )
  { xt na nu kind psafe }
  nu 0= if 2drop drop drop drop exit then
  nu 31 > if 2drop drop drop drop s" r002p: kernel name too long" exception throw then
  r002p-nk @ R002P-MAX-KERNELS >= if 2drop drop drop drop s" r002p: registry full" exception throw then
  r002p-nk @ { i }
  xt r002p-kxts i cells + !
  kind r002p-kkinds i + c!
  psafe r002e-kpool i + c!
  nu r002p-knames i 32 * + c!              \ counted string: [len][name..]
  na r002p-knames i 32 * + 1+ nu move
  1 r002p-nk +! ;

\ Historical registration word: unchanged stack effect, now fail-closed.
: r002p-register ( xt name-a name-u kind -- )
  0 r002e-register-flag ;

\ Explicit opt-in for kernels that may be dispatched through the worker pool.
: r002e-register-safe ( xt name-a name-u kind -- )
  1 r002e-register-flag ;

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

\ Pool-safety query by name. Unknown names are reported unsafe.
: r002e-pool-safe? ( name-a name-u -- flag )
  { na nu }
  r002p-nk @ 0 ?do
    r002p-knames i 32 * + { kp }
    kp c@ nu = if
      na nu kp 1+ nu compare 0= if
        r002e-kpool i + c@ unloop exit
      then
    then
  loop  0 ;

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
\
\ DEFECT (R002.E): the three historical weight-fill words below write at
\   W + i*(K*2) + j*2
\ where Gforth's inner-loop `i` is the COLUMN index and `j` the ROW index. The
\ intended row-major address is W + j*(K*2) + i*2. Consequences, measured in
\ evidence/fill-defect-probe.log:
\   * M > K: only ~K*K*2 of the M*K*2 bytes are written (25.07% of the
\     real-attn-q case), so most rows are computed from uninitialized memory;
\     3,069 of 4,096 output rows of a serial portable GEMV come out exactly 0.
\   * M < K: the writes run past the end of the weight buffer, because
\     (K-1)*K*2 + (M-1)*2 >= M*K*2 whenever K > M (the tail-M128 case).
\   * fill-w-u16-special takes an ELEMENT count, but the historical harness
\     called it with a BYTE count, doubling the writes.
\ The historical words are retained unchanged ONLY so that the defect can be
\ reproduced and measured. R002.E tooling uses the corrected r002e-fill-* words
\ defined after them.
\ ---------------------------------------------------------------------------
Variable r002p-rng  0x9E3779B97F4A7C15 r002p-rng !
: r002p-rand ( -- u )
  r002p-rng @ dup 12 lshift xor dup 25 rshift xor dup 27 lshift xor dup r002p-rng ! ;

: r002p-seed ( u -- ) r002p-rng ! ;

\ --- historical (DEFECTIVE) words, retained for reproduction only -------------
: fill-w-u16 ( W M K -- )
  { W M K }
  M 0 ?do K 0 ?do
    r002p-rand $FFFF and  W i K 2 * * + j 2 * + w!
  loop loop ;

: fill-w-u16-finite ( W M K -- )
  { W M K }
  M 0 ?do K 0 ?do
    r002p-rand $3FF and $3800 or
    r002p-rand 1 and if $8000 or then
    W i K 2 * * + j 2 * + w!
  loop loop ;

: fill-w-u16-special ( W n -- )   \ n = element count
  { W n }
  n 0 ?do
    i 8 mod case
      0 of $7FC0 endof
      1 of $7C00 endof
      2 of $FC00 endof
      3 of $0001 endof
      4 of $8000 endof
      5 of $3C00 endof
      6 of $BC00 endof
      7 of $3555 endof
    endcase
    W i 2 * + w!
  loop ;

\ --- corrected (R002.E) weight fills: row-major, full coverage ---------------
\ Inside the inner loop `i` is the column index and `j` the row index, so the
\ row-major address is W + j*(K*2) + i*2.
: r002e-fill-w-u16 ( W M K -- )
  { W M K }
  M 0 ?do K 0 ?do
    r002p-rand $FFFF and  W j K 2 * * + i 2 * + w!
  loop loop ;

: r002e-fill-w-u16-finite ( W M K -- )
  { W M K }
  M 0 ?do K 0 ?do
    r002p-rand $3FF and $3800 or
    r002p-rand 1 and if $8000 or then
    W j K 2 * * + i 2 * + w!
  loop loop ;

: r002e-fill-w-u16-special ( W n -- )   \ n = ELEMENT count (M*K), not bytes
  { W n }
  n 0 ?do
    i 8 mod case
      0 of $7FC0 endof
      1 of $7C00 endof
      2 of $FC00 endof
      3 of $0001 endof
      4 of $8000 endof
      5 of $3C00 endof
      6 of $BC00 endof
      7 of $3555 endof
    endcase
    W i 2 * + w!
  loop ;

\ Activations: single loop, element index `i` — correct as written.
: fill-x-f32 ( x K -- )
  { x K }
  K 0 ?do
    r002p-rand $7FFFFF and s>f 8388608e0 f/ 1e0 f-  x i 4 * + sf!
  loop ;

: fill-x-f32-special ( x n -- )
  { x n }
  n 0 ?do
    i 8 mod case
      0 of 1e0 0e0 f/ endof
      1 of -1e0 0e0 f/ endof
      2 of 0e0 0e0 f/ endof
      3 of 0e0 endof
      4 of -0e0 endof
      5 of 1e0 endof
      6 of -1e0 endof
      7 of 0.3333333333e0 endof
    endcase
    x i 4 * + sf!
  loop ;

\ ---------------------------------------------------------------------------
\ Byte / numeric comparison
\ ---------------------------------------------------------------------------
: bytes-differ ( a b n -- n )
  { a b n }
  0 { d }
  n 0 ?do
    a i + c@  b i + c@  xor if d 1+ to d then
  loop
  d ;

FVariable r002p-mx
Variable r002p-nan
Create r002p-f1 4 allot
Create r002p-f2 4 allot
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
\ Corrected bandwidth conversion (R002.E)
\
\   decimal GB/s = bytes / (microseconds * 1000)
\   binary GiB/s = bytes / (microseconds * 1073.741824)
\
\ Derivation: bytes / (us * 1e-6 s) = bytes/s; divide by 1e9 for GB/s, or by
\ 2^30 = 1073741824 for GiB/s. The historical expression
\ `bytes / us * 1000` yields bytes/ms, i.e. 1e6 times decimal GB/s.
\ ---------------------------------------------------------------------------
: r002e-gbs ( bytes us -- gbs )
  { b u }
  b s>f u s>f 1000e0 f* f/ ;

: r002e-gibs ( bytes us -- gibs )
  { b u }
  b s>f u s>f 1073.741824e0 f* f/ ;

: r002e-emit-bw ( bytes us -- )
  { b u }
  ." R002E UNITS bytes=" b . ." us=" u .
  ." gbs=" b u r002e-gbs f.
  ." gibs=" b u r002e-gibs f. ;

\ Deterministic self-test with known quantities.
: r002e-unit-selftest ( -- )
  ." R002E UNITS_SELFTEST_BEGIN" cr
  1000000000 1000000 r002e-emit-bw cr   \ 1 GB in 1 s        -> gbs=1
  1073741824 1000000 r002e-emit-bw cr   \ 1 GiB in 1 s       -> gibs=1
  2147483648 15625    r002e-emit-bw cr   \ 2 GiB in 15.625 ms -> gibs=128
  3899392    64       r002e-emit-bw cr   \ R002.S raw case     -> gbs=60.928
  8388608    360      r002e-emit-bw cr   \ R002.S raw case     -> gbs=23.3017
  ." R002E UNITS_SELFTEST_END" cr mark ;

\ ---------------------------------------------------------------------------
\ Re-entrant bf16 -> binary32 conversion (R002.E)
\
\ Bit-identical to src/bf16.fs `bf16>f32` (which stores into the shared
\ `bf16-tmp` cell and is therefore not safe under concurrent execution), but
\ uses the calling thread's own data stack.
\ ---------------------------------------------------------------------------
: r002e-bf16>f32 ( u16 -- ) ( F: -- r )
  16 lshift sp@ sf@ drop ;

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

: r002p-gate-init ( -- )
  s" FB_R002P_GATE" getenv dup 0= if 2drop 0 r002p-gate ! exit then
  2dup s" byte"   str= if 2drop 0 r002p-gate ! exit then
  2dup s" oracle" str= if 2drop 1 r002p-gate ! exit then
  2dup s" none"   str= if 2drop 2 r002p-gate ! exit then
  2drop 0 r002p-gate ! ;

\ Report the registry contents, including pool-safety.
: r002p-list ( -- )
  r002p-nk @ 0 ?do
    r002p-knames i 32 * + { p }
    ." R002P KERNEL " p 1+ p c@ type
    ."  kind=" r002p-kkinds i + c@ .
    ."  pool_safe=" r002e-kpool i + c@ . cr
  loop mark ;
