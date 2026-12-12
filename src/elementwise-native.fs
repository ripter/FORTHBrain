s" rms-norm-f32-forth-neon" find-name 0= [IF]
\ FORTHBrain 009I.6 — Forth-authored ARM64 NEON elementwise & normalization module.
\
\ Loads the Forth-authored ARM64 NEON kernels (`libforth_elementwise.dylib`)
\ on the main thread, provides bounds-guarded serial wrappers and disjoint-slice
\ worker-pool wrappers, and preserves 100% bit-identity to `src/nn-ops.fs`.
\
\ Loading this file does not touch any active DEFER operation; backend selection
\ is performed explicitly via `backends/apple-arm64/backend.fs`.

require arm64/bind-elementwise.fs

\ Prewarm all four libcc bindings on the main thread (n=0 safe no-ops).
0 0 0 0 1e-5 rms-norm-f32-forth-neon-raw
0 0 0 0      silu-mul-f32-forth-neon-raw
0 0 0 0      sigmoid-mul-f32-forth-neon-raw
0 0 0 0      vec-add-f32-forth-neon-raw

\ Native RMSNorm (single-threaded: preserves exact left-to-right Pass 1 sum).
\   Data stack:   ( x w y n -- )
\   FP stack:     ( eps -- )
\   Return stack: no net change
\   Ownership:    read-only x and w (unless aliased to y); writes y[0..n-1]; zero heap.
\   Exceptions:   none; n <= 0 consumes eps and returns without touching buffers.
: rms-norm-f32-forth-neon ( x w y n -- ) ( F: eps -- )
  dup 0<= if 2drop 2drop fdrop exit then
  rms-norm-f32-forth-neon-raw ;

\ Native SiLU-gated multiplication: dst[i] = (gate[i] / (1 + exp(-gate[i]))) * up[i].
\   Data stack:   ( gate up dst n -- )
\   FP stack:     ( -- )
\   Return stack: no net change
\   Ownership:    reads gate[0..n-1], up[0..n-1]; writes dst[0..n-1]; safe in-place.
\   Exceptions:   none; n <= 0 is a no-op.
: silu-mul-f32-forth-neon ( gate up dst n -- )
  dup 0<= if 2drop 2drop exit then
  silu-mul-f32-forth-neon-raw ;

\ Native Sigmoid-gated multiplication: dst[i] = x[i] * (1 / (1 + exp(-gate[i]))).
\   Data stack:   ( x gate dst n -- )
\   FP stack:     ( -- )
\   Return stack: no net change
\   Ownership:    reads x[0..n-1], gate[0..n-1]; writes dst[0..n-1]; safe in-place.
\   Exceptions:   none; n <= 0 is a no-op.
: sigmoid-mul-f32-forth-neon ( x gate dst n -- )
  dup 0<= if 2drop 2drop exit then
  sigmoid-mul-f32-forth-neon-raw ;

\ Native FP32 vector addition (binary64 intermediate): dst[i] = (float)((double)a[i] + (double)b[i]).
\   Data stack:   ( a b dst n -- )
\   FP stack:     ( -- )
\   Return stack: no net change
\   Ownership:    reads a[0..n-1], b[0..n-1]; writes dst[0..n-1]; safe in-place.
\   Exceptions:   none; n <= 0 is a no-op.
: vec-add-f32-forth-neon ( a b dst n -- )
  dup 0<= if 2drop 2drop exit then
  vec-add-f32-forth-neon-raw ;

[THEN]

s" pool-silu-mul" find-name 0= s" pool-run-slices" find-name 0<> and [IF]
\ Worker-pool elementwise wrappers. Each worker computes a disjoint index slice
\ [i0, i0+cnt) via `partition-uniform`, preserving bit-for-bit parity with
\ serial execution. Partial-overlap aliasing (src != dst with overlapping byte
\ ranges) falls back to serial execution to prevent cross-slice data races.

\ Return true iff src != dst and byte ranges [src, src+nbytes) and [dst, dst+nbytes) overlap.
\   Data stack: ( src dst nbytes -- flag )
: elem-partial-overlap? ( src dst nbytes -- flag )
  { src dst nb }
  nb 0<= if false exit then
  src dst = if false exit then
  src nb + dst u>  dst nb + src u>  and ;

Variable elem-j-a
Variable elem-j-b
Variable elem-j-dst
Variable elem-j-n

\ Minimum element count where pool dispatch amortizes barrier overhead (~0.85 us).
\ Validated against serial vs pooled operation benchmarks.
2048 constant ELEM-EXP-POOL-MIN
16384 constant ELEM-ADD-POOL-MIN

: elem-silu-slice ( tid -- )
  { tid }
  tid pool-nw @ elem-j-n @ partition-uniform { i0 cnt }
  cnt 0 <= if exit then
  i0 4 * { off }
  elem-j-a @ off +  elem-j-b @ off +  elem-j-dst @ off +  cnt
  silu-mul-f32-forth-neon-raw ;

\ Pooled native SiLU-gated multiplication.
\   Data stack:   ( gate up dst n -- )
\   FP stack:     ( -- )
\   Return stack: no net change
\   Ownership:    disjoint slice writes to dst; falls back to serial if pool inactive,
\                 n < ELEM-EXP-POOL-MIN, or partial overlap detected.
\   Exceptions:   pool-release guaranteed via catch before rethrowing.
: pool-silu-mul ( gate up dst n -- )
  dup 0<= if 2drop 2drop exit then
  pool-active @ 0= if silu-mul-f32-forth-neon-raw exit then
  dup ELEM-EXP-POOL-MIN < if silu-mul-f32-forth-neon-raw exit then
  { gate up dst n }
  n 4 * { nb }
  gate dst nb elem-partial-overlap? up dst nb elem-partial-overlap? or if
    gate up dst n silu-mul-f32-forth-neon-raw exit
  then
  pool-acquire
  gate elem-j-a !
  up   elem-j-b !
  dst  elem-j-dst !
  n    elem-j-n !
  ['] elem-silu-slice ['] (pool-run-slices-acquired) catch ?dup if
    >r pool-release r> throw
  then
  pool-release ;

: elem-sigmoid-slice ( tid -- )
  { tid }
  tid pool-nw @ elem-j-n @ partition-uniform { i0 cnt }
  cnt 0 <= if exit then
  i0 4 * { off }
  elem-j-a @ off +  elem-j-b @ off +  elem-j-dst @ off +  cnt
  sigmoid-mul-f32-forth-neon-raw ;

\ Pooled native Sigmoid-gated multiplication.
\   Data stack:   ( x gate dst n -- )
\   FP stack:     ( -- )
\   Return stack: no net change
\   Ownership:    disjoint slice writes to dst; falls back to serial if pool inactive,
\                 n < ELEM-EXP-POOL-MIN, or partial overlap detected.
\   Exceptions:   pool-release guaranteed via catch before rethrowing.
: pool-sigmoid-mul ( x gate dst n -- )
  dup 0<= if 2drop 2drop exit then
  pool-active @ 0= if sigmoid-mul-f32-forth-neon-raw exit then
  dup ELEM-EXP-POOL-MIN < if sigmoid-mul-f32-forth-neon-raw exit then
  { xp gp dst n }
  n 4 * { nb }
  xp dst nb elem-partial-overlap? gp dst nb elem-partial-overlap? or if
    xp gp dst n sigmoid-mul-f32-forth-neon-raw exit
  then
  pool-acquire
  xp  elem-j-a !
  gp  elem-j-b !
  dst elem-j-dst !
  n   elem-j-n !
  ['] elem-sigmoid-slice ['] (pool-run-slices-acquired) catch ?dup if
    >r pool-release r> throw
  then
  pool-release ;

: elem-vecadd-slice ( tid -- )
  { tid }
  tid pool-nw @ elem-j-n @ partition-uniform { i0 cnt }
  cnt 0 <= if exit then
  i0 4 * { off }
  elem-j-a @ off +  elem-j-b @ off +  elem-j-dst @ off +  cnt
  vec-add-f32-forth-neon-raw ;

\ Pooled native vector addition (large contiguous buffers only).
\   Data stack:   ( a b dst n -- )
\   FP stack:     ( -- )
\   Return stack: no net change
\   Ownership:    disjoint slice writes to dst; falls back to serial if pool inactive,
\                 n < ELEM-ADD-POOL-MIN, or partial overlap detected.
\   Exceptions:   pool-release guaranteed via catch before rethrowing.
: pool-vec-add ( a b dst n -- )
  dup 0<= if 2drop 2drop exit then
  pool-active @ 0= if vec-add-f32-forth-neon-raw exit then
  dup ELEM-ADD-POOL-MIN < if vec-add-f32-forth-neon-raw exit then
  { ap bp dst n }
  n 4 * { nb }
  ap dst nb elem-partial-overlap? bp dst nb elem-partial-overlap? or if
    ap bp dst n vec-add-f32-forth-neon-raw exit
  then
  pool-acquire
  ap  elem-j-a !
  bp  elem-j-b !
  dst elem-j-dst !
  n   elem-j-n !
  ['] elem-vecadd-slice ['] (pool-run-slices-acquired) catch ?dup if
    >r pool-release r> throw
  then
  pool-release ;

[THEN]
