\ FORTHBrain R002.E — shared-scratch concurrency probe for src/bf16.fs.
\
\ `bf16>f32` in src/bf16.fs converts a bf16 pattern by storing it into the
\ shared cell `bf16-tmp` (`Create bf16-tmp 4 allot`) and reading it back. Under
\ the worker pool several threads execute the same kernel concurrently, so they
\ write and read the same four bytes.
\
\ This probe measures the consequence directly. A minimal kernel converts ONE
\ constant bf16 pattern per row and stores the result; the correct output is that
\ constant in every row. Any mismatch is a conversion that read another thread's
\ value.
\
\   probe.bf16.convert        uses the production `bf16>f32`
\   probe.bf16.convert.local  uses `r002e-bf16>f32` (this experiment's
\                             re-entrant conversion, bit-identical single-threaded)
\
\ Both kernels are memory-safe and honour the pooled chunk contract, so both are
\ registered pool-safe; the only difference is the shared scratch.

require r002e-common.fs

4096 constant PM   1024 constant PK
0 Value pw   0 Value px   0 Value py
Variable n-mismatch

: alloc-buffers ( -- )
  PM PK 2 * * allocate throw to pw
  PK 4 *     allocate throw to px
  PM 4 *     allocate throw to py ;

: probe-convert ( W x y M K -- )
  { W x y M K }
  M 0 ?do
    W i 2 * + w@ bf16>f32
    y i 4 * + sf!
  loop ;

: probe-convert-local ( W x y M K -- )
  { W x y M K }
  M 0 ?do
    W i 2 * + w@ r002e-bf16>f32
    y i 4 * + sf!
  loop ;

' probe-convert        s" probe.bf16.convert"        0 r002e-register-safe
' probe-convert-local  s" probe.bf16.convert.local"  0 r002e-register-safe

: run-one ( xt label-a label-u nw -- )
  { xt la lu nw }
  PM PK * 0 ?do $3F80 pw i 2 * + w! loop      \ every weight is bf16 1.0
  PK 0 ?do 0e px i 4 * + sf! loop
  py PM 4 * 0 fill
  nw 1 = if
    pw px py PM PK xt execute
  else
    nw pool-init
    pw px py PM PK PK 2 * xt pool-gemv-rowbytes
    pool-destroy
  then
  0 n-mismatch !
  PM 0 ?do
    py i 4 * + sf@ 1e0 f<> if 1 n-mismatch +! then
  loop
  ." R002E SCRATCH_PROBE kernel=" la lu type
  ."  nw=" nw . ."  rows=" PM . ."  expected=1.0 mismatches=" n-mismatch @ . cr mark ;

: run-probe ( -- )
  alloc-buffers
  ." R002E SCRATCH_PROBE_BEGIN" cr mark
  ['] probe-convert s" production-bf16>f32" 1  run-one
  ['] probe-convert s" production-bf16>f32" 8  run-one
  ['] probe-convert s" production-bf16>f32" 8  run-one
  ['] probe-convert s" production-bf16>f32" 8  run-one
  ['] probe-convert-local s" r002e-bf16>f32" 1  run-one
  ['] probe-convert-local s" r002e-bf16>f32" 8  run-one
  ['] probe-convert-local s" r002e-bf16>f32" 8  run-one
  ['] probe-convert-local s" r002e-bf16>f32" 8  run-one
  ." R002E SCRATCH_PROBE_END" cr mark ;

run-probe
bye
