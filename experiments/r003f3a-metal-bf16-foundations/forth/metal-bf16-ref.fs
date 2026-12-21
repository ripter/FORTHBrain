\ R003.F.3A — Experimental BF16 Metal reference projection module.
\
\ Scope: explicit, inspectable, non-production reference implementation.
\ No word in this file is loaded or bound by the ordinary CPU or R003.F.2
\ Metal backends.  Production activation requires an explicit call to
\ `bf16ref-activate` (experimental harnesses only).
\
\ Explicit kernel selection:
\   bf16ref-select-seq    ( -- ) straightforward sequential FP32 FMA (approx.)
\   bf16ref-select-tree   ( -- ) CPU fused2 tree order in FP32 (approx.)
\   bf16ref-select-emu64  ( -- ) integer-only exact binary64 tree emulation
\   bf16ref-select ( n -- )   0/1/2 explicit numeric selection
\   bf16ref-kernel$ ( -- a u ) selected name
\
\ Operation contracts:
\   bf16ref-gemv ( W X Y M K -- )
\     W : host pointer, [M,K] row-major BF16 u16 bits (row bytes K*2)
\     X : host pointer, [K] IEEE binary32 bits
\     Y : host pointer, [M] IEEE binary32 bits (output)
\   bf16ref-gemm ( W X Y B M K -- )
\     W : host pointer, [M,K] row-major BF16 u16 bits
\     X : host pointer, [B,K] token-major IEEE binary32
\     Y : host pointer, [B,M] token-major IEEE binary32
\   bf16ref-dispatch ( wbuf woff xbuf xoff ybuf yoff ldy B M K -- )
\     Low-level external-buffer dispatch (supports zero-copy weight buffers and
\     non-contiguous output stride ldy).  Writes Y[b*ldy + m].
\
\ Resource ownership: `bf16ref-gemv`/`bf16ref-gemm` use three internal scratch
\ buffers grown on demand (no persistent weight cache).  `bf16ref-close`
\ releases all Metal pipelines, library, source string, scratch buffers, queue
\ and device.  Caller-owned buffers passed to `bf16ref-dispatch` are untouched.
\ Stack balance: all words are balanced on the data and floating-point stacks;
\ checked explicitly by the qualification harness.
\
\ Exceptions: negative dimensions throw explicit strings; operations with
\ M=0 or B=0 are no-ops; K=0 produces +0.0 outputs (matching the CPU contract).

require ../../../src/batch-ops.fs
require metal.fs

0 Value bf16ref-dev
0 Value bf16ref-queue
0 Value bf16ref-lib
0 Value bf16ref-src-z
0 Value bf16ref-p-seq
0 Value bf16ref-p-tree
0 Value bf16ref-p-emu64

Variable bf16ref-ready 0 bf16ref-ready !
Variable bf16ref-sel 0 bf16ref-sel !

0 Value bf16ref-wbuf  Variable bf16ref-wcap 0 bf16ref-wcap !
0 Value bf16ref-xbuf  Variable bf16ref-xcap 0 bf16ref-xcap !
0 Value bf16ref-ybuf  Variable bf16ref-ycap 0 bf16ref-ycap !

0 Value bf16ref-save-mv
0 Value bf16ref-save-mm
Variable bf16ref-overlaid 0 bf16ref-overlaid !

Create bf16ref-handles 3 cells allot
Create bf16ref-offsets 3 cells allot
Create bf16ref-params 16 allot

: bf16ref-free-buf ( addr cap-var -- )
  { addr capv }
  addr ?dup if fbm-buffer-release then
  0 capv ! ;

: bf16ref-release-runtime ( -- )
  bf16ref-wbuf bf16ref-wcap bf16ref-free-buf 0 to bf16ref-wbuf
  bf16ref-xbuf bf16ref-xcap bf16ref-free-buf 0 to bf16ref-xbuf
  bf16ref-ybuf bf16ref-ycap bf16ref-free-buf 0 to bf16ref-ybuf
  bf16ref-p-emu64 ?dup if fbm-release then 0 to bf16ref-p-emu64
  bf16ref-p-tree  ?dup if fbm-release then 0 to bf16ref-p-tree
  bf16ref-p-seq   ?dup if fbm-release then 0 to bf16ref-p-seq
  bf16ref-lib ?dup if fbm-release then 0 to bf16ref-lib
  bf16ref-src-z ?dup if free drop then 0 to bf16ref-src-z
  bf16ref-queue 0<> if bf16ref-dev bf16ref-queue metal-close then
  0 to bf16ref-queue 0 to bf16ref-dev
  0 bf16ref-ready ! ;

: bf16ref-open-inner ( -- )
  metal-open to bf16ref-queue to bf16ref-dev
  s" experiments/r003f3a-metal-bf16-foundations/metal/bf16-ref-kernels.metal"
  load-shader to bf16ref-src-z
  bf16ref-dev bf16ref-src-z 0 metal-library to bf16ref-lib
  bf16ref-dev bf16ref-lib s" bf16_projection_f32_seq_ref" >z
    dup >r metal-pipeline to bf16ref-p-seq r> free throw
  bf16ref-dev bf16ref-lib s" bf16_projection_f32_tree_ref" >z
    dup >r metal-pipeline to bf16ref-p-tree r> free throw
  bf16ref-dev bf16ref-lib s" bf16_projection_binary64_emu_ref" >z
    dup >r metal-pipeline to bf16ref-p-emu64 r> free throw
  1 bf16ref-ready ! ;

: bf16ref-open ( -- )
  bf16ref-ready @ if exit then
  ['] bf16ref-open-inner catch ?dup if
    >r bf16ref-release-runtime r> throw
  then ;

: bf16ref-ready? ( -- flag ) bf16ref-ready @ 0<> ;

: bf16ref-select-seq ( -- ) 0 bf16ref-sel ! ;
: bf16ref-select-tree ( -- ) 1 bf16ref-sel ! ;
: bf16ref-select-emu64 ( -- ) 2 bf16ref-sel ! ;

: bf16ref-select ( n -- )
  dup 0 = if drop bf16ref-select-seq exit then
  dup 1 = if drop bf16ref-select-tree exit then
  dup 2 = if drop bf16ref-select-emu64 exit then
  drop s" bf16ref: unknown kernel selector" exception throw ;

: bf16ref-selected ( -- n ) bf16ref-sel @ ;

: bf16ref-kernel$ ( -- a u )
  bf16ref-sel @ 0 = if s" seq" exit then
  bf16ref-sel @ 1 = if s" tree" exit then
  bf16ref-sel @ 2 = if s" emu64" exit then
  s" unknown" ;

: bf16ref-pipeline ( -- pipe )
  bf16ref-ready @ 0= if s" bf16ref: call bf16ref-open first" exception throw then
  bf16ref-sel @ 0 = if bf16ref-p-seq exit then
  bf16ref-sel @ 1 = if bf16ref-p-tree exit then
  bf16ref-sel @ 2 = if bf16ref-p-emu64 exit then
  s" bf16ref: invalid selector" exception throw ;

: ?bf16ref-nonneg ( n -- )
  0< if s" bf16ref: negative dimension" exception throw then ;

: bf16ref-check-shape ( B M K -- )
  { Bb Mm Kk }
  Bb ?bf16ref-nonneg Mm ?bf16ref-nonneg Kk ?bf16ref-nonneg
  Bb BATCH-MAX-DIM > Mm BATCH-MAX-DIM > or Kk BATCH-MAX-DIM > or if
    s" bf16ref: dimension exceeds safe ceiling" exception throw
  then ;

: bf16ref-ensure-w ( bytes -- )
  { bytes }
  bytes 1 max bf16ref-wcap @ >
  bf16ref-wbuf 0= or if
    bf16ref-dev bytes 1 max 4096 max metal-buffer to bf16ref-wbuf
    bytes 1 max 4096 max bf16ref-wcap !
  then ;
: bf16ref-ensure-x ( bytes -- )
  { bytes }
  bytes 1 max bf16ref-xcap @ >
  bf16ref-xbuf 0= or if
    bf16ref-dev bytes 1 max 4096 max metal-buffer to bf16ref-xbuf
    bytes 1 max 4096 max bf16ref-xcap !
  then ;
: bf16ref-ensure-y ( bytes -- )
  { bytes }
  bytes 1 max bf16ref-ycap @ >
  bf16ref-ybuf 0= or if
    bf16ref-dev bytes 1 max 4096 max metal-buffer to bf16ref-ybuf
    bytes 1 max 4096 max bf16ref-ycap !
  then ;

\ Low-level dispatch on caller-owned Metal buffers with byte offsets.
\   Data stack: ( wbuf woff xbuf xoff ybuf yoff ldy B M K -- )
\   FP stack:   ( -- )
: bf16ref-dispatch ( wbuf woff xbuf xoff ybuf yoff ldy B M K -- )
  { wbuf woff xbuf xoff ybuf yoff ldy Bb Mm Kk | pipe gx }
  bf16ref-ready @ 0= if s" bf16ref: call bf16ref-open first" exception throw then
  Bb Mm Kk bf16ref-check-shape
  ldy ?bf16ref-nonneg
  Bb 0= Mm 0= or if exit then
  ldy Mm < if s" bf16ref: ldy must be >= rows" exception throw then
  bf16ref-pipeline to pipe
  wbuf bf16ref-handles 0 cells + !
  xbuf bf16ref-handles 1 cells + !
  ybuf bf16ref-handles 2 cells + !
  woff bf16ref-offsets 0 cells + !
  xoff bf16ref-offsets 1 cells + !
  yoff bf16ref-offsets 2 cells + !
  bf16ref-params 16 0 fill
  Bb bf16ref-params l!
  Mm bf16ref-params 4 + l!
  Kk bf16ref-params 8 + l!
  ldy bf16ref-params 12 + l!
  Mm 63 + 64 / 64 * to gx
  bf16ref-queue pipe bf16ref-handles bf16ref-offsets 3
  bf16ref-params 16  gx Bb 1  64 1 1
  metal-dispatch-offsets ;

: bf16ref-gemv ( W X Y M K -- )
  { W X Y Mm Kk | wbytes xbytes ybytes }
  1 Mm Kk bf16ref-check-shape
  Mm 0= if exit then
  Mm Kk * 2 * to wbytes
  Kk 4 * to xbytes
  Mm 4 * to ybytes
  wbytes bf16ref-ensure-w
  xbytes bf16ref-ensure-x
  ybytes bf16ref-ensure-y
  wbytes 0> if W bf16ref-wbuf fbm-buffer-contents wbytes move then
  xbytes 0> if X bf16ref-xbuf fbm-buffer-contents xbytes move then
  bf16ref-wbuf 0 bf16ref-xbuf 0 bf16ref-ybuf 0 Mm 1 Mm Kk
  bf16ref-dispatch
  bf16ref-ybuf fbm-buffer-contents Y ybytes move ;

: bf16ref-gemm ( W X Y B M K -- )
  { W X Y Bb Mm Kk | wbytes xbytes ybytes }
  Bb Mm Kk bf16ref-check-shape
  Bb 0= Mm 0= or if exit then
  Mm Kk * 2 * to wbytes
  Bb Kk * 4 * to xbytes
  Bb Mm * 4 * to ybytes
  wbytes bf16ref-ensure-w
  xbytes bf16ref-ensure-x
  ybytes bf16ref-ensure-y
  wbytes 0> if W bf16ref-wbuf fbm-buffer-contents wbytes move then
  xbytes 0> if X bf16ref-xbuf fbm-buffer-contents xbytes move then
  bf16ref-wbuf 0 bf16ref-xbuf 0 bf16ref-ybuf 0 Mm Bb Mm Kk
  bf16ref-dispatch
  bf16ref-ybuf fbm-buffer-contents Y ybytes move ;

: bf16ref-gemv-op ( W X Y M K -- ) bf16ref-gemv ;
: bf16ref-gemm-op ( W X Y B M K -- ) bf16ref-gemm ;

\ Explicit experimental overlay of the replaceable BF16 operation boundaries.
\ Does not alter CPU/Q8_0 defaults unless called deliberately by a harness.
: bf16ref-activate ( -- )
  bf16ref-ready @ 0= if s" bf16ref: call bf16ref-open first" exception throw then
  bf16ref-overlaid @ if exit then
  action-of op-matvec-bf16 to bf16ref-save-mv
  action-of op-matmul-bf16 to bf16ref-save-mm
  ['] bf16ref-gemv-op is op-matvec-bf16
  ['] bf16ref-gemm-op is op-matmul-bf16
  1 bf16ref-overlaid ! ;

: bf16ref-restore ( -- )
  bf16ref-overlaid @ 0= if exit then
  bf16ref-save-mv is op-matvec-bf16
  bf16ref-save-mm is op-matmul-bf16
  0 bf16ref-overlaid ! ;

: bf16ref-close ( -- )
  bf16ref-restore
  bf16ref-release-runtime ;
