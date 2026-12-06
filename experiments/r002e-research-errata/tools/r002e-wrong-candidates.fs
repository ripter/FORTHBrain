\ FORTHBrain R002.E — corrected deliberately-incorrect demonstration kernels.
\
\ Replacement for
\   experiments/r002p-hardware-research-preparation/tools/r002p-wrong-candidates.fs
\ (historical file preserved byte-for-byte).
\
\ Why the historical demonstration kernels are unsafe:
\   Inside the inner loop Gforth's `i` is the INNER index and `j` the OUTER
\   index. The historical kernels compute `W i rowbytes * + j 2 * +` and
\   `x j 4 * +`, i.e. they treat the inner index as the row and the outer index
\   as the column. For the harness case real-attn-q (M=4096, K=1024) that reads
\   x up to (M-1)*4 = 16,380 bytes from a K*4 = 4,096-byte buffer (out of bounds
\   by 12,285 bytes) and reads W transposed. At nw=1 the W reads stay inside the
\   full matrix, so the run completes with wrong numbers. At nw>1 each worker
\   receives a chunk-sized W pointer (512 rows = 1,048,576 bytes) while the same
\   indexing reaches 2,096,126 bytes, i.e. ~1 MB past the chunk and past the end
\   of the whole allocation for the last worker — the SIGSEGV recorded in R002.B.
\
\ These replacements are memory-safe and re-entrant:
\   * correct indexing (row pointer computed once per row; inner index for
\     elements);
\   * bf16 -> binary32 conversion through the calling thread's data stack
\     (`r002e-bf16>f32`) instead of the shared `bf16-tmp` scratch cell;
\   * the binary32 accumulation scratch is a per-call data-stack cell.
\
\ They remain deliberately incorrect in exactly the documented way, and are
\ registered pool-safe so the corrected harness dispatches them at nw=8 and
\ rejects them for numerical reasons instead of crashing:
\   wrong.bf16.f32acc   accumulates in binary32 (violates the binary64 contract)
\   wrong.bf16.offset   adds +1.0 to every output row
\
\ A correct re-entrant kernel is also provided, to demonstrate that valid
\ multi-worker experimental kernels are still supported:
\   good.bf16.reentrant binary64 accumulation, re-entrant, correctly indexed
\
\ Like the historical demonstration file, this file contains no `require`: it is
\ included by a driver that has already loaded the R002.E core. Re-requiring the
\ core from here would reset the kernel registry and lose the incumbents.

\ Re-entrant binary64 dot over bf16 weights and binary32 activations.
: r002e-dot-bf16-f64 ( x-u16 y-f32 n -- ) ( F: -- r )
  { xa ya n }
  0e0
  n 0 ?do
    xa i 2 * + w@ r002e-bf16>f32
    ya i 4 * + sf@
    f* f+
  loop ;

\ Re-entrant binary32-accumulating dot (deliberate contract violation).
\ The 4-byte scratch lives on this thread's data stack, so concurrent calls do
\ not share it.
: r002e-dot-bf16-f32acc ( x-u16 y-f32 n -- ) ( F: -- r )
  { xa ya n | sa }
  0 sp@ to sa
  0e0 sa sf!
  n 0 ?do
    xa i 2 * + w@ r002e-bf16>f32
    ya i 4 * + sf@
    f* sa sf@ f+ sa sf!
  loop
  sa sf@
  drop ;

: good-gemv-bf16-reentrant ( W x y M K -- )
  { W x y M K }
  K 2 * { rowbytes }
  M 0 ?do
    W i rowbytes * + x K r002e-dot-bf16-f64
    y i 4 * + sf!
  loop ;

: wrong-gemv-bf16-f32acc ( W x y M K -- )
  { W x y M K }
  K 2 * { rowbytes }
  M 0 ?do
    W i rowbytes * + x K r002e-dot-bf16-f32acc
    y i 4 * + sf!
  loop ;

: wrong-gemv-bf16-offset ( W x y M K -- )
  { W x y M K }
  K 2 * { rowbytes }
  M 0 ?do
    W i rowbytes * + x K r002e-dot-bf16-f64
    1e0 f+
    y i 4 * + sf!
  loop ;

' wrong-gemv-bf16-f32acc    s" wrong.bf16.f32acc"    0 r002e-register-safe
' wrong-gemv-bf16-offset    s" wrong.bf16.offset"    0 r002e-register-safe
' good-gemv-bf16-reentrant  s" good.bf16.reentrant"  0 r002e-register-safe
