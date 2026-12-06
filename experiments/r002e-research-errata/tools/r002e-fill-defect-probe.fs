\ R002.E evidence probe: quantify the historical harness input-fill defect.
\
\ The historical fill words (r002p-common.fs fill-w-u16 and fill-w-u16-finite)
\ write at  W + i*(K*2) + j*2  where Gforth's inner-loop `i` is the COLUMN index
\ and `j` the ROW index. The intended row-major address is W + j*(K*2) + i*2.
\ Consequences for the archived case matrix:
\   * M > K : only the first ~K*K*2 bytes of the M*K*2 weight buffer are written,
\             so most rows are computed from uninitialized memory.
\   * M < K : the writes run past the end of the weight buffer, because
\             (K-1)*K*2 + (M-1)*2 >= M*K*2 whenever K > M.
\
\ This probe measures the first consequence directly on the archived
\ real-attn-q case (M=4096, K=1024): how much of W is written, and how many
\ output rows of a serial portable GEMV come out exactly zero.
require /Users/<user>/dev/FORTHBrain/experiments/r002e-research-errata/tools/r002e-common.fs

0 Value pw   0 Value px   0 Value py
Variable n-nz   Variable n-zero-rows

: measure ( label-a label-u -- )
  { la lu }
  $12345678 r002p-seed
  pw 4096 1024 fill-w-u16-finite
  0 n-nz !
  4096 1024 * 0 ?do pw i 2 * + w@ 0<> if 1 n-nz +! then loop
  px 1024 fill-x-f32
  py 16384 0 fill
  pw px py 4096 1024 gemv-bf16-f32
  0 n-zero-rows !
  4096 0 ?do py i 4 * + sf@ 0e0 f= if 1 n-zero-rows +! then loop
  ." R002E FILLDEFECT fill=" la lu type
  ."  case=real-attn-q M=4096 K=1024"
  ."  w_elements=" 4096 1024 * .
  ."  nonzero_w_after_fill=" n-nz @ .
  ."  zero_output_rows=" n-zero-rows @ . cr ;

: measure-corrected ( label-a label-u -- )
  { la lu }
  $12345678 r002p-seed
  pw 4096 1024 r002e-fill-w-u16-finite
  0 n-nz !
  4096 1024 * 0 ?do pw i 2 * + w@ 0<> if 1 n-nz +! then loop
  px 1024 fill-x-f32
  py 16384 0 fill
  pw px py 4096 1024 gemv-bf16-f32
  0 n-zero-rows !
  4096 0 ?do py i 4 * + sf@ 0e0 f= if 1 n-zero-rows +! then loop
  ." R002E FILLDEFECT fill=" la lu type
  ."  case=real-attn-q M=4096 K=1024"
  ."  w_elements=" 4096 1024 * .
  ."  nonzero_w_after_fill=" n-nz @ .
  ."  zero_output_rows=" n-zero-rows @ . cr ;

: probe ( -- )
  8388608 allocate throw to pw          \ M*K*2 for M=4096, K=1024
  4096   allocate throw to px
  16384  allocate throw to py
  s" historical-fill-w-u16-finite" measure
  s" corrected-r002e-fill-w-u16-finite" measure-corrected ;

probe bye
