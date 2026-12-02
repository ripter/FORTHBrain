\ Experiment 009H.1 — selectable RMSNorm rounding variant driver.
require ../src/nn-ops.fs
1024 constant N
Create x N 4 * allot
Create w N 4 * allot
Create y1 N 4 * allot
Create y2 N 4 * allot
: fill ( -- )
  N 0 do
    i s>f 0.001e f* 0.5e f- x i 4 * + sf!
    i 7 * 97 mod s>f 0.01e f* 0.2e f- w i 4 * + sf!
  loop ;
: maxdiff ( a b n -- ) ( F: -- d )
  { a b n } 0e n 0 do a i 4 * + sf@ b i 4 * + sf@ f- fabs fmax loop ;
: byte-diffs ( a b n -- n )
  { a b n } 0 n 0 do a i + c@ b i + c@ <> if 1+ then loop ;
: .flag ( f -- ) if 1 else 0 then . ;
fill
x w y1 N 1e-6 rms-norm-f32
x w y2 N 1e-6 rms-norm-f32-ggml
." RMS_MAXDIFF=" y1 y2 N maxdiff f. cr
." RMS_BYTE_DIFFS=" y1 y2 N 4 * byte-diffs . cr
' rms-norm-f32-ggml is op-rmsnorm
." RMS_GGML_SELECTED=" action-of op-rmsnorm ' rms-norm-f32-ggml = .flag cr
' rms-norm-f32 is op-rmsnorm
." RMS_PORTABLE_RESTORED=" action-of op-rmsnorm ' rms-norm-f32 = .flag cr
." FINAL_DEPTH=" depth . cr
bye
