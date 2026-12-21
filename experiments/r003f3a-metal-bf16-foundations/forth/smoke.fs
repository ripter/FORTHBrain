\ R003.F.3A focused reference-module smoke test (small bounded synthetic data).
require ../../../forthbrain.fs
require ../../../src/bf16-native.fs
require ../../../src/model-native.fs
require ../../../src/f16-native.fs
require ../../../src/gemm-native.fs
require metal-bf16-ref.fs

: must ( flag a u -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

16 constant M
24 constant K
M K * 2 * allocate throw value W
K 4 * allocate throw value X
M 4 * allocate throw value YC
M 4 * allocate throw value YG
M 4 * allocate throw value YT
M 4 * allocate throw value YE

: fill-inputs ( -- )
  M 0 do
    K 0 do
      j 3 mod 2 - 16 * 128 +
      W j K * i + 2 * + w!
    loop
  loop
  K 0 do
    X i 4 * +
    i 5 mod 2 - s>f 0.75e f* i 7 mod 3 - s>f f+ sf!
  loop ;

: zero-out ( addr -- a ) dup M 4 * 0 fill ;

: main ( -- )
  depth fdepth { d0 fd0 }
  fill-inputs
  W X YC M K gemv-bf16-f32-forth-fused2
  bf16ref-open
  bf16ref-ready? s" module not ready" must

  bf16ref-select-seq
  W X YG M K bf16ref-gemv
  bf16ref-kernel$ s" seq" str= s" kernel$ seq" must

  bf16ref-select-tree
  W X YT M K bf16ref-gemv
  bf16ref-kernel$ s" tree" str= s" kernel$ tree" must

  bf16ref-select-emu64
  W X YE M K bf16ref-gemv
  bf16ref-kernel$ s" emu64" str= s" kernel$ emu64" must

  YC M 4 * YE M 4 * compare 0= s" emu64 != CPU fused2" must
  ." SMOKE_CPU=" YC l@ hex. ."  SEQ=" YG l@ hex.
  ."  TREE=" YT l@ hex. ."  EMU64=" YE l@ hex. cr
  ." SMOKE_TREE_EQ_CPU=" YC M 4 * YT M 4 * compare 0= . cr

  bf16ref-close
  fbm-live-buffer-count 0= s" live buffers after close" must
  fbm-live-group-count 0= s" live groups after close" must
  ." DEPTH_DELTA=" depth d0 - 0 .r ."  FDEPTH_DELTA=" fdepth fd0 - 0 .r cr
  depth d0 = fdepth fd0 = and s" stack imbalance" must
  ." SMOKE_PASS live_bufs=0 live_grps=0" cr ;

main bye
