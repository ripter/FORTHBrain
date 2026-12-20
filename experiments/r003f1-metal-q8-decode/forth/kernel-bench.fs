\ R003.F.1 Milestone 1 — Real-tensor Q8_0 Metal vs Native CPU microbenchmark.
\ Slices real Q8_0 tensors directly from read-only GGUF mmap via zero-copy
\ MTLBuffer wrapping (no weight duplication).
\
\ Environment:
\   KB_MODEL       path to GGUF model file
\   KB_TAG         27b | 08b
\   KB_REPS        timed reps per (tensor, B, kernel, tx) (default 11)
\   KB_WARMUP      warmup reps (default 3)
\   KB_TG_LIST     space-separated threadgroup sizes (default "64 128 256")
\   KB_ONLY_KERN   optional filter: all | top (default all)
\   KB_CPU_NW      worker counts CSV e.g. "1,10" (default "1,10")
\   KB_BATCHES     batch sizes CSV e.g. "1,16" (default "1,16")

require ../../../forthbrain.fs
require metal.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: opt-run ( a u -- )
  find-name ?dup if name>interpret execute then ;

\ Kernel descriptor table
8 constant N-KERNS
0 constant K-B1
1 constant K-F2-VEC
2 constant K-F2-T8-R1
3 constant K-F2-T8-R4
4 constant K-F2-S32-R1
5 constant K-F2-S32-R2
6 constant K-F2-S32-R4
7 constant K-SIMD-FAST-R4

Create k-pipes N-KERNS cells allot
Create k-names N-KERNS 2 * cells allot
: k-name! ( a u idx -- ) 2* cells k-names + 2! ;
: k-name@ ( idx -- a u ) 2* cells k-names + 2@ ;
: k-pipe! ( p idx -- ) cells k-pipes + ! ;
: k-pipe@ ( idx -- p ) cells k-pipes + @ ;

0 Value kb-dev
0 Value kb-q
0 Value kb-lib
0 Value kb-src-z
0 Value kb-wbuf
0 Value kb-xbuf
0 Value kb-ybuf
0 Value kb-xhost
0 Value kb-yref
0 Value kb-yhost
0 Value kb-max-x
0 Value kb-max-y
Create kb-handles 3 cells allot
Create kb-offsets 3 cells allot
Create kb-params 16 allot

\ Deterministic LCG for realistic Q8_0 activations (small normal scales, mixed int8)
Variable lcg-s 123456789 lcg-s !
: lcg-next ( -- u )
  lcg-s @ 1103515245 * 12345 + $ffffffff and dup lcg-s ! ;

: fill-realistic-q8 ( addr bytes -- )
  { addr bytes | blks p }
  bytes 34 / to blks
  blks 0 ?do
    addr i 34 * + to p
    \ Realistic binary16 scale in ~[0.01, 0.25] with alternating signs
    lcg-next 16 rshift 15 and $2400 + p w!   \ exp=9..12 -> ~0.008..0.06
    lcg-next 1 and if p w@ $8000 or p w! then
    32 0 ?do
      lcg-next 16 rshift 255 and 128 -
      dup -128 < if drop -128 then
      dup 127 > if drop 127 then
      p 2 + i + c!
    loop
  loop ;

\ Compute grid_x for (M, kid). Always exact multiple of 32 for SIMD kernels.
\   Data stack:  ( M kid -- gx )
\   FP stack:    ( -- )
: kern-gx ( M kid -- gx )
  { M kid }
  kid case
    K-B1          of M endof
    K-F2-VEC      of M endof
    K-F2-T8-R1    of M 3 + 4 / 32 * endof
    K-F2-T8-R4    of M 15 + 16 / 32 * endof
    K-F2-S32-R1   of M 32 * endof
    K-F2-S32-R2   of M 1 + 2 / 32 * endof
    K-F2-S32-R4   of M 3 + 4 / 32 * endof
    K-SIMD-FAST-R4 of M 3 + 4 / 32 * endof
    M
  endcase ;

: f-ms>ns ( F: ms -- ) ( -- ns )
  1000000e f* fround f>s ;

\ Compare float buffers kb-yref vs kb-yhost (n floats).
\   Data stack:  ( n -- eq? mism max-abs-scaled-int )
\   Note: prints max_abs directly in calling word to avoid FP stack clutter.
: cmp-outputs ( n -- eq? mism nonfin ) ( F: -- max-abs max-rel )
  { n | mism nf }
  kb-yref n 4 * kb-yhost n 4 * compare 0= if
    0e 0e true 0 0 exit
  then
  0 to mism  0 to nf
  0e 0e { F: mabs F: mrel }
  n 0 ?do
    kb-yref  i 4 * + sf@
    kb-yhost i 4 * + sf@
    { F: a F: b }
    a a f= b b f= and 0= if
      nf 1+ to nf
      mism 1+ to mism
    else
      a b f- fabs { F: d }
      d 0e f<> if
        mism 1+ to mism
        d mabs f> if d to mabs then
        d a fabs 1e fmax f/ { F: r }
        r mrel f> if r to mrel then
      then
    then
  loop
  mabs mrel
  mism 0= nf 0= and mism nf ;

: dispatch-one ( woff B M K kid tx -- e2e-us )
  { woff B M K kid tx | gx pipe t0 }
  K 5 rshift 34 * B * { xbytes }
  B M * 4 * { ybytes }
  M kid kern-gx to gx
  kid k-pipe@ to pipe
  kb-wbuf kb-handles 0 cells + !
  kb-xbuf kb-handles 1 cells + !
  kb-ybuf kb-handles 2 cells + !
  woff    kb-offsets 0 cells + !
  0       kb-offsets 1 cells + !
  0       kb-offsets 2 cells + !
  kb-params 16 0 fill
  B kb-params l!  M kb-params 4 + l!  K kb-params 8 + l!
  utime drop to t0
  kb-xhost kb-xbuf fbm-buffer-contents xbytes move
  kb-q pipe kb-handles kb-offsets 3 kb-params 16
  gx B 1 tx 1 1 metal-dispatch-offsets
  kb-ybuf fbm-buffer-contents kb-yhost ybytes move
  utime drop t0 - ;

: bench-gpu-case ( tag-a tag-u name-a name-u woff M K B kid tx warmup reps -- )
  { ta tu na nu woff M K B kid tx warm reps | xbytes ybytes e2e eq? mism nf }
  K 5 rshift 34 * B * to xbytes
  B M * 4 * to ybytes
  \ Zero output buffers first to catch unwritten lanes
  kb-ybuf fbm-buffer-contents ybytes 0 fill
  kb-yhost ybytes 0 fill
  warm 0 ?do woff B M K kid tx dispatch-one drop loop
  reps 0 ?do
    woff B M K kid tx dispatch-one to e2e
    ." KBROW tag=" ta tu type
    ."  tensor=" na nu type
    ."  M=" M 0 .r
    ."  K=" K 0 .r
    ."  B=" B 0 .r
    ."  kern=" kid k-name@ type
    ."  tx=" tx 0 .r
    ."  rep=" i 0 .r
    ."  enc_ns=" 0 metal-timing f-ms>ns 0 .r
    ."  com_ns=" 1 metal-timing f-ms>ns 0 .r
    ."  wait_ns=" 2 metal-timing f-ms>ns 0 .r
    ."  cmd_ns=" 3 metal-timing f-ms>ns 0 .r
    ."  gpu_ns=" 4 metal-timing f-ms>ns 0 .r
    ."  e2e_us=" e2e 0 .r cr
  loop
  kid K-B1 = if
    kb-yhost kb-yref ybytes move
    ." KBCMP tag=" ta tu type ."  tensor=" na nu type
    ."  M=" M 0 .r ."  K=" K 0 .r ."  B=" B 0 .r
    ."  kern=b1 tx=" tx 0 .r
    ."  byte_eq=1 mism=0 nonfin=0 max_abs=0 max_rel=0" cr
  else
    B M * cmp-outputs to nf to mism to eq?
    ." KBCMP tag=" ta tu type ."  tensor=" na nu type
    ."  M=" M 0 .r ."  K=" K 0 .r ."  B=" B 0 .r
    ."  kern=" kid k-name@ type
    ."  tx=" tx 0 .r
    ."  byte_eq=" eq? if 1 else 0 then 0 .r
    ."  mism=" mism 0 .r
    ."  nonfin=" nf 0 .r
    ."  max_rel=" f.
    ."  max_abs=" f. cr
  then ;

: bench-cpu-case ( tag-a tag-u name-a name-u wptr M K B nw warmup reps -- )
  { ta tu na nu wptr M K B nw warm reps | t0 dt mv-xt mm-xt }
  \ Bind native CPU Q8_0 with nw workers
  nw 1 <= if
    s" forthbrain-use-native" opt-run
  else
    s" forthbrain-parallel-on" find-name ?dup if
      nw swap name>interpret execute
    then
  then
  s" op-matvec-q8_0" find-name name>interpret to mv-xt
  s" op-matmul-q8_0" find-name name>interpret to mm-xt
  warm 0 ?do
    B 1 = if wptr kb-xhost kb-yhost M K mv-xt execute
    else wptr kb-xhost kb-yhost B M K mm-xt execute then
  loop
  reps 0 ?do
    utime drop to t0
    B 1 = if wptr kb-xhost kb-yhost M K mv-xt execute
    else wptr kb-xhost kb-yhost B M K mm-xt execute then
    utime drop t0 - to dt
    ." CPUROW tag=" ta tu type
    ."  tensor=" na nu type
    ."  M=" M 0 .r
    ."  K=" K 0 .r
    ."  B=" B 0 .r
    ."  nw=" nw 0 .r
    ."  rep=" i 0 .r
    ."  e2e_us=" dt 0 .r cr
  loop ;

: bench-one-tensor ( tag-a tag-u name-a name-u B-val warm reps cpu-nw1 cpu-nw2 -- )
  { ta tu na nu B warm reps nw1 nw2 | tid wptr woff M K xbytes }
  na nu brain-tensor-find to tid
  tid 0< if ." SKIP missing " na nu type cr exit then
  tid brain-tensor-type 8 <> if ." SKIP non-q8_0 " na nu type ."  type=" tid brain-tensor-type 0 .r cr exit then
  tid brain-tensor-data drop to wptr
  tid brain-tensor-file-off to woff
  tid 1 brain-tensor-ne to M
  tid 0 brain-tensor-ne to K
  K 5 rshift 34 * B * to xbytes
  kb-xhost xbytes fill-realistic-q8

  \ GPU baseline b1 at tx=64 first so kb-yref is populated
  ta tu na nu woff M K B K-B1 64 warm reps bench-gpu-case

  \ All other candidates at tx=64, 128, 256 (ablation f2_vec at 64, 128)
  ta tu na nu woff M K B K-F2-VEC 64 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-T8-R1 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-T8-R1 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-T8-R1 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-T8-R4 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-T8-R4 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-T8-R4 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-S32-R1 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-S32-R1 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-S32-R1 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-S32-R2 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-S32-R2 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-S32-R2 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-S32-R4 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-S32-R4 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-S32-R4 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-SIMD-FAST-R4 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-SIMD-FAST-R4 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-SIMD-FAST-R4 256 warm reps bench-gpu-case

  \ Native CPU baseline at nw1 and nw2 on identical buffers
  ta tu na nu wptr M K B nw1 warm reps bench-cpu-case
  ta tu na nu wptr M K B nw2 warm reps bench-cpu-case ;

: init-metal-kb ( -- )
  metal-open to kb-q to kb-dev
  s" experiments/r003f1-metal-q8-decode/metal/kernels.metal" load-shader to kb-src-z
  kb-dev kb-src-z 0 metal-library to kb-lib
  s" b1"           K-B1          k-name!  kb-dev kb-lib s" q8_0_projection_fused2" >z dup >r metal-pipeline K-B1 k-pipe! r> free throw
  s" f2_vec"       K-F2-VEC      k-name!  kb-dev kb-lib s" q8_0_projection_fused2_vec" >z dup >r metal-pipeline K-F2-VEC k-pipe! r> free throw
  s" f2_t8_r1"     K-F2-T8-R1    k-name!  kb-dev kb-lib s" q8_0_projection_fused2_t8_r1" >z dup >r metal-pipeline K-F2-T8-R1 k-pipe! r> free throw
  s" f2_t8_r4"     K-F2-T8-R4    k-name!  kb-dev kb-lib s" q8_0_projection_fused2_t8_r4" >z dup >r metal-pipeline K-F2-T8-R4 k-pipe! r> free throw
  s" f2_s32_r1"    K-F2-S32-R1   k-name!  kb-dev kb-lib s" q8_0_projection_fused2_s32_r1" >z dup >r metal-pipeline K-F2-S32-R1 k-pipe! r> free throw
  s" f2_s32_r2"    K-F2-S32-R2   k-name!  kb-dev kb-lib s" q8_0_projection_fused2_s32_r2" >z dup >r metal-pipeline K-F2-S32-R2 k-pipe! r> free throw
  s" f2_s32_r4"    K-F2-S32-R4   k-name!  kb-dev kb-lib s" q8_0_projection_fused2_s32_r4" >z dup >r metal-pipeline K-F2-S32-R4 k-pipe! r> free throw
  s" simd_fast_r4" K-SIMD-FAST-R4 k-name! kb-dev kb-lib s" q8_0_projection_simd_fast_r4" >z dup >r metal-pipeline K-SIMD-FAST-R4 k-pipe! r> free throw
  524288 to kb-max-x
  4194304 to kb-max-y
  kb-dev kb-max-x metal-buffer to kb-xbuf
  kb-dev kb-max-y metal-buffer to kb-ybuf
  kb-max-x allocate throw to kb-xhost
  kb-max-y allocate throw to kb-yref
  kb-max-y allocate throw to kb-yhost
  kb-dev brain-map-addr @ brain-map-size @ metal-buffer-wrap-nocopy to kb-wbuf
  ." KB_DEVICE " kb-dev metal-device-name type cr
  N-KERNS 0 do
    ." KB_PIPE kern=" i k-name@ type
    ."  exec_w=" i k-pipe@ fbm-pipeline-execution-width 0 .r
    ."  max_tg=" i k-pipe@ fbm-pipeline-max-threads 0 .r cr
  loop ;

: cleanup-metal-kb ( -- )
  s" pool-destroy" opt-run
  kb-wbuf fbm-buffer-release 0 to kb-wbuf
  kb-xbuf fbm-buffer-release 0 to kb-xbuf
  kb-ybuf fbm-buffer-release 0 to kb-ybuf
  kb-xhost free throw
  kb-yref free throw
  kb-yhost free throw
  N-KERNS 0 do i k-pipe@ fbm-release 0 i k-pipe! loop
  kb-lib fbm-release
  kb-src-z free throw
  kb-dev kb-q metal-close
  ." KB_CLEAN live_bufs=" fbm-live-buffer-count 0 .r
  ."  live_grps=" fbm-live-group-count 0 .r cr ;

: main ( -- )
  s" KB_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" KB_TAG" s" 27b" env-s { ta tu }
  s" KB_REPS" 11 env-u { reps }
  s" KB_WARMUP" 3 env-u { warm }

  s" apple-arm64" backend-load drop
  ma mu brain-open
  init-metal-kb

  ta tu s" 27b" str= if
    ta tu s" blk.0.ffn_gate.weight"    1  warm reps 1 10 bench-one-tensor
    ta tu s" blk.0.ffn_down.weight"    1  warm reps 1 10 bench-one-tensor
    ta tu s" blk.0.attn_qkv.weight"    1  warm reps 1 10 bench-one-tensor
    ta tu s" blk.0.attn_gate.weight"   1  warm reps 1 10 bench-one-tensor
    ta tu s" blk.0.ssm_out.weight"     1  warm reps 1 10 bench-one-tensor
    ta tu s" blk.0.ssm_alpha.weight"   1  warm reps 1 10 bench-one-tensor
    ta tu s" blk.0.ffn_gate.weight"    16 warm reps 1 10 bench-one-tensor
    ta tu s" blk.0.ffn_down.weight"    16 warm reps 1 10 bench-one-tensor
    ta tu s" blk.0.ssm_out.weight"     16 warm reps 1 10 bench-one-tensor
  else
    ta tu s" blk.0.attn_qkv.weight"    1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.0.ffn_gate.weight"    1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.0.ffn_down.weight"    1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.3.attn_output.weight" 1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.3.attn_k.weight"      1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.7.attn_k.weight"      1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.11.attn_k.weight"     1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.15.attn_k.weight"     1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.19.attn_k.weight"     1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.23.attn_k.weight"     1  warm reps 1 8 bench-one-tensor
    ta tu s" blk.0.attn_qkv.weight"    16 warm reps 1 8 bench-one-tensor
    ta tu s" blk.0.ffn_down.weight"    16 warm reps 1 8 bench-one-tensor
  then

  cleanup-metal-kb
  brain-close
  ." KB_DONE tag=" ta tu type cr ;

main bye
