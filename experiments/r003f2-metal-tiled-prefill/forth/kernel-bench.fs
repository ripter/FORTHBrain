\ R003.F.2 Milestone 1 — Real-tensor Tiled Q8_0 Prefill GEMM Microbenchmark.
\ Slices real Q8_0 tensors directly from read-only GGUF mmap via zero-copy
\ MTLBuffer wrapping (no weight duplication).
\
\ Environment:
\   KB_MODEL   path to GGUF model file
\   KB_TAG     27b | 08b
\   KB_REPS    timed reps per (tensor, B, kernel, tx) (default 9)
\   KB_WARMUP  warmup reps (default 2)
\   KB_SKIP_CPU  1 to skip CPU baseline rows (default 0)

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
14 constant N-KERNS
0  constant K-B1
1  constant K-F2-T8-R4
2  constant K-F2-S32-R1
3  constant K-T8-R1-B8
4  constant K-T8-R1-B16
5  constant K-T8-R2-B8
6  constant K-T8-R4-B4
7  constant K-T8-TG-R1-B16
8  constant K-T8-TG-2D
9  constant K-T8-TG-2D-B32
10 constant K-SGMM-F32-EXP
11 constant K-T8-R4-B8
12 constant K-T8-R8-B4
13 constant K-T8-R4-B16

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
0 Value kb-skip-cpu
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
    lcg-next 16 rshift 15 and $2400 + p w!
    lcg-next 1 and if p w@ $8000 or p w! then
    32 0 ?do
      lcg-next 16 rshift 255 and 128 -
      dup -128 < if drop -128 then
      dup 127 > if drop 127 then
      p 2 + i + c!
    loop
  loop ;

\ Compute 2D grid (gx, gy) for (M, B, kid, tx).
\   Data stack:  ( M B kid tx -- gx gy )
\   FP stack:    ( -- )
: kern-grid ( M B kid tx -- gx gy )
  { M B kid tx | rpt }
  kid case
    K-B1 of
      M B
    endof
    K-F2-T8-R4 of
      M 15 + 16 / 32 *  B
    endof
    K-F2-S32-R1 of
      M 32 *  B
    endof
    K-T8-R1-B8 of
      tx 8 / to rpt
      M rpt + 1- rpt / tx *   B 7 + 8 /
    endof
    K-T8-R1-B16 of
      tx 8 / to rpt
      M rpt + 1- rpt / tx *   B 15 + 16 /
    endof
    K-T8-R2-B8 of
      tx 4 / to rpt
      M rpt + 1- rpt / tx *   B 7 + 8 /
    endof
    K-T8-R4-B4 of
      tx 2 / to rpt
      M rpt + 1- rpt / tx *   B 3 + 4 /
    endof
    K-T8-TG-R1-B16 of
      tx 8 / to rpt
      M rpt + 1- rpt / tx *   B 15 + 16 /
    endof
    K-T8-TG-2D of
      M 15 + 16 / 256 *   B 15 + 16 /
    endof
    K-T8-TG-2D-B32 of
      M 15 + 16 / 256 *   B 31 + 32 /
    endof
    K-SGMM-F32-EXP of
      M 31 + 32 / 128 *   B 15 + 16 /
    endof
    K-T8-R4-B8 of
      tx 2 / to rpt
      M rpt + 1- rpt / tx *   B 7 + 8 /
    endof
    K-T8-R8-B4 of
      tx to rpt
      M rpt + 1- rpt / tx *   B 3 + 4 /
    endof
    K-T8-R4-B16 of
      tx 2 / to rpt
      M rpt + 1- rpt / tx *   B 15 + 16 /
    endof
    M B
  endcase ;

: f-ms>ns ( F: ms -- ) ( -- ns )
  1000000e f* fround f>s ;

\ Compare float buffers kb-yref vs kb-yhost (n floats).
\   Data stack:  ( n -- eq? mism nonfin )
\   FP stack:    ( -- max-abs max-rel )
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
  { woff B M K kid tx | gx gy pipe t0 }
  K 5 rshift 34 * B * { xbytes }
  B M * 4 * { ybytes }
  M B kid tx kern-grid to gy to gx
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
  gx gy 1 tx 1 1 metal-dispatch-offsets
  kb-ybuf fbm-buffer-contents kb-yhost ybytes move
  utime drop t0 - ;

: bench-gpu-case ( tag-a tag-u name-a name-u woff M K B kid tx warmup reps -- )
  { ta tu na nu woff M K B kid tx warm reps | xbytes ybytes e2e eq? mism nf }
  kid k-pipe@ 0= if exit then
  K 5 rshift 34 * B * to xbytes
  B M * 4 * to ybytes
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
  kb-skip-cpu if exit then
  s" forthbrain-parallel-r002-gemm" find-name ?dup if
    nw swap name>interpret execute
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

: bench-b1-ref ( tag-a tag-u name-a name-u warm reps -- )
  { ta tu na nu warm reps | tid woff M K xbytes }
  na nu brain-tensor-find to tid
  tid 0< if exit then
  tid brain-tensor-file-off to woff
  tid 1 brain-tensor-ne to M
  tid 0 brain-tensor-ne to K
  K 5 rshift 34 * to xbytes
  kb-xhost xbytes fill-realistic-q8
  ta tu na nu woff M K 1 K-B1 64 warm reps bench-gpu-case
  ta tu na nu woff M K 1 K-F2-S32-R1 128 warm reps bench-gpu-case ;

: bench-tiled-all ( tag-a tag-u name-a name-u B warm reps nw cpu? -- )
  { ta tu na nu B warm reps nw cpu? | tid wptr woff M K xbytes }
  na nu brain-tensor-find to tid
  tid 0< if ." SKIP missing " na nu type cr exit then
  tid brain-tensor-type 8 <> if ." SKIP non-q8_0 " na nu type cr exit then
  tid brain-tensor-data drop to wptr
  tid brain-tensor-file-off to woff
  tid 1 brain-tensor-ne to M
  tid 0 brain-tensor-ne to K
  K 5 rshift 34 * B * to xbytes
  kb-xhost xbytes fill-realistic-q8

  ta tu na nu woff M K B K-B1 64 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-T8-R4 64 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R1-B8 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R1-B8 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R1-B8 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R1-B16 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R1-B16 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R2-B8 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R2-B8 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B4 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B4 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B8 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B8 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R8-B4 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R8-B4 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B16 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B16 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B4 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B4 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B8 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B8 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R8-B4 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R8-B4 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B16 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B16 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-TG-R1-B16 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-TG-R1-B16 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-TG-2D 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-TG-2D-B32 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-SGMM-F32-EXP 128 warm reps bench-gpu-case

  cpu? if
    ta tu na nu wptr M K B nw warm reps bench-cpu-case
  then ;

: bench-large-batch ( tag-a tag-u name-a name-u B warm reps nw cpu? -- )
  { ta tu na nu B warm reps nw cpu? | tid wptr woff M K xbytes }
  na nu brain-tensor-find to tid
  tid 0< if exit then
  tid brain-tensor-type 8 <> if exit then
  tid brain-tensor-data drop to wptr
  tid brain-tensor-file-off to woff
  tid 1 brain-tensor-ne to M
  tid 0 brain-tensor-ne to K
  K 5 rshift 34 * B * to xbytes
  kb-xhost xbytes fill-realistic-q8

  ta tu na nu woff M K B K-B1 64 warm reps bench-gpu-case
  ta tu na nu woff M K B K-F2-T8-R4 64 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R1-B8 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R1-B16 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R2-B8 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B4 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B4 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B8 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B8 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R8-B4 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R8-B4 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B16 64  warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-R4-B16 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-TG-R1-B16 128 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-TG-2D 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-T8-TG-2D-B32 256 warm reps bench-gpu-case
  ta tu na nu woff M K B K-SGMM-F32-EXP 128 warm reps bench-gpu-case

  cpu? if
    ta tu na nu wptr M K B nw warm reps bench-cpu-case
  then ;

: try-load-pipe ( entry-a entry-u idx -- )
  { ea eu idx | z p }
  ea eu >z to z
  kb-dev kb-lib z ['] metal-pipeline catch if
    drop 0 idx k-pipe!
    ." KB_PIPE_FAIL kern=" idx k-name@ type ."  entry=" ea eu type cr
  else
    to p
    p idx k-pipe!
  then
  z free throw ;

: init-metal-kb ( -- )
  metal-open to kb-q to kb-dev
  s" experiments/r003f2-metal-tiled-prefill/metal/kernels.metal" load-shader to kb-src-z
  kb-dev kb-src-z 0 metal-library to kb-lib
  s" b1"              K-B1           k-name!  s" q8_0_projection_fused2"             K-B1           try-load-pipe
  s" f2_t8_r4"        K-F2-T8-R4     k-name!  s" q8_0_projection_fused2_t8_r4"       K-F2-T8-R4     try-load-pipe
  s" f2_s32_r1"       K-F2-S32-R1    k-name!  s" q8_0_projection_fused2_s32_r1"      K-F2-S32-R1    try-load-pipe
  s" f2_t8_r1_b8"     K-T8-R1-B8     k-name!  s" q8_0_projection_fused2_t8_r1_b8"    K-T8-R1-B8     try-load-pipe
  s" f2_t8_r1_b16"    K-T8-R1-B16    k-name!  s" q8_0_projection_fused2_t8_r1_b16"   K-T8-R1-B16    try-load-pipe
  s" f2_t8_r2_b8"     K-T8-R2-B8     k-name!  s" q8_0_projection_fused2_t8_r2_b8"    K-T8-R2-B8     try-load-pipe
  s" f2_t8_r4_b4"     K-T8-R4-B4     k-name!  s" q8_0_projection_fused2_t8_r4_b4"    K-T8-R4-B4     try-load-pipe
  s" f2_t8_tg_r1_b16" K-T8-TG-R1-B16 k-name!  s" q8_0_projection_fused2_t8_tg_r1_b16" K-T8-TG-R1-B16 try-load-pipe
  s" f2_t8_tg_2d"     K-T8-TG-2D     k-name!  s" q8_0_projection_fused2_t8_tg_2d"    K-T8-TG-2D     try-load-pipe
  s" f2_t8_tg_2d_b32" K-T8-TG-2D-B32 k-name!  s" q8_0_projection_fused2_t8_tg_2d_b32" K-T8-TG-2D-B32 try-load-pipe
  s" sgmm_f32_exp"    K-SGMM-F32-EXP k-name!  s" q8_0_projection_sgmm_f32_exp"       K-SGMM-F32-EXP try-load-pipe
  s" f2_t8_r4_b8"     K-T8-R4-B8     k-name!  s" q8_0_projection_fused2_t8_r4_b8"    K-T8-R4-B8     try-load-pipe
  s" f2_t8_r8_b4"     K-T8-R8-B4     k-name!  s" q8_0_projection_fused2_t8_r8_b4"    K-T8-R8-B4     try-load-pipe
  s" f2_t8_r4_b16"    K-T8-R4-B16    k-name!  s" q8_0_projection_fused2_t8_r4_b16"   K-T8-R4-B16    try-load-pipe

  2097152 to kb-max-x
  8388608 to kb-max-y
  kb-dev kb-max-x metal-buffer to kb-xbuf
  kb-dev kb-max-y metal-buffer to kb-ybuf
  kb-max-x allocate throw to kb-xhost
  kb-max-y allocate throw to kb-yref
  kb-max-y allocate throw to kb-yhost
  kb-dev brain-map-addr @ brain-map-size @ metal-buffer-wrap-nocopy to kb-wbuf
  ." KB_DEVICE " kb-dev metal-device-name type cr
  N-KERNS 0 do
    i k-pipe@ ?dup if
      ." KB_PIPE kern=" i k-name@ type
      ."  exec_w=" dup fbm-pipeline-execution-width 0 .r
      ."  max_tg=" fbm-pipeline-max-threads 0 .r cr
    then
  loop ;

: cleanup-metal-kb ( -- )
  s" pool-destroy" opt-run
  kb-wbuf fbm-buffer-release 0 to kb-wbuf
  kb-xbuf fbm-buffer-release 0 to kb-xbuf
  kb-ybuf fbm-buffer-release 0 to kb-ybuf
  kb-xhost free throw
  kb-yref free throw
  kb-yhost free throw
  N-KERNS 0 do i k-pipe@ ?dup if fbm-release 0 i k-pipe! then loop
  kb-lib fbm-release
  kb-src-z free throw
  kb-dev kb-q metal-close
  ." KB_CLEAN live_bufs=" fbm-live-buffer-count 0 .r
  ."  live_grps=" fbm-live-group-count 0 .r cr ;

: run-27b-tensor-full ( ta tu na nu warm reps -- )
  { ta tu na nu warm reps }
  ta tu na nu 2  warm reps 10 true bench-tiled-all
  ta tu na nu 4  warm reps 10 true bench-tiled-all
  ta tu na nu 8  warm reps 10 true bench-tiled-all
  ta tu na nu 16 warm reps 10 true bench-tiled-all ;

: run-08b-tensor-full ( ta tu na nu warm reps -- )
  { ta tu na nu warm reps }
  ta tu na nu 2  warm reps 8 true bench-tiled-all
  ta tu na nu 4  warm reps 8 true bench-tiled-all
  ta tu na nu 8  warm reps 8 true bench-tiled-all
  ta tu na nu 16 warm reps 8 true bench-tiled-all
  ta tu na nu 7  warm reps 8 false bench-tiled-all ;

: main ( -- )
  s" KB_MODEL" s" build/models/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s { ma mu }
  s" KB_TAG" s" 27b" env-s { ta tu }
  s" KB_REPS" 9 env-u { reps }
  s" KB_WARMUP" 2 env-u { warm }
  s" KB_SKIP_CPU" 0 env-u to kb-skip-cpu

  s" apple-arm64" backend-load drop
  ma mu brain-open
  init-metal-kb

  ta tu s" 27b" str= if
    \ B=1 reference on ffn_gate and ffn_down
    ta tu s" blk.0.ffn_gate.weight"  warm reps bench-b1-ref
    ta tu s" blk.0.ffn_down.weight"  warm reps bench-b1-ref
    ta tu s" blk.0.attn_qkv.weight"  warm reps bench-b1-ref
    ta tu s" blk.0.attn_gate.weight" warm reps bench-b1-ref
    ta tu s" blk.0.ssm_out.weight"   warm reps bench-b1-ref
    ta tu s" blk.0.ssm_alpha.weight" warm reps bench-b1-ref

    \ Full B=2,4,8,16 matrix across all 6 Q8_0 categories
    ta tu s" blk.0.ffn_gate.weight"  warm reps run-27b-tensor-full
    ta tu s" blk.0.ffn_down.weight"  warm reps run-27b-tensor-full
    ta tu s" blk.0.attn_qkv.weight"  warm reps run-27b-tensor-full
    ta tu s" blk.0.attn_gate.weight" warm reps run-27b-tensor-full
    ta tu s" blk.0.ssm_out.weight"   warm reps run-27b-tensor-full
    ta tu s" blk.0.ssm_alpha.weight" warm reps run-27b-tensor-full

    \ Partial final batches (B=3, 7, 13) on 3 major categories
    ta tu s" blk.0.ffn_gate.weight" 3  warm reps 10 false bench-tiled-all
    ta tu s" blk.0.ffn_gate.weight" 7  warm reps 10 false bench-tiled-all
    ta tu s" blk.0.ffn_gate.weight" 13 warm reps 10 false bench-tiled-all
    ta tu s" blk.0.ffn_down.weight" 3  warm reps 10 false bench-tiled-all
    ta tu s" blk.0.ffn_down.weight" 7  warm reps 10 false bench-tiled-all
    ta tu s" blk.0.ffn_down.weight" 13 warm reps 10 false bench-tiled-all
    ta tu s" blk.0.ssm_out.weight"  3  warm reps 10 false bench-tiled-all
    ta tu s" blk.0.ssm_out.weight"  7  warm reps 10 false bench-tiled-all
    ta tu s" blk.0.ssm_out.weight"  13 warm reps 10 false bench-tiled-all

    \ Large-batch probes (B=32, 64; CPU only at B=32 since ARCH-MAX-PREFILL-BATCH=32)
    ta tu s" blk.0.ffn_gate.weight" 32 warm reps 10 true  bench-large-batch
    ta tu s" blk.0.ffn_gate.weight" 64 warm reps 10 false bench-large-batch
    ta tu s" blk.0.ffn_down.weight" 32 warm reps 10 true  bench-large-batch
    ta tu s" blk.0.ffn_down.weight" 64 warm reps 10 false bench-large-batch
    ta tu s" blk.0.attn_qkv.weight" 32 warm reps 10 true  bench-large-batch
    ta tu s" blk.0.attn_qkv.weight" 64 warm reps 10 false bench-large-batch
    ta tu s" blk.0.ssm_out.weight"  32 warm reps 10 true  bench-large-batch
    ta tu s" blk.0.ssm_out.weight"  64 warm reps 10 false bench-large-batch
  else
    ta tu s" blk.0.attn_qkv.weight"    warm reps run-08b-tensor-full
    ta tu s" blk.0.ffn_gate.weight"    warm reps run-08b-tensor-full
    ta tu s" blk.0.ffn_down.weight"    warm reps run-08b-tensor-full
    ta tu s" blk.3.attn_output.weight" warm reps run-08b-tensor-full
    ta tu s" blk.0.ssm_out.weight"     warm reps run-08b-tensor-full
  then

  cleanup-metal-kb
  brain-close
  ." KB_DONE tag=" ta tu type cr ;

main bye
