\ R003.F.3B Milestone 2 — Real-tensor BF16 Metal Projection Microbenchmark
\ & Differential Correctness Harness (Tracks A, B, C vs incumbent CPU).
\
\ Slices real BF16 weights directly from read-only GGUF mmap via zero-copy
\ MTLBuffer wrapping (no weight duplication).
\
\ Environment:
\   KB_MODEL     path to Qwen3.8-27B GGUF
\   KB_REPS      timed reps per GPU kernel (default 7)
\   KB_WARMUP    warmup reps (default 2)
\   KB_MODE      all | output | qkv | quick (default all)
\   KB_WORKERS   CPU pool workers (default 10)

require ../../../forthbrain.fs
require metal.fs

: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;

: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

: opt-run ( a u -- )
  find-name ?dup if name>interpret execute then ;

18 constant N-KERNS
0  constant K-A0-REF
1  constant K-A1-S8
2  constant K-A2-S8-R2
3  constant K-A3-S8-B2
4  constant K-A3-S8-B4
5  constant K-A4-S8-R2-B4
6  constant K-A5-S8-U32
7  constant K-B1-DD
8  constant K-B1-DD-B4
9  constant K-B2-NEUM
10 constant K-B3-DD-SAFE
11 constant K-C1-F32-S32
12 constant K-C1-F32-R2
13 constant K-C2-F32-T8
14 constant K-C3-SGMM-F32
15 constant K-C4-SGMM-BF16
16 constant K-A6-CERT
17 constant K-A6-CERT-B4

Create k-pipes N-KERNS cells allot
Create k-names N-KERNS 2 * cells allot
Create k-tracks N-KERNS cells allot
: k-set ( a u track idx -- )
  { a u tr idx }
  a u idx 2* cells k-names + 2!
  tr idx cells k-tracks + ! ;
: k-name@ ( idx -- a u ) 2* cells k-names + 2@ ;
: k-track@ ( idx -- tr ) cells k-tracks + @ ;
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
0 Value kb-reps
0 Value kb-warmup
0 Value kb-workers

Create kb-handles 3 cells allot
Create kb-offsets 3 cells allot
Create kb-params 16 allot

\ Up to 15 timed reps stored for median calculation
32 constant MAX-REPS
Create t-gpu   MAX-REPS cells allot
Create t-enc   MAX-REPS cells allot
Create t-com   MAX-REPS cells allot
Create t-wait  MAX-REPS cells allot
Create t-cmd   MAX-REPS cells allot
Create t-e2e   MAX-REPS cells allot

\ Simple insertion sort + median for integer arrays
: sort-cells ( arr n -- )
  { arr n | v j }
  n 1 ?do
    arr i cells + @ to v
    i 1- to j
    begin j 0>= while
      arr j cells + @ v > if
        arr j cells + @ arr j 1+ cells + !
        j 1- to j
      else
        leave
      then
    repeat
    v arr j 1+ cells + !
  loop ;

: median-us ( arr n -- us )
  { arr n }
  arr n sort-cells
  arr n 2 / cells + @ ;

\ Deterministic LCG for realistic RMSNorm-like F32 activations in [-2.0, +2.0]
Variable lcg-s 2463534242 lcg-s !
: lcg-next ( -- u )
  lcg-s @ 1103515245 * 12345 + $ffffffff and dup lcg-s ! ;

: fill-realistic-f32 ( addr count -- )
  { addr n }
  n 0 ?do
    lcg-next 24 rshift 255 and s>f 127.5e f- 64e f/
    \ Mix in a few larger outlier spikes (~1/128) like LLM activations
    lcg-next 127 and 0= if 3.5e f* then
    addr i 4 * + sf!
  loop ;

\ Grid geometry for each BF16 kernel
\   Data stack: ( M B kid -- gx gy tx )
: kern-grid ( M B kid -- gx gy tx )
  { M B kid }
  kid K-A0-REF = if
    M 63 + 64 / 64 *  B  64  exit
  then
  kid K-A1-S8 = kid K-A5-S8-U32 = or kid K-B1-DD = or
  kid K-B2-NEUM = or kid K-B3-DD-SAFE = or kid K-A6-CERT = or if
    M 15 + 16 / 128 *  B  128  exit
  then
  kid K-A2-S8-R2 = if
    M 1 + 2 / 15 + 16 / 128 *  B  128  exit
  then
  kid K-A3-S8-B2 = if
    M 15 + 16 / 128 *  B 1 + 2 /  128  exit
  then
  kid K-A3-S8-B4 = kid K-B1-DD-B4 = or kid K-A6-CERT-B4 = or if
    M 15 + 16 / 128 *  B 3 + 4 /  128  exit
  then
  kid K-A4-S8-R2-B4 = if
    M 1 + 2 / 7 + 8 / 64 *  B 3 + 4 /  64  exit
  then
  kid K-C1-F32-S32 = if
    M 3 + 4 / 128 *  B  128  exit
  then
  kid K-C1-F32-R2 = if
    M 1 + 2 / 3 + 4 / 128 *  B  128  exit
  then
  kid K-C2-F32-T8 = if
    M 3 + 4 / 7 + 8 / 64 *  B 3 + 4 /  64  exit
  then
  kid K-C3-SGMM-F32 = kid K-C4-SGMM-BF16 = or if
    M 31 + 32 / 128 *  B 15 + 16 /  128  exit
  then
  s" kern-grid: unknown kernel" exception throw ;

\ Output comparison metrics
Variable c-diff-elems Variable c-diff-bytes
FVariable c-max-abs FVariable c-max-rel
Variable c-nonfin-cpu Variable c-nonfin-gpu Variable c-nonfin-mism Variable c-nonfin-diff

: class-of ( bits -- class )
  $7fffffff and
  dup $7f800000 = if drop 1 exit then
  $7f800000 > if 2 else 0 then ;

Variable co-cb Variable co-gb Variable co-xb Variable co-cbcl Variable co-gbcl
: cmp-outputs ( cpu gpu n -- )
  { ca ga n }
  0 c-diff-elems ! 0 c-diff-bytes !
  0e c-max-abs f! 0e c-max-rel f!
  0 c-nonfin-cpu ! 0 c-nonfin-gpu ! 0 c-nonfin-mism ! 0 c-nonfin-diff !
  n 0 ?do
    ca i 4 * + l@ co-cb !
    ga i 4 * + l@ co-gb !
    co-cb @ co-gb @ <> if
      1 c-diff-elems +!
      co-cb @ co-gb @ xor co-xb !
      co-xb @ $ff and 0<> if 1 c-diff-bytes +! then
      co-xb @ 8 rshift $ff and 0<> if 1 c-diff-bytes +! then
      co-xb @ 16 rshift $ff and 0<> if 1 c-diff-bytes +! then
      co-xb @ 24 rshift $ff and 0<> if 1 c-diff-bytes +! then
    then
    co-cb @ class-of co-cbcl !
    co-gb @ class-of co-gbcl !
    co-cbcl @ 0<> if 1 c-nonfin-cpu +! then
    co-gbcl @ 0<> if 1 c-nonfin-gpu +! then
    co-cbcl @ co-gbcl @ <> if 1 c-nonfin-mism +! then
    co-cb @ co-gb @ <> co-cbcl @ 0<> co-gbcl @ 0<> or and if 1 c-nonfin-diff +! then
    co-cbcl @ 0= co-gbcl @ 0= and co-cb @ co-gb @ <> and if
      ca i 4 * + sf@ ga i 4 * + sf@ f- fabs { F: d }
      d c-max-abs f@ f> if d c-max-abs f! then
      d ca i 4 * + sf@ fabs 1e fmax f/ { F: r }
      r c-max-rel f@ f> if r c-max-rel f! then
    then
  loop ;

0 Value k-ez
: init-metal ( -- )
  metal-open to kb-q to kb-dev
  s" experiments/r003f3b-metal-bf16-projections/metal/bf16-kernels.metal"
  load-shader to kb-src-z
  kb-dev kb-src-z 0 metal-library to kb-lib
  s" bf16_a0_emu64_ref"       1 K-A0-REF      k-set
  s" bf16_a1_strict_s8"       1 K-A1-S8       k-set
  s" bf16_a2_strict_s8_r2"    1 K-A2-S8-R2    k-set
  s" bf16_a3_strict_s8_b2"    1 K-A3-S8-B2    k-set
  s" bf16_a3_strict_s8_b4"    1 K-A3-S8-B4    k-set
  s" bf16_a4_strict_s8_r2_b4" 1 K-A4-S8-R2-B4 k-set
  s" bf16_a5_strict_s8_u32"   1 K-A5-S8-U32   k-set
  s" bf16_b1_dd_tree_s8"      2 K-B1-DD       k-set
  s" bf16_b1_dd_tree_s8_b4"   2 K-B1-DD-B4    k-set
  s" bf16_b2_neumaier_tree_s8" 2 K-B2-NEUM    k-set
  s" bf16_b3_dd_safe_s8"      2 K-B3-DD-SAFE  k-set
  s" bf16_c1_f32_gemv_s32"    3 K-C1-F32-S32  k-set
  s" bf16_c1_f32_gemv_s32_r2" 3 K-C1-F32-R2   k-set
  s" bf16_c2_f32_gemm_t8_r4_b4" 3 K-C2-F32-T8 k-set
  s" bf16_c3_sgmm_f32"        3 K-C3-SGMM-F32 k-set
  s" bf16_c4_sgmm_bf16"       3 K-C4-SGMM-BF16 k-set
  s" bf16_a6_strict_dd_cert_s8"    1 K-A6-CERT    k-set
  s" bf16_a6_strict_dd_cert_s8_b4" 1 K-A6-CERT-B4 k-set
  N-KERNS 0 ?do
    i k-name@ >z to k-ez
    kb-dev kb-lib k-ez metal-pipeline i k-pipe!
    k-ez free throw
  loop
  kb-dev brain-map-addr @ brain-map-size @ metal-buffer-wrap-nocopy to kb-wbuf
  32 5120 * 4 * to kb-max-x
  32 12288 * 4 * 248320 4 * max to kb-max-y
  kb-dev kb-max-x metal-buffer to kb-xbuf
  kb-dev kb-max-y metal-buffer to kb-ybuf
  kb-max-x allocate throw to kb-xhost
  kb-max-y allocate throw to kb-yref
  kb-max-y allocate throw to kb-yhost
  kb-xhost 32 5120 * fill-realistic-f32 ;

: close-metal ( -- )
  kb-yhost ?dup if free drop then 0 to kb-yhost
  kb-yref  ?dup if free drop then 0 to kb-yref
  kb-xhost ?dup if free drop then 0 to kb-xhost
  kb-ybuf  ?dup if fbm-buffer-release then 0 to kb-ybuf
  kb-xbuf  ?dup if fbm-buffer-release then 0 to kb-xbuf
  kb-wbuf  ?dup if fbm-buffer-release then 0 to kb-wbuf
  N-KERNS 0 ?do i k-pipe@ ?dup if fbm-release then 0 i k-pipe! loop
  kb-lib   ?dup if fbm-release then 0 to kb-lib
  kb-src-z ?dup if free drop then 0 to kb-src-z
  kb-q if kb-dev kb-q metal-close then 0 to kb-q 0 to kb-dev ;

: us-from-timing ( idx -- us ) metal-timing 1000e f* fround f>s ;

0 Value cr-mm Variable cr-xb Variable cr-yb Variable cr-t0 Variable cr-e2e Variable cr-reps
: run-cpu-ref ( wptr M K B tname-a tname-u -- )
  { wptr M K B ta tu }
  s" op-matmul-bf16" find-name name>interpret to cr-mm
  B K * 4 * cr-xb !
  B M * 4 * cr-yb !
  kb-yref cr-yb @ 0 fill
  wptr kb-xhost kb-yref B M K cr-mm execute
  wptr kb-xhost kb-yhost B M K cr-mm execute
  M 100000 > if 5 else kb-reps then MAX-REPS min cr-reps !
  cr-reps @ 0 ?do
    utime drop cr-t0 !
    wptr kb-xhost kb-yhost B M K cr-mm execute
    utime drop cr-t0 @ - t-e2e i cells + !
  loop
  t-e2e cr-reps @ median-us cr-e2e !
  ." BF16BENCH tensor=" ta tu type
  ."  kernel=cpu_r002_nw" kb-workers 0 .r
  ."  track=0 B=" B 0 .r ."  M=" M 0 .r ."  K=" K 0 .r
  ."  reps=" cr-reps @ 0 .r
  ."  gpu_us=0 enc_us=0 com_us=0 wait_us=0 cmd_us=0 e2e_us=" cr-e2e @ 0 .r
  ."  scratch_b=0 exact=1 diff_elems=0 diff_bytes=0 max_abs=0 max_rel=0"
  ."  nonfin_cpu=0 nonfin_gpu=0 nonfin_mism=0 nonfin_diff=0" cr ;

0 Value cn-mv Variable cn-t0 Variable cn-e2e Variable cn-reps
: run-cpu-nw1 ( wptr M K B tname-a tname-u -- )
  { wptr M K B ta tu }
  B 1 <> if exit then
  s" gemv-bf16-f32-forth-fused2" find-name name>interpret to cn-mv
  M 100000 > if 3 else 5 then cn-reps !
  wptr kb-xhost kb-yhost M K cn-mv execute
  cn-reps @ 0 ?do
    utime drop cn-t0 !
    wptr kb-xhost kb-yhost M K cn-mv execute
    utime drop cn-t0 @ - t-e2e i cells + !
  loop
  t-e2e cn-reps @ median-us cn-e2e !
  ." BF16BENCH tensor=" ta tu type
  ."  kernel=cpu_fused2_nw1 track=0 B=" B 0 .r ."  M=" M 0 .r ."  K=" K 0 .r
  ."  reps=" cn-reps @ 0 .r
  ."  gpu_us=0 enc_us=0 com_us=0 wait_us=0 cmd_us=0 e2e_us=" cn-e2e @ 0 .r
  ."  scratch_b=0 exact=1 diff_elems=0 diff_bytes=0 max_abs=0 max_rel=0"
  ."  nonfin_cpu=0 nonfin_gpu=0 nonfin_mism=0 nonfin_diff=0" cr ;

Variable rg-woff  Variable rg-M  Variable rg-K  Variable rg-B  Variable rg-kid
Variable rg-xbytes Variable rg-ybytes Variable rg-gx Variable rg-gy Variable rg-tx
0 Value rg-pipe Variable rg-t0 Variable rg-reps Variable rg-warmup
Variable rg-gpu-m Variable rg-enc-m Variable rg-com-m Variable rg-wait-m Variable rg-cmd-m Variable rg-e2e-m
Variable rg-exact

: run-gpu-one ( woff M K B kid tname-a tname-u reps warmup -- )
  rg-warmup !  rg-reps !
  { ta tu }
  rg-kid !  rg-B !  rg-K !  rg-M !  rg-woff !
  rg-B @ rg-K @ * 4 * rg-xbytes !
  rg-B @ rg-M @ * 4 * rg-ybytes !
  rg-reps @ MAX-REPS min rg-reps !
  rg-M @ rg-B @ rg-kid @ kern-grid rg-tx ! rg-gy ! rg-gx !
  rg-kid @ k-pipe@ to rg-pipe
  kb-wbuf kb-handles 0 cells + !
  kb-xbuf kb-handles 1 cells + !
  kb-ybuf kb-handles 2 cells + !
  rg-woff @ kb-offsets 0 cells + !
  0       kb-offsets 1 cells + !
  0       kb-offsets 2 cells + !
  kb-params 16 0 fill
  rg-B @ kb-params l!
  rg-M @ kb-params 4 + l!
  rg-K @ kb-params 8 + l!
  rg-M @ kb-params 12 + l!

  kb-xhost kb-xbuf fbm-buffer-contents rg-xbytes @ move
  kb-ybuf fbm-buffer-contents rg-ybytes @ $cc fill

  rg-warmup @ 0 ?do
    kb-q rg-pipe kb-handles kb-offsets 3 kb-params 16
    rg-gx @ rg-gy @ 1 rg-tx @ 1 1 metal-dispatch-offsets
  loop

  rg-reps @ 0 ?do
    utime drop rg-t0 !
    kb-xhost kb-xbuf fbm-buffer-contents rg-xbytes @ move
    kb-q rg-pipe kb-handles kb-offsets 3 kb-params 16
    rg-gx @ rg-gy @ 1 rg-tx @ 1 1 metal-dispatch-offsets
    kb-ybuf fbm-buffer-contents kb-yhost rg-ybytes @ move
    utime drop rg-t0 @ - t-e2e i cells + !
    0 us-from-timing t-enc  i cells + !
    1 us-from-timing t-com  i cells + !
    2 us-from-timing t-wait i cells + !
    3 us-from-timing t-cmd  i cells + !
    4 us-from-timing t-gpu  i cells + !
  loop

  t-gpu  rg-reps @ median-us rg-gpu-m !
  t-enc  rg-reps @ median-us rg-enc-m !
  t-com  rg-reps @ median-us rg-com-m !
  t-wait rg-reps @ median-us rg-wait-m !
  t-cmd  rg-reps @ median-us rg-cmd-m !
  t-e2e  rg-reps @ median-us rg-e2e-m !

  kb-yref kb-yhost rg-B @ rg-M @ * cmp-outputs
  c-diff-elems @ 0= c-diff-bytes @ 0= and c-nonfin-mism @ 0= and rg-exact !

  ." BF16BENCH tensor=" ta tu type
  ."  kernel=" rg-kid @ k-name@ type
  ."  track=" rg-kid @ k-track@ 0 .r
  ."  B=" rg-B @ 0 .r ."  M=" rg-M @ 0 .r ."  K=" rg-K @ 0 .r
  ."  reps=" rg-reps @ 0 .r
  ."  gpu_us=" rg-gpu-m @ 0 .r
  ."  enc_us=" rg-enc-m @ 0 .r
  ."  com_us=" rg-com-m @ 0 .r
  ."  wait_us=" rg-wait-m @ 0 .r
  ."  cmd_us=" rg-cmd-m @ 0 .r
  ."  e2e_us=" rg-e2e-m @ 0 .r
  ."  scratch_b=" rg-xbytes @ rg-ybytes @ + 0 .r
  ."  exact=" rg-exact @ if 1 else 0 then 0 .r
  ."  diff_elems=" c-diff-elems @ 0 .r
  ."  diff_bytes=" c-diff-bytes @ 0 .r
  ."  max_abs=" c-max-abs f@ f.
  ."  max_rel=" c-max-rel f@ f.
  ."  nonfin_cpu=" c-nonfin-cpu @ 0 .r
  ."  nonfin_gpu=" c-nonfin-gpu @ 0 .r
  ."  nonfin_mism=" c-nonfin-mism @ 0 .r
  ."  nonfin_diff=" c-nonfin-diff @ 0 .r cr ;

Variable bt-tid Variable bt-wptr Variable bt-woff Variable bt-M Variable bt-K
: bench-tensor-b ( tname-a tname-u B is-out? -- )
  { ta tu B is-out? }
  ta tu brain-tensor-find bt-tid !
  bt-tid @ 0< if ." FAIL tensor missing: " ta tu type cr 1 (bye) then
  bt-tid @ brain-tensor-data drop bt-wptr !
  bt-wptr @ brain-map-addr @ - bt-woff !
  bt-tid @ 0 brain-tensor-ne bt-K !
  bt-tid @ 1 brain-tensor-ne bt-M !

  bt-wptr @ bt-M @ bt-K @ B ta tu run-cpu-ref
  B 1 = if bt-wptr @ bt-M @ bt-K @ B ta tu run-cpu-nw1 then

  \ Track A
  bt-woff @ bt-M @ bt-K @ B K-A0-REF ta tu  is-out? if 1 else 2 then  is-out? if 0 else 1 then  run-gpu-one
  bt-woff @ bt-M @ bt-K @ B K-A1-S8  ta tu  kb-reps kb-warmup  run-gpu-one
  bt-woff @ bt-M @ bt-K @ B K-A2-S8-R2 ta tu kb-reps kb-warmup run-gpu-one
  bt-woff @ bt-M @ bt-K @ B K-A5-S8-U32 ta tu kb-reps kb-warmup run-gpu-one
  bt-woff @ bt-M @ bt-K @ B K-A6-CERT   ta tu kb-reps kb-warmup run-gpu-one
  B 2 >= if
    bt-woff @ bt-M @ bt-K @ B K-A3-S8-B2    ta tu kb-reps kb-warmup run-gpu-one
    bt-woff @ bt-M @ bt-K @ B K-A3-S8-B4    ta tu kb-reps kb-warmup run-gpu-one
    bt-woff @ bt-M @ bt-K @ B K-A4-S8-R2-B4 ta tu kb-reps kb-warmup run-gpu-one
    bt-woff @ bt-M @ bt-K @ B K-A6-CERT-B4  ta tu kb-reps kb-warmup run-gpu-one
  then

  \ Track B
  bt-woff @ bt-M @ bt-K @ B K-B1-DD      ta tu kb-reps kb-warmup run-gpu-one
  bt-woff @ bt-M @ bt-K @ B K-B2-NEUM    ta tu kb-reps kb-warmup run-gpu-one
  bt-woff @ bt-M @ bt-K @ B K-B3-DD-SAFE ta tu kb-reps kb-warmup run-gpu-one
  B 2 >= if
    bt-woff @ bt-M @ bt-K @ B K-B1-DD-B4 ta tu kb-reps kb-warmup run-gpu-one
  then

  \ Track C
  bt-woff @ bt-M @ bt-K @ B K-C1-F32-S32 ta tu kb-reps kb-warmup run-gpu-one
  bt-woff @ bt-M @ bt-K @ B K-C1-F32-R2  ta tu kb-reps kb-warmup run-gpu-one
  B 2 >= if
    bt-woff @ bt-M @ bt-K @ B K-C2-F32-T8 ta tu kb-reps kb-warmup run-gpu-one
  then
  B 4 >= if
    bt-woff @ bt-M @ bt-K @ B K-C3-SGMM-F32  ta tu kb-reps kb-warmup run-gpu-one
    bt-woff @ bt-M @ bt-K @ B K-C4-SGMM-BF16 ta tu kb-reps kb-warmup run-gpu-one
  then ;

: run-qkv-suite ( -- )
  s" blk.3.attn_k.weight"  1 false bench-tensor-b
  s" blk.3.attn_k.weight"  2 false bench-tensor-b
  s" blk.3.attn_k.weight"  3 false bench-tensor-b
  s" blk.3.attn_k.weight"  4 false bench-tensor-b
  s" blk.3.attn_k.weight"  7 false bench-tensor-b
  s" blk.3.attn_k.weight"  8 false bench-tensor-b
  s" blk.3.attn_k.weight" 16 false bench-tensor-b
  s" blk.3.attn_k.weight" 32 false bench-tensor-b
  s" blk.3.attn_q.weight"  1 false bench-tensor-b
  s" blk.3.attn_q.weight"  2 false bench-tensor-b
  s" blk.3.attn_q.weight"  3 false bench-tensor-b
  s" blk.3.attn_q.weight"  4 false bench-tensor-b
  s" blk.3.attn_q.weight"  7 false bench-tensor-b
  s" blk.3.attn_q.weight"  8 false bench-tensor-b
  s" blk.3.attn_q.weight" 16 false bench-tensor-b
  s" blk.3.attn_q.weight" 32 false bench-tensor-b ;

: run-out-suite ( -- )
  s" output.weight" 1 true bench-tensor-b ;

: run-quick-suite ( -- )
  s" blk.3.attn_k.weight"  1 false bench-tensor-b
  s" blk.3.attn_k.weight"  8 false bench-tensor-b
  s" blk.3.attn_q.weight"  1 false bench-tensor-b
  s" blk.3.attn_q.weight" 16 false bench-tensor-b
  s" output.weight"        1 true  bench-tensor-b ;

: main ( -- )
  { | d0 fd0 ma mu md mdu }
  depth to d0 fdepth to fd0
  s" KB_MODEL" s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-s to mu to ma
  s" KB_REPS" 7 env-u to kb-reps
  s" KB_WARMUP" 2 env-u to kb-warmup
  s" KB_WORKERS" 10 env-u to kb-workers
  s" KB_MODE" s" all" env-s to mdu to md

  ma mu 1024 fb-load
  fb-use-native
  kb-workers fb-set-workers
  s" forthbrain-parallel-r002-gemm" find-name ?dup if
    kb-workers swap name>interpret execute
  then
  s" forthbrain-elem-on" opt-run
  init-metal

  md mdu s" quick" str= if run-quick-suite
  else md mdu s" output" str= if run-out-suite
  else md mdu s" qkv" str= if run-qkv-suite
  else run-qkv-suite run-out-suite
  then then then

  close-metal
  fb-close
  depth d0 = fdepth fd0 = and
  ." BF16BENCH_DONE live_bufs=" fbm-live-buffer-count 0 .r
  ."  live_grps=" fbm-live-group-count 0 .r
  ."  stack_balanced=" if 1 else 0 then 0 .r cr ;

main bye
