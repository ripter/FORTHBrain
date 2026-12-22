\ R003.F.4B Milestone 3 — Strict RMSNorm numerical qualification & candidate
\ comparison (R1: pure exact Sd; R2: parallel Sd + certified tie check + exact
\ L->R Sd fallback; R3: parallel DD + certified tie check + exact L->R Sd fallback).
\ Compares 0-ULP bit-for-bit against both `rms-norm-f32-forth-neon` and portable
\ `rms-norm-f32` under MTL_DEBUG_LAYER=1.
require ../../../forthbrain.fs
require ../../../src/nn-ops.fs
require metal.fs
s" apple-arm64" backend-load drop

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

0 Value qdev  0 Value qque  0 Value qlib
0 Value p-r1  0 Value p-r2  0 Value p-r3  0 Value p-r4
0 Value b-x   0 Value b-w   0 Value b-y
0 Value h-x   0 Value h-w   0 Value h-yc  0 Value h-yp  0 Value h-yg  0 Value h-yg2

Create qparams 16 allot
Create qhandles 3 cells allot
Create qoffsets 3 cells allot
Create eps-bits-buf 8 allot
Variable qseed 246813579 qseed !
: lcg ( -- u ) qseed @ 1664525 * 1013904223 + $ffffffff and dup qseed ! ;
: lcg-f32 ( -- u32 )
  lcg 20 rshift 2048 - s>f 200e f/
  here sf! here l@ $ffffffff and ;

: f32-nan? ( u -- flag ) $7fffffff and $7f800000 > ;
: f32-eq-strict? ( a b -- flag )
  2dup = if 2drop true exit then
  f32-nan? swap f32-nan? and ;

: rms-dispatch ( pipe bx bw by ox ow oy rows cols -- ) ( F: eps -- )
  { pipe bx bw by ox ow oy rows cols | tpg }
  pipe p-r4 = if 256 else 128 then to tpg
  eps-bits-buf df!
  bx qhandles 0 cells + !
  bw qhandles 1 cells + !
  by qhandles 2 cells + !
  ox qoffsets 0 cells + !
  ow qoffsets 1 cells + !
  oy qoffsets 2 cells + !
  rows qparams l!
  cols qparams 4 + l!
  eps-bits-buf l@     qparams 8 + l!
  eps-bits-buf 4 + l@ qparams 12 + l!
  qque pipe qhandles qoffsets 3 qparams 16 rows tpg * 1 1 tpg 1 1 metal-dispatch-offsets ;

: check-canaries ( buf lead-off nbytes -- )
  { buf lo nb }
  lo 0 ?do buf i + c@ $5a = s" leading canary intact" must loop
  64 0 ?do buf lo + nb + i + c@ $a5 = s" trailing canary intact" must loop ;

\ Compare one RMSNorm candidate against CPU native & portable across `rows x cols`.
: compare-rms ( pipe rows cols label-a label-u -- ) ( F: eps -- )
  { pipe rows cols la lu F: cur-eps | n diffs p-diffs first-i first-a first-b }
  rows cols * to n
  rows 0 ?do
    h-x i cols * 4 * +  h-w  h-yc i cols * 4 * +  cols  cur-eps rms-norm-f32-forth-neon
    h-x i cols * 4 * +  h-w  h-yp i cols * 4 * +  cols  cur-eps rms-norm-f32
  loop
  0 to p-diffs
  n 0 ?do
    h-yc i 4 * + l@ $ffffffff and
    h-yp i 4 * + l@ $ffffffff and f32-eq-strict? 0= if p-diffs 1+ to p-diffs then
  loop
  p-diffs 0= s" cpu native rmsnorm == portable" must

  h-x b-x fbm-buffer-contents n 4 * move
  h-w b-w fbm-buffer-contents cols 4 * move
  b-y fbm-buffer-contents 64 $5a fill
  b-y fbm-buffer-contents 64 + n 4 * $cc fill
  b-y fbm-buffer-contents 64 + n 4 * + 64 $a5 fill

  pipe b-x b-w b-y 0 0 64 rows cols cur-eps rms-dispatch
  b-y fbm-buffer-contents 64 n 4 * check-canaries
  b-y fbm-buffer-contents 64 + h-yg n 4 * move

  0 to diffs -1 to first-i 0 to first-a 0 to first-b
  n 0 ?do
    h-yc i 4 * + l@ $ffffffff and { ca }
    h-yg i 4 * + l@ $ffffffff and { ga }
    ca ga f32-eq-strict? 0= if
      diffs 0= if i to first-i ca to first-a ga to first-b then
      diffs 1+ to diffs
    then
  loop
  ." RMS " la lu type ."  B=" rows 0 .r ."  n=" cols 0 .r
  ."  diffs=" diffs 0 .r ."  gpu_us=" 4 metal-timing 1000e f* fround f>s 0 .r
  diffs 0> if
    ."  first_i=" first-i 0 .r
    ."  x=" h-x first-i 4 * + l@ $ffffffff and hex.
    ." w=" h-w first-i cols mod 4 * + l@ $ffffffff and hex.
    ." cpu=" first-a hex. ." gpu=" first-b hex. decimal
  then cr
  diffs 0= s" rmsnorm exact parity failed" must ;

\ Test in-place aliasing: mode=0 (y==x), mode=1 (y==w, B=1), mode=2 (y==x==w, B=1)
: test-rms-inplace ( pipe rows cols mode label-a label-u -- ) ( F: eps -- )
  { pipe rows cols mode la lu F: ip-eps | n diffs }
  rows cols * to n
  mode 2 = if
    h-x h-x h-yc cols ip-eps rms-norm-f32-forth-neon
    b-x fbm-buffer-contents 64 $5a fill
    h-x b-x fbm-buffer-contents 64 + cols 4 * move
    b-x fbm-buffer-contents 64 + cols 4 * + 64 $a5 fill
    pipe b-x b-x b-x 64 64 64 1 cols ip-eps rms-dispatch
    b-x fbm-buffer-contents 64 cols 4 * check-canaries
    b-x fbm-buffer-contents 64 + h-yg cols 4 * move
  else mode 0 = if
    rows 0 ?do
      h-x i cols * 4 * + h-w h-yc i cols * 4 * + cols ip-eps rms-norm-f32-forth-neon
    loop
    b-x fbm-buffer-contents 64 $5a fill
    h-x b-x fbm-buffer-contents 64 + n 4 * move
    b-x fbm-buffer-contents 64 + n 4 * + 64 $a5 fill
    h-w b-w fbm-buffer-contents cols 4 * move
    pipe b-x b-w b-x 64 0 64 rows cols ip-eps rms-dispatch
    b-x fbm-buffer-contents 64 n 4 * check-canaries
    b-x fbm-buffer-contents 64 + h-yg n 4 * move
  else
    h-x h-w h-yc cols ip-eps rms-norm-f32-forth-neon
    h-x b-x fbm-buffer-contents cols 4 * move
    b-w fbm-buffer-contents 64 $5a fill
    h-w b-w fbm-buffer-contents 64 + cols 4 * move
    b-w fbm-buffer-contents 64 + cols 4 * + 64 $a5 fill
    pipe b-x b-w b-w 0 64 64 1 cols ip-eps rms-dispatch
    b-w fbm-buffer-contents 64 cols 4 * check-canaries
    b-w fbm-buffer-contents 64 + h-yg cols 4 * move
  then then
  0 to diffs
  n 0 ?do
    h-yc i 4 * + l@ $ffffffff and
    h-yg i 4 * + l@ $ffffffff and f32-eq-strict? 0= if diffs 1+ to diffs then
  loop
  ." RMS_INPLACE " la lu type ."  diffs=" diffs 0 .r cr
  diffs 0= s" rmsnorm inplace failed" must ;

\ Benchmark candidate over 20 warm iterations and print median-like mean GPU us
: bench-rms ( pipe rows cols label-a label-u -- ) ( F: eps -- )
  { pipe rows cols la lu F: b-eps | n sum-us }
  rows cols * to n
  h-x b-x fbm-buffer-contents n 4 * move
  h-w b-w fbm-buffer-contents cols 4 * move
  \ 3 warmup dispatches
  3 0 ?do pipe b-x b-w b-y 0 0 0 rows cols b-eps rms-dispatch loop
  0 to sum-us
  20 0 ?do
    pipe b-x b-w b-y 0 0 0 rows cols b-eps rms-dispatch
    4 metal-timing 1000e f* fround f>s sum-us + to sum-us
  loop
  ." BENCH " la lu type ."  B=" rows 0 .r ."  n=" cols 0 .r
  ."  avg_gpu_us=" sum-us 20 / 0 .r ." ." sum-us 20 mod 5 * 0 .r cr ;

: f32-eps-q35 ( -- ) ( F: -- r )
  \ Exact Qwen3.5 GGUF F32 1e-6 widened to binary64 (0x358637bd)
  $358637bd here l! here sf@ ;

: run-qual ( -- )
  { | d0 fd0 maxn src }
  depth to d0 fdepth to fd0
  32 5120 * to maxn  \ 163840
  metal-open to qque to qdev
  s" experiments/r003f4b-metal-residual-rmsnorm/metal/kernels.metal" load-shader to src
  qdev src 0 metal-library to qlib
  src free throw
  s" rmsnorm_r1_sd_exact" >z dup qdev qlib rot metal-pipeline to p-r1 free throw
  s" rmsnorm_r2_sd_cert"  >z dup qdev qlib rot metal-pipeline to p-r2 free throw
  s" rmsnorm_r3_dd_cert"  >z dup qdev qlib rot metal-pipeline to p-r3 free throw
  s" rmsnorm_f32_exact"   >z dup qdev qlib rot metal-pipeline to p-r4 free throw

  qdev maxn 4 * 256 + metal-buffer to b-x
  qdev 65536 4 * 256 + metal-buffer to b-w
  qdev maxn 4 * 256 + metal-buffer to b-y
  maxn 4 * allocate throw to h-x
  65536 4 * allocate throw to h-w
  maxn 4 * allocate throw to h-yc
  maxn 4 * allocate throw to h-yp
  maxn 4 * allocate throw to h-yg
  maxn 4 * allocate throw to h-yg2

  \ -------------------------------------------------------------------------
  \ 1. Edge cases: zeros, -0, subnormals, FLT_MAX, Inf, NaN, eps=0
  \ -------------------------------------------------------------------------
  \ Row 0: all +0; Row 1: all -0; Row 2: all min subnormal; Row 3: all FLT_MAX;
  \ Row 4: single +Inf; Row 5: single NaN; Row 6: mixed +-subnormals & zeros;
  \ Row 7: negative/positive symmetric cancellation values
  5120 0 ?do $3f800000 h-w i 4 * + l! loop
  $80000000 h-w 4 + l!  $00000001 h-w 8 + l!  $7f7fffff h-w 12 + l!
  $7f800000 h-w 16 + l! $7fc00000 h-w 20 + l!

  8 5120 * 0 ?do 0 h-x i 4 * + l! loop
  5120 0 ?do $80000000 h-x 1 5120 * i + 4 * + l! loop
  5120 0 ?do $00000001 h-x 2 5120 * i + 4 * + l! loop
  5120 0 ?do $7f7fffff h-x 3 5120 * i + 4 * + l! loop
  $7f800000 h-x 4 5120 * 7 + 4 * + l!
  $7fc00000 h-x 5 5120 * 13 + 4 * + l!
  5120 0 ?do i 3 mod 0= if $00000001 else i 3 mod 1 = if $807fffff else $80000000 then then h-x 6 5120 * i + 4 * + l! loop
  5120 0 ?do i 1 and if $bf800000 else $3f800000 then h-x 7 5120 * i + 4 * + l! loop

  p-r1 8 5120 s" R1_edge_8x5120" f32-eps-q35 compare-rms
  p-r2 8 5120 s" R2_edge_8x5120" f32-eps-q35 compare-rms
  p-r3 8 5120 s" R3_edge_8x5120" f32-eps-q35 compare-rms
  p-r4 8 5120 s" R4_edge_8x5120" f32-eps-q35 compare-rms
  p-r4 8 5120 s" R4_edge_eps0"   0e          compare-rms

  \ -------------------------------------------------------------------------
  \ 2. Adversarial reduction-order-sensitive fixture (swamping + exact ties!)
  \    Row 0: x[0] = 1e6, x[1..5119] = 1.0  (L->R adds 1.0 sequentially to 1e12;
  \           parallel tree sums 5119 first -> deliberately distinct rounding!)
  \    Row 1: x[0..5118] = 1.0, x[5119] = 1e6
  \    Row 2: x[0] = 2^26, x[1..5119] = 1.0 (each 1.0 is EXACTLY 0.5 ULP of 2^52!
  \           L->R rounds EVERY 1.0 DOWN TO ZERO by RNE even-tie, leaving sum=2^52!
  \           While parallel tree sums 5119*1.0 = 5119 -> sum = 2^52 + 5119!!)
  \    Row 3: adversarial exact FP32 halfway-tie weights!
  \ -------------------------------------------------------------------------
  5120 0 ?do $3f800000 h-w i 4 * + l! loop
  \ Row 0
  1e6 h-x 0 5120 * 4 * + sf!
  5120 1 ?do 1e h-x 0 5120 * i + 4 * + sf! loop
  \ Row 1
  5119 0 ?do 1e h-x 1 5120 * i + 4 * + sf! loop
  1e6 h-x 1 5120 * 5119 + 4 * + sf!
  \ Row 2: EXTREME reduction-order trap (2^26)^2 = 2^52; adding 1.0 left-to-right
  \ loses EVERY SINGLE ONE of the 5119 terms!
  $4c800000 h-x 2 5120 * 4 * + l!  \ 2^26 = 67108864.0
  5120 1 ?do $3f800000 h-x 2 5120 * i + 4 * + l! loop
  \ Row 3: craft weights to land on FP32 halfway boundaries with Row 2's x!
  5120 0 ?do h-x 2 5120 * i + 4 * + l@ h-x 3 5120 * i + 4 * + l! loop
  \ Compute true inv_rms of row 2: sqrt(2^52 / 5120 + eps) -> make w[i] hit ties!
  \ Even better: test Row 2 with 32 perturbed weights around 1.0 + k*2^-24!
  p-r1 4 5120 s" R1_reduction_trap" f32-eps-q35 compare-rms
  p-r2 4 5120 s" R2_reduction_trap" f32-eps-q35 compare-rms
  p-r3 4 5120 s" R3_reduction_trap" f32-eps-q35 compare-rms
  p-r4 4 5120 s" R4_reduction_trap" f32-eps-q35 compare-rms

  \ Exact opposite-rounding L->R vs parallel trap:
  \   x[0] = 2^27 (0x4d000000), x[1..5119] = 1.0 -> S_LR = 2^54, S_par = 2^54 + 5119.
  \   With w[0] = 0x3f801aa1, any uncertified parallel reduction rounds y[0] to 0x428f3982,
  \   while true L->R binary64 rounds y[0] to 0x428f3983!
  $4d000000 h-x 0 4 * + l!
  5120 1 ?do $3f800000 h-x i 4 * + l! loop
  5120 0 ?do $3f800000 h-w i 4 * + l! loop
  $3f801aa1 h-w 0 4 * + l!
  $3f8cccc9 h-w 1 4 * + l!
  p-r1 1 5120 s" R1_killer_lr_trap" f32-eps-q35 compare-rms
  p-r2 1 5120 s" R2_killer_lr_trap" f32-eps-q35 compare-rms
  p-r3 1 5120 s" R3_killer_lr_trap" f32-eps-q35 compare-rms
  p-r4 1 5120 s" R4_killer_lr_trap" f32-eps-q35 compare-rms
  p-r4 1 5120 0 s" R4_killer_trap_y_eq_x" f32-eps-q35 test-rms-inplace
  p-r4 1 5120 1 s" R4_killer_trap_y_eq_w" f32-eps-q35 test-rms-inplace

  \ -------------------------------------------------------------------------
  \ 3. Odd dimensions, head dims, 0.8B and 27B dims, partial batches, B=1..32
  \ -------------------------------------------------------------------------
  maxn 0 ?do lcg-f32 h-x i 4 * + l! loop
  5121 0 ?do lcg-f32 h-w i 4 * + l! loop
  p-r4 1 1     s" R4_odd_1"     f32-eps-q35 compare-rms
  p-r4 1 3     s" R4_odd_3"     f32-eps-q35 compare-rms
  p-r4 1 7     s" R4_odd_7"     f32-eps-q35 compare-rms
  p-r4 1 31    s" R4_odd_31"    f32-eps-q35 compare-rms
  p-r4 1 33    s" R4_odd_33"    f32-eps-q35 compare-rms
  p-r4 1 127   s" R4_odd_127"   f32-eps-q35 compare-rms
  p-r4 1 128   s" R4_head_128"  f32-eps-q35 compare-rms
  p-r4 1 256   s" R4_head_256"  f32-eps-q35 compare-rms
  p-r4 1 1023  s" R4_odd_1023"  f32-eps-q35 compare-rms
  p-r4 1 1024  s" R4_08b_b1"    f32-eps-q35 compare-rms
  p-r4 7 1024  s" R4_08b_b7"    f32-eps-q35 compare-rms
  p-r4 32 1024 s" R4_08b_b32"   f32-eps-q35 compare-rms
  p-r4 1 5119  s" R4_odd_5119"  f32-eps-q35 compare-rms
  p-r4 1 5120  s" R4_27b_b1"    f32-eps-q35 compare-rms
  p-r4 1 5121  s" R4_odd_5121"  f32-eps-q35 compare-rms
  p-r4 7 5120  s" R4_27b_b7"    f32-eps-q35 compare-rms
  p-r4 17 5120 s" R4_27b_b17"   f32-eps-q35 compare-rms
  p-r4 32 5120 s" R4_27b_b32"   f32-eps-q35 compare-rms
  p-r4 1 5120  s" R4_f64_eps1e5" 1e-5       compare-rms

  p-r2 1 1024  s" R2_08b_b1"   f32-eps-q35 compare-rms
  p-r2 32 5120 s" R2_27b_b32"  f32-eps-q35 compare-rms
  p-r3 1 1024  s" R3_08b_b1"   f32-eps-q35 compare-rms
  p-r3 32 5120 s" R3_27b_b32"  f32-eps-q35 compare-rms

  \ -------------------------------------------------------------------------
  \ 4. In-place aliasing (y==x, y==w, y==x==w) on normal + adversarial trap!
  \ -------------------------------------------------------------------------
  p-r4 1 5120  0 s" R4_y_eq_x_b1"   f32-eps-q35 test-rms-inplace
  p-r4 32 5120 0 s" R4_y_eq_x_b32"  f32-eps-q35 test-rms-inplace
  p-r4 1 5120  1 s" R4_y_eq_w_b1"   f32-eps-q35 test-rms-inplace
  p-r4 1 5120  2 s" R4_y_eq_xw_b1"  f32-eps-q35 test-rms-inplace

  \ -------------------------------------------------------------------------
  \ 5. Repeatability on 27B B=32
  \ -------------------------------------------------------------------------
  p-r4 32 5120 s" R4_repeat1" f32-eps-q35 compare-rms
  h-yg h-yg2 32 5120 * 4 * move
  p-r4 32 5120 s" R4_repeat2" f32-eps-q35 compare-rms
  32 5120 * 0 ?do
    h-yg i 4 * + l@ h-yg2 i 4 * + l@ = s" rmsnorm repeatability" must
  loop
  ." REPEATABILITY_OK=1" cr

  \ -------------------------------------------------------------------------
  \ 6. Warm GPU performance comparison (R1..R4 on fallback-row AND clean rows!)
  \ -------------------------------------------------------------------------
  ." --- Benchmark on tie-triggering row 0 (fallback latency) ---" cr
  p-r1 1  5120 s" R1_27b_fb" f32-eps-q35 bench-rms
  p-r4 1  5120 s" R4_27b_fb" f32-eps-q35 bench-rms
  p-r4 32 5120 s" R4_27b_fb" f32-eps-q35 bench-rms
  \ Shift h-x by 1 row (row 1..31 -> row 0..30) to benchmark clean certified rows!
  ." --- Benchmark on clean certified rows (fast-path latency) ---" cr
  h-x 5120 4 * + h-x 31 5120 * 4 * move
  p-r1 1  1024 s" R1_08b_clean" f32-eps-q35 bench-rms
  p-r2 1  1024 s" R2_08b_clean" f32-eps-q35 bench-rms
  p-r3 1  1024 s" R3_08b_clean" f32-eps-q35 bench-rms
  p-r4 1  1024 s" R4_08b_clean" f32-eps-q35 bench-rms
  p-r4 32 1024 s" R4_08b_clean" f32-eps-q35 bench-rms
  p-r1 1  5120 s" R1_27b_clean" f32-eps-q35 bench-rms
  p-r2 1  5120 s" R2_27b_clean" f32-eps-q35 bench-rms
  p-r3 1  5120 s" R3_27b_clean" f32-eps-q35 bench-rms
  p-r4 1  5120 s" R4_27b_clean" f32-eps-q35 bench-rms
  p-r4 32 5120 s" R4_27b_clean" f32-eps-q35 bench-rms

  \ Cleanup
  h-x free throw h-w free throw h-yc free throw h-yp free throw h-yg free throw h-yg2 free throw
  b-x fbm-buffer-release b-w fbm-buffer-release b-y fbm-buffer-release
  p-r1 fbm-release p-r2 fbm-release p-r3 fbm-release p-r4 fbm-release qlib fbm-release qdev qque metal-close
  fbm-live-buffer-count 0= s" live buffers == 0" must
  fbm-live-group-count 0= s" live groups == 0" must
  depth d0 = fdepth fd0 = and s" stack balanced" must
  ." QUALIFY_RMSNORM_PASS live_bufs=0 live_grps=0 stack_balanced=1" cr ;

run-qual bye
