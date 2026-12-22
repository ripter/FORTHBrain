\ R003.F.4A Milestone 6 — Standalone Foundation Test for `metal-exec-graph.fs`.
\ Verifies:
\   1. Synthetic 6-op GPU-resident FFN chain (1 cmd buffer, 1 sync wait, 4 minimal barriers)
\      matches CPU reference bit-for-bit across B=1 and B=4.
\   2. Two independent `gx-ctx` instances sharing one MTLDevice and read-only weights
\      execute cleanly with zero cross-context aliasing and zero leaks.
\   3. Targeted `gx-obs` (exact capture, zero logit change) and `gx-int` (verified applied).
\   4. Optional fault injection via FORTHBRAIN_METAL_FAIL (passes clean abort + 0 leaks).
require ../../../forthbrain.fs
require metal.fs
s" apple-arm64" backend-load drop
require ../../../src/elementwise-native.fs
require metal-exec-graph.fs

: must ( flag ma mu -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

0 Value dev  0 Value lib
0 Value p-q8mv  0 Value p-q8mm4  0 Value p-silu  0 Value p-q8q
0 Value bw-up  0 Value bw-gate  0 Value bw-down
0 Value hw-up  0 Value hw-gate  0 Value hw-down
0 Value hx1  0 Value hx2  0 Value hq8  0 Value hup  0 Value hgate  0 Value hsw  0 Value hsq8
0 Value hy-cpu  0 Value hy-g1  0 Value hy-g2  0 Value hsw-cpu

64 constant D
128 constant FF
4 constant MAXB

Variable seed 42 seed !
: lcg ( -- u ) seed @ 1664525 * 1013904223 + $ffffffff and dup seed ! ;
: fill-q8 ( addr M K -- )
  { a M K | nb }
  M K 5 rshift 34 * * to nb
  nb 34 / 0 ?do
    \ Small positive fp16 scale 0x2c00 (0.0625)
    a i 34 * + $2c00 swap u16!
    32 0 ?do lcg 24 rshift 63 - a j 34 * + 2 + i + c! loop
  loop ;
: fill-f32 ( addr n -- )
  { a n }
  n 0 ?do lcg 22 rshift 512 - s>f 256e f/ a i 4 * + sf! loop ;

\ Host CPU FFN reference (exact same Q8_0 fused2 + NEON SiLU + NEON Q8_0 quant)
: cpu-ffn ( hx hy B -- )
  { hx hy B | rb-d rb-f }
  D 5 rshift 34 * to rb-d
  FF 5 rshift 34 * to rb-f
  B 0 ?do
    hx i D * 4 * +  hq8 i rb-d * +  D quantize-f32>q8_0-forth-neon
    hw-up   hq8 i rb-d * +  hup   i FF * 4 * +  FF D  gemv-q8_0-q8_0-forth-fused2
    hw-gate hq8 i rb-d * +  hgate i FF * 4 * +  FF D  gemv-q8_0-q8_0-forth-fused2
    hgate i FF * 4 * +  hup i FF * 4 * +  hsw i FF * 4 * +  FF silu-mul-f32-forth-neon
    hsw i FF * 4 * +  hsq8 i rb-f * +  FF quantize-f32>q8_0-forth-neon
    hw-down hsq8 i rb-f * +  hy i D * 4 * +  D FF gemv-q8_0-q8_0-forth-fused2
  loop ;

: run-gpu-ffn-chain ( ctx hx hy B split? -- )
  { ctx hx hy B split? | pipe gx gy tx rb-d rb-f }
  B 1 = if p-q8mv to pipe else p-q8mm4 to pipe then
  D 5 rshift 34 * to rb-d
  FF 5 rshift 34 * to rb-f
  ctx GX-SLOT-IN-Q8     B rb-d * gx-ensure-slot
  ctx GX-SLOT-UP        B FF * 4 * gx-ensure-slot
  ctx GX-SLOT-GATE      B FF * 4 * gx-ensure-slot
  ctx GX-SLOT-SWIGLU    B FF * 4 * gx-ensure-slot
  ctx GX-SLOT-SWIGLU-Q8 B rb-f * gx-ensure-slot
  ctx GX-SLOT-OUT       B D * 4 * gx-ensure-slot
  ctx GX-SLOT-IN-F32 hx B D * 4 * gx-upload-slot
  ctx 12 gx-begin
  ctx p-q8q GX-SLOT-IN-F32 GX-SLOT-IN-Q8 B D * gx-rec-quant-q8
  B 1 = if
    ctx pipe FF 32 * 1 128 bw-up   0 GX-SLOT-IN-Q8 GX-SLOT-UP   B FF D gx-rec-q8-proj
    ctx pipe FF 32 * 1 128 bw-gate 0 GX-SLOT-IN-Q8 GX-SLOT-GATE B FF D gx-rec-q8-proj
  else
    ctx pipe FF 31 + 32 / 64 * B 3 + 4 / 64 bw-up   0 GX-SLOT-IN-Q8 GX-SLOT-UP   B FF D gx-rec-q8-proj
    ctx pipe FF 31 + 32 / 64 * B 3 + 4 / 64 bw-gate 0 GX-SLOT-IN-Q8 GX-SLOT-GATE B FF D gx-rec-q8-proj
  then
  ctx p-silu GX-SLOT-GATE GX-SLOT-UP GX-SLOT-SWIGLU B FF * gx-rec-silu-mul
  split? if
    ctx gx-sync
    ctx 0 0 gx-obs-matches? if
      ctx GX-SLOT-SWIGLU B FF * gx-obs-capture
    then
    ctx 0 0 gx-int-matches? if
      ctx GX-SLOT-SWIGLU B FF * gx-obs-capture
      ctx ctx GX-OFF-OBS-BUF + @ B FF * gx-apply-int
      ctx GX-SLOT-SWIGLU ctx GX-OFF-OBS-BUF + @ B FF * 4 * gx-upload-slot
    then
    ctx 12 gx-begin
  then
  ctx p-q8q GX-SLOT-SWIGLU GX-SLOT-SWIGLU-Q8 B FF * gx-rec-quant-q8
  B 1 = if
    ctx pipe D 32 * 1 128 bw-down 0 GX-SLOT-SWIGLU-Q8 GX-SLOT-OUT B D FF gx-rec-q8-proj
  else
    ctx pipe D 31 + 32 / 64 * B 3 + 4 / 64 bw-down 0 GX-SLOT-SWIGLU-Q8 GX-SLOT-OUT B D FF gx-rec-q8-proj
  then
  ctx gx-sync
  ctx GX-SLOT-OUT hy B D * 4 * gx-download-slot ;

: diff-f32 ( a b n -- ndiffs )
  { a b n | nd } 0 to nd
  n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

: init-fixtures ( -- )
  { | src }
  metal-open drop to dev
  s" experiments/r003f4a-metal-execution-graph/metal/kernels.metal" load-shader to src
  dev src 0 metal-library to lib  src free throw
  s" q8_0_projection_fused2_s32_r1"   >z dup dev lib rot metal-pipeline to p-q8mv  free throw
  s" q8_0_projection_fused2_t8_r4_b4" >z dup dev lib rot metal-pipeline to p-q8mm4 free throw
  s" silu_mul_f32_exact"              >z dup dev lib rot metal-pipeline to p-silu  free throw
  s" quantize_f32_q8_0_exact"         >z dup dev lib rot metal-pipeline to p-q8q   free throw
  FF D 5 rshift 34 * * allocate throw to hw-up
  FF D 5 rshift 34 * * allocate throw to hw-gate
  D FF 5 rshift 34 * * allocate throw to hw-down
  hw-up FF D fill-q8  hw-gate FF D fill-q8  hw-down D FF fill-q8
  dev FF D 5 rshift 34 * * metal-buffer to bw-up
  dev FF D 5 rshift 34 * * metal-buffer to bw-gate
  dev D FF 5 rshift 34 * * metal-buffer to bw-down
  hw-up   bw-up   fbm-buffer-contents FF D 5 rshift 34 * * move
  hw-gate bw-gate fbm-buffer-contents FF D 5 rshift 34 * * move
  hw-down bw-down fbm-buffer-contents D FF 5 rshift 34 * * move
  MAXB D * 4 * allocate throw to hx1
  MAXB D * 4 * allocate throw to hx2
  MAXB D 5 rshift 34 * * allocate throw to hq8
  MAXB FF * 4 * allocate throw to hup
  MAXB FF * 4 * allocate throw to hgate
  MAXB FF * 4 * allocate throw to hsw
  MAXB FF * 4 * allocate throw to hsw-cpu
  MAXB FF 5 rshift 34 * * allocate throw to hsq8
  MAXB D * 4 * allocate throw to hy-cpu
  MAXB D * 4 * allocate throw to hy-g1
  MAXB D * 4 * allocate throw to hy-g2
  hx1 MAXB D * fill-f32
  hx2 MAXB D * fill-f32 ;

: free-fixtures ( -- )
  bw-up fbm-buffer-release  bw-gate fbm-buffer-release  bw-down fbm-buffer-release
  p-q8mv fbm-release p-q8mm4 fbm-release p-silu fbm-release p-q8q fbm-release
  lib fbm-release dev fbm-release
  hw-up free throw hw-gate free throw hw-down free throw
  hx1 free throw hx2 free throw hq8 free throw hup free throw hgate free throw
  hsw free throw hsw-cpu free throw hsq8 free throw
  hy-cpu free throw hy-g1 free throw hy-g2 free throw ;

: run-fault-mode ( -- )
  { | ctx c }
  dev gx-ctx-create to ctx
  ctx hx1 hy-g1 1 false ['] run-gpu-ffn-chain catch to c
  c if 2drop 2drop drop then
  ctx gx-ctx-destroy
  c 0<> s" fault mode must throw cleanly" must
  ." FAULT_CLEAN_PASS live_bufs=" fbm-live-buffer-count 0 .r
  ."  live_grps=" fbm-live-group-count 0 .r cr ;

: run-tests ( -- )
  { | d0 fd0 c1 c2 faila failu }
  depth to d0 fdepth to fd0
  s" FORTHBRAIN_METAL_FAIL" getenv to failu to faila
  failu 0> if
    init-fixtures
    run-fault-mode
    free-fixtures
    fbm-live-buffer-count 0= s" fault live bufs 0" must
    fbm-live-group-count 0= s" fault live grps 0" must
    depth d0 = fdepth fd0 = and s" fault stack balanced" must
    exit
  then
  init-fixtures
  dev gx-ctx-create to c1
  dev gx-ctx-create to c2

  \ 1. Single 6-op chain B=1 & B=4: 0 diffs, 4 minimal barriers (not 5!)
  hx1 hy-cpu 1 cpu-ffn
  hsw hsw-cpu FF 4 * move
  c1 gx-stats-reset
  c1 hx1 hy-g1 1 false run-gpu-ffn-chain
  hy-cpu hy-g1 D diff-f32 0= s" B=1 chain bit-exact" must
  c1 GX-OFF-DISPATCHES + @ 6 = s" B=1 6 dispatches" must
  c1 GX-OFF-BARRIERS + @ 4 = s" B=1 exactly 4 minimal barriers" must

  hx1 hy-cpu 4 cpu-ffn
  c1 gx-stats-reset
  c1 hx1 hy-g1 4 false run-gpu-ffn-chain
  hy-cpu hy-g1 4 D * diff-f32 0= s" B=4 chain bit-exact" must
  c1 GX-OFF-BARRIERS + @ 4 = s" B=4 exactly 4 minimal barriers" must

  \ 2. Two independent gx-ctx instances sharing one MTLDevice & weights
  hx1 hy-cpu 1 cpu-ffn
  c1 hx1 hy-g1 1 false run-gpu-ffn-chain
  c2 hx2 hy-g2 1 false run-gpu-ffn-chain
  hy-cpu hy-g1 D diff-f32 0= s" ctx1 non-aliased" must
  hx2 hy-cpu 1 cpu-ffn
  hy-cpu hy-g2 D diff-f32 0= s" ctx2 non-aliased" must

  \ 3. Targeted observation (bit-exact capture, 0 output diff)
  hx1 hy-cpu 1 cpu-ffn
  hsw hsw-cpu FF 4 * move
  c1 0 0 gx-obs-enable
  c1 hx1 hy-g1 1 true run-gpu-ffn-chain
  c1 gx-obs-disable
  hy-cpu hy-g1 D diff-f32 0= s" obs preserves output bit-exactly" must
  c1 GX-OFF-OBS-BUF + @ hsw-cpu FF diff-f32 0= s" obs captures swiglu bit-exactly" must

  \ 4. Targeted intervention (must actually change output!)
  c1 0 0 3 GX-ACT-SET 10000e gx-int-set
  c1 hx1 hy-g2 1 true run-gpu-ffn-chain
  c1 gx-int-clear
  hy-g1 hy-g2 D diff-f32 0> s" int must change output" must
  c1 gx-int-gen 2 = s" int_gen increments on set+clear" must

  \ Cleanup both contexts
  c1 gx-ctx-destroy
  c2 gx-ctx-destroy
  free-fixtures
  fbm-live-buffer-count 0= s" live bufs == 0" must
  fbm-live-group-count 0= s" live grps == 0" must
  depth d0 = fdepth fd0 = and s" stack balanced" must
  ." EXEC_GRAPH_FOUNDATION_PASS barriers=4 dual_ctx=1 obs_exact=1 int_applied=1 live_bufs=0 live_grps=0 stack_balanced=1" cr ;

run-tests bye
