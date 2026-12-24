\ R003.G.2B — durable unit qualification for q8opt selector, dispatch
\ policy, fallback, counters, kernel numerical parity, and resource cleanup.
require ../../../forthbrain.fs
require ../../../src/qwen35-model.fs
require metal-backend-q8opt.fs

: must ( flag a u -- )
  { fl ma mu } fl 0= if ." FAIL: " ma mu type cr 1 (bye) then ;

0 Value u-dev 0 Value u-q 0 Value u-lib 0 Value u-src
0 Value u-p-b1 0 Value u-p-s32 0 Value u-p-r2 0 Value u-p-r4b4
0 Value u-p-r4b8 0 Value u-p-u16
0 Value u-wb 0 Value u-xb 0 Value u-yb
0 Value u-wh 0 Value u-xh 0 Value u-y1 0 Value u-y2
Create u-hs 3 cells allot
Create u-os 3 cells allot
Create u-ps 16 allot

: fill-ext ( addr bytes w? -- )
  { addr bytes w? | blks p }
  bytes 34 / to blks
  blks 0 ?do
    addr i 34 * + to p
    i w? if 1 else 2 then + 3 and case
      0 of $3800 p w! endof
      1 of $BC00 p w! endof
      2 of $0400 p w! endof
      3 of $0000 p w! endof
    endcase
    32 0 ?do -128 p 2 + i + c! loop
  loop ;

: u-run ( pipe gx gy tx B M K dst -- )
  { lpipe lgx lgy ltx B M K dst | wb xb yb }
  K 5 rshift 34 * M * to wb
  K 5 rshift 34 * B * to xb
  B M * 4 * to yb
  u-wh u-wb fbm-buffer-contents wb move
  u-xh u-xb fbm-buffer-contents xb move
  u-yb fbm-buffer-contents yb 0 fill
  u-wb u-hs 0 cells + ! u-xb u-hs 1 cells + ! u-yb u-hs 2 cells + !
  0 u-os 0 cells + ! 0 u-os 1 cells + ! 0 u-os 2 cells + !
  u-ps 16 0 fill B u-ps l! M u-ps 4 + l! K u-ps 8 + l!
  u-q lpipe u-hs u-os 3 u-ps 16 lgx lgy 1 ltx 1 1 metal-dispatch-offsets
  u-yb fbm-buffer-contents dst yb move ;

: check-exact ( dispatch-kernel M K B -- )
  { M K B | wb xb yb }
  K 5 rshift 34 * M * to wb
  K 5 rshift 34 * B * to xb
  B M * 4 * to yb
  u-wh wb true fill-ext
  u-xh xb false fill-ext
  u-p-b1 M B 64 B M K u-y1 u-run
  \ dispatch selection with q8opt active
  MT-KERN-Q8OPT mt-kernel-id !
  B M K mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe lgx lgy ltx B M K u-y2 u-run
  u-y1 yb u-y2 yb compare 0= s" q8opt dispatch output mismatch" must ;

: main ( -- )
  depth fdepth { d0 fd0 }
  metal-open to u-q to u-dev
  s" experiments/r003g2b-metal-q8-projection-optimization/metal/kernels.metal" load-shader to u-src
  u-dev u-src 0 metal-library to u-lib
  u-dev u-lib s" q8_0_projection_fused2"             >z dup >r metal-pipeline to u-p-b1  r> free throw
  u-dev u-lib s" q8_0_projection_fused2_s32_r1"      >z dup >r metal-pipeline to u-p-s32 r> free throw
  u-dev u-lib s" q8_0_projection_fused2_t8_r2_b8"    >z dup >r metal-pipeline to u-p-r2  r> free throw
  u-dev u-lib s" q8_0_projection_fused2_t8_r4_b4"    >z dup >r metal-pipeline to u-p-r4b4 r> free throw
  u-dev u-lib s" q8_0_projection_fused2_t8_r4_b8"    >z dup >r metal-pipeline to u-p-r4b8 r> free throw
  u-dev u-lib s" q8_0_projection_fused2_s32_r1_u16"  >z dup >r metal-pipeline to u-p-u16 r> free throw

  \ Install production pipeline handles for dispatch unit inspection.
  u-p-s32 to mt-pipeline-opt-mv
  u-p-r2 to mt-pipeline-opt-mm2
  u-p-r4b4 to mt-pipeline-opt-mm4
  u-p-u16 to mt-pipeline-opt-mv16
  u-p-r4b8 to mt-pipeline-opt-mm8
  u-p-b1 to mt-pipeline
  \ Set kernel-id variable through environment-like selector words (no device open).
  1 mt-ready !
  MT-KERN-Q8OPT mt-kernel-id !
  metal-kernel$ s" q8opt" str= s" kernel$ q8opt" must
  metal-q8-decode$ s" s32_r1_u16" str= s" q8 decode u16" must
  metal-q8-gemm$ s" r4_b8(B32,M>=1024,K>=4096)/r2_b8/r4_b4" str= s" q8 gemm policy" must

  \ Selection policy matrix (B M K -> expected pipeline / geometry).
  1 48 5120 mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe u-p-u16 = lgx 1536 = lgy 1 = ltx 128 = and and and s" B1 u16 policy" must
  2 48 5120 mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe u-p-r2 = lgy 1 = ltx 64 = and and s" B2 r2 policy" must
  4 48 5120 mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe u-p-r4b4 = lgy 1 = ltx 64 = and and s" B4 r4b4 policy" must
  19 48 5120 mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe u-p-r4b4 = lgy 5 = ltx 64 = and and s" B19 partial r4b4 policy" must
  32 5120 6144 mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe u-p-r4b8 = lgy 4 = ltx 64 = and and s" B32 large r4b8 policy" must
  32 48 5120 mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe u-p-r4b4 = lgy 8 = ltx 64 = and and s" B32 tiny r4b4 policy" must
  32 6144 1024 mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe u-p-r4b4 = lgy 8 = ltx 64 = and and s" 08b K1024 r4b4 policy" must

  \ Fallback when optimized pipelines are unavailable.
  mt-q8opt-decode-calls @ { d_start }
  mt-q8opt-r4b8-calls @ { g_start }
  mt-q8opt-fallbacks @ { f_start }
  0 to mt-pipeline-opt-mv16
  1 48 5120 mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe u-p-s32 = ltx 128 = and s" decode fallback pipeline" must
  mt-q8opt-fallbacks @ f_start - 1 = s" decode fallback counter" must
  u-p-u16 to mt-pipeline-opt-mv16
  0 to mt-pipeline-opt-mm8
  32 5120 6144 mt-select-dispatch-k { lpipe lgx lgy ltx }
  lpipe u-p-r4b4 = ltx 64 = and s" gemm fallback pipeline" must
  mt-q8opt-fallbacks @ f_start - 2 = s" gemm fallback counter" must
  u-p-r4b8 to mt-pipeline-opt-mm8

  \ Selector switching and execution identity sensitivity.
  metal-use-opt   metal-kernel$ s" opt"   str= s" selector opt" must
  mt-exec-id { id-opt }
  metal-use-q8opt metal-kernel$ s" q8opt" str= s" selector q8opt" must
  mt-exec-id { id-q8 }
  id-opt id-q8 <> s" exec-id selector switch" must
  metal-q8-decode$ s" s32_r1_u16" str= s" effective decode after switch" must

  \ Numeric parity through actual q8opt dispatch (u16 decode, r4_b8 prefill).
  u-dev 48 288 32 / 34 * * metal-buffer to u-wb
  u-dev 32 288 32 / 34 * * metal-buffer to u-xb
  u-dev 32 48 4 * *        metal-buffer to u-yb
  48 288 32 / 34 * * allocate throw to u-wh
  32 288 32 / 34 * * allocate throw to u-xh
  32 48 4 * * allocate throw to u-y1
  32 48 4 * * allocate throw to u-y2
  48 288 1 check-exact
  48 288 32 check-exact
  16 544 32 check-exact
  30 992 1 check-exact
  ." UNITS_SELECTED=" metal-kernel$ type
  ."  counters d=" mt-q8opt-decode-calls @ .
  ." r2=" mt-q8opt-r2b8-calls @ .
  ." r4b4=" mt-q8opt-r4b4-calls @ .
  ." r4b8=" mt-q8opt-r4b8-calls @ .
  ." fb=" mt-q8opt-fallbacks @ . cr

  u-wb fbm-buffer-release u-xb fbm-buffer-release u-yb fbm-buffer-release
  u-wh free throw u-xh free throw u-y1 free throw u-y2 free throw
  u-p-b1 fbm-release u-p-s32 fbm-release u-p-r2 fbm-release
  u-p-r4b4 fbm-release u-p-r4b8 fbm-release u-p-u16 fbm-release
  u-lib fbm-release u-src free throw u-dev u-q metal-close
  0 mt-ready !
  0 to mt-pipeline-opt-mv 0 to mt-pipeline-opt-mm2 0 to mt-pipeline-opt-mm4
  0 to mt-pipeline-opt-mv16 0 to mt-pipeline-opt-mm8 0 to mt-pipeline
  fbm-live-buffer-count 0= s" live buffers leaked" must
  fbm-live-group-count 0= s" live groups leaked" must
  depth d0 = fdepth fd0 = and s" stack imbalance" must
  ." PASS qualify-q8opt-units live_bufs=0 live_grps=0 depth=0 fdepth=0" cr ;

main bye
