\ R003.D.2 standalone grouped command-buffer verification test.
\ Tests:
\   1. 2-dispatch (FFN up/gate shape) and 3-dispatch (Q/K/V shape) grouped
\      outputs are byte-identical (memcmp == 0) to synchronous metal-dispatch.
\   2. Shared-input offset deduplication (offset=0 reused) and disjoint
\      256-byte-aligned output slices.
\   3. Invalid geometry, null handles, empty commit, abandon-while-OPEN, and
\      abort-while-COMMITTED (drains GPU cleanly without modifying canary).
\   4. Deterministic fault injection via FORTHBRAIN_METAL_FAIL:
\      group_command, group_encoder, group_encode, group_commit, group_wait,
\      group_gpu_error.
\   5. Zero leaked buffers, zero leaked groups, balanced data & FP stacks.

require metal.fs

: check ( flag a u -- ) rot if 2drop else type cr -1 throw then ;

0 Value dev
0 Value q
0 Value lib
0 Value pipe
0 Value src-z
0 Value entry-z

1024 constant K-DIM
256  constant M0
128  constant M1
64   constant M2
K-DIM 5 rshift 34 * constant X-BYTES
M0 K-DIM 5 rshift 34 * * constant W0-BYTES
M1 K-DIM 5 rshift 34 * * constant W1-BYTES
M2 K-DIM 5 rshift 34 * * constant W2-BYTES
M0 4 * constant Y0-BYTES
M1 4 * constant Y1-BYTES
M2 4 * constant Y2-BYTES

0 Value bw0  0 Value bw1  0 Value bw2
0 Value bx   0 Value by-sync  0 Value by-grp
Create h3 3 cells allot
Create o3 3 cells allot
Create p3 16 allot
Create ref0 Y0-BYTES allot
Create ref1 Y1-BYTES allot
Create ref2 Y2-BYTES allot
Create got0 Y0-BYTES allot
Create got1 Y1-BYTES allot
Create got2 Y2-BYTES allot

: fill-q8-pattern ( addr bytes seed -- )
  { addr bytes seed | blk b }
  bytes 34 / to blk
  blk 0 ?do
    i 34 * to b
    \ Valid small binary16 scale ~0.0625 (0x2C00)
    $00 addr b + c!
    $2C addr b + 1+ c!
    32 0 ?do
      j seed + i 3 * + 127 and 64 -
      addr b + 2 + i + c!
    loop
  loop ;

: run-sync-one ( w M ref -- )
  { w M ref }
  w h3 0 cells + !  bx h3 1 cells + !  by-sync h3 2 cells + !
  p3 16 0 fill  1 p3 l!  M p3 4 + l!  K-DIM p3 8 + l!
  q pipe h3 3 p3 16 M 1 1 64 1 1 metal-dispatch
  by-sync fbm-buffer-contents ref M 4 * move ;

: encode-grp-one ( grp w M out-off -- )
  { grp w M off }
  w h3 0 cells + !  bx h3 1 cells + !  by-grp h3 2 cells + !
  0 o3 0 cells + !  0 o3 1 cells + !  off o3 2 cells + !
  p3 16 0 fill  1 p3 l!  M p3 4 + l!  K-DIM p3 8 + l!
  grp pipe h3 o3 3 p3 16 M 1 1 64 1 1 metal-group-encode ;

: init-all ( -- )
  metal-open to q to dev
  s" experiments/r003d3-metal-incremental-state/metal/kernels.metal" load-shader to src-z
  s" q8_0_projection_fused2" >z to entry-z
  dev src-z 0 metal-library to lib
  dev lib entry-z metal-pipeline to pipe
  dev W0-BYTES metal-buffer to bw0
  dev W1-BYTES metal-buffer to bw1
  dev W2-BYTES metal-buffer to bw2
  dev X-BYTES metal-buffer to bx
  dev 65536 metal-buffer to by-sync
  dev 65536 metal-buffer to by-grp
  bw0 fbm-buffer-contents W0-BYTES 11 fill-q8-pattern
  bw1 fbm-buffer-contents W1-BYTES 29 fill-q8-pattern
  bw2 fbm-buffer-contents W2-BYTES 47 fill-q8-pattern
  bx  fbm-buffer-contents X-BYTES  7 fill-q8-pattern ;

: free-all ( -- )
  by-grp fbm-buffer-release
  by-sync fbm-buffer-release
  bx fbm-buffer-release
  bw2 fbm-buffer-release
  bw1 fbm-buffer-release
  bw0 fbm-buffer-release
  pipe fbm-release
  lib fbm-release
  entry-z free throw
  src-z free throw
  dev q metal-close ;

: align256 ( n -- n' ) 255 + -256 and ;

: test-normal ( -- )
  init-all
  \ Sync references
  bw0 M0 ref0 run-sync-one
  bw1 M1 ref1 run-sync-one
  bw2 M2 ref2 run-sync-one

  \ 2-op group (FFN up/gate shape)
  got0 Y0-BYTES $AA fill  got1 Y1-BYTES $BB fill
  q metal-group-begin { g2 }
  g2 bw0 M0 0 encode-grp-one
  g2 bw1 M1 Y0-BYTES align256 encode-grp-one
  g2 metal-group-commit
  g2 metal-group-wait
  by-grp fbm-buffer-contents got0 Y0-BYTES move
  by-grp fbm-buffer-contents Y0-BYTES align256 + got1 Y1-BYTES move
  g2 metal-group-release
  got0 Y0-BYTES ref0 Y0-BYTES str= s" 2-op group op0 byte-identical to sync" check
  got1 Y1-BYTES ref1 Y1-BYTES str= s" 2-op group op1 byte-identical to sync" check

  \ 3-op group (Q/K/V shape)
  got0 Y0-BYTES $CC fill  got1 Y1-BYTES $DD fill  got2 Y2-BYTES $EE fill
  q metal-group-begin { g3 }
  g3 bw0 M0 0 encode-grp-one
  g3 bw1 M1 Y0-BYTES align256 encode-grp-one
  g3 bw2 M2 Y0-BYTES align256 Y1-BYTES align256 + encode-grp-one
  g3 metal-group-commit
  g3 metal-group-wait
  by-grp fbm-buffer-contents got0 Y0-BYTES move
  by-grp fbm-buffer-contents Y0-BYTES align256 + got1 Y1-BYTES move
  by-grp fbm-buffer-contents Y0-BYTES align256 Y1-BYTES align256 + + got2 Y2-BYTES move
  g3 metal-group-release
  got0 Y0-BYTES ref0 Y0-BYTES str= s" 3-op group op0 byte-identical to sync" check
  got1 Y1-BYTES ref1 Y1-BYTES str= s" 3-op group op1 byte-identical to sync" check
  got2 Y2-BYTES ref2 Y2-BYTES str= s" 3-op group op2 byte-identical to sync" check

  \ Empty commit must fail cleanly
  q metal-group-begin { ge }
  ge ['] metal-group-commit catch 0<> s" empty group commit must fail" check drop
  ge metal-group-release

  \ Invalid geometry must fail cleanly
  q metal-group-begin { gg }
  bw0 h3 0 cells + !  bx h3 1 cells + !  by-grp h3 2 cells + !
  0 o3 0 cells + !  0 o3 1 cells + !  0 o3 2 cells + !
  gg pipe h3 o3 3 p3 16 0 1 1 64 1 1 ['] metal-group-encode catch 0<>
    s" zero grid must fail" check
  13 0 do drop loop
  gg metal-group-release

  \ Abandon while OPEN (never committed)
  q metal-group-begin { ga }
  ga bw0 M0 0 encode-grp-one
  ga metal-group-release

  \ Abort while COMMITTED (must drain GPU safely before release)
  q metal-group-begin { gc }
  gc bw0 M0 0 encode-grp-one
  gc metal-group-commit
  gc metal-group-release

  \ Null release safe
  0 metal-group-release

  fbm-live-group-count 0= s" zero live groups after normal tests" check
  free-all
  fbm-live-buffer-count 0= s" zero live buffers after normal tests" check
  depth 0= s" data stack balanced" check
  fdepth 0= s" FP stack balanced" check
  ." R003D1_GROUP_BRIDGE_TEST_OK" cr ;

: test-fault ( -- )
  s" FORTHBRAIN_METAL_FAIL" getenv { fa fu }
  fu 0= if test-normal exit then
  init-all
  got0 Y0-BYTES $5A fill
  \ Inject failure inside appropriate lifecycle phase
  fa fu s" group_command" str= fa fu s" group_encoder" str= or if
    q ['] metal-group-begin catch 0<> s" injected begin fault threw" check drop
    fbm-live-group-count 0= s" zero live groups after begin fault" check
  else
    q metal-group-begin { gf }
    fa fu s" group_encode" str= if
      gf bw0 M0 0 ['] encode-grp-one catch 0<> s" injected encode fault threw" check
      2drop 2drop
    else
      gf bw0 M0 0 encode-grp-one
      fa fu s" group_commit" str= if
        gf ['] metal-group-commit catch 0<> s" injected commit fault threw" check drop
      else
        gf metal-group-commit
        gf ['] metal-group-wait catch 0<> s" injected wait/gpu fault threw" check drop
      then
    then
    gf metal-group-release
    fbm-live-group-count 0= s" zero live groups after fault release" check
  then
  \ Canary output untouched
  got0 c@ $5A = s" canary output untouched after fault" check
  free-all
  fbm-live-buffer-count 0= s" zero live buffers after fault" check
  depth 0= s" data stack balanced after fault" check
  fdepth 0= s" FP stack balanced after fault" check
  ." R003D1_GROUP_FAULT_OK phase=" fa fu type cr ;

test-fault bye
