\ FORTHBrain 009I.6.R — independent adversarial fixture runner (009I.6.R).
\
\ Written for the independent verification assignment; it does not reuse the
\ 009I.6 probe's fixtures. It executes the same production-bound native words
\ (`rms-norm-f32-forth-neon`, `silu-mul-f32-forth-neon`, `pool-silu-mul`,
\ `sigmoid-mul-f32-forth-neon`, `pool-sigmoid-mul`, `vec-add-f32-forth-neon`,
\ `pool-vec-add`) on caller-supplied binary fixtures and writes the raw outputs.
\
\ Environment:
\   FB_ADV_IN   input case file
\   FB_ADV_OUT  output file
\   FB_ADV_NW   worker count for the pooled variants (1 = pool inactive)
\
\ Input record : u32 op (0 rmsnorm, 1 silu-mul, 2 sigmoid-mul, 3 vec-add), u32 n,
\                f64 eps, n x f32 a, n x f32 b.
\ Output record: u32 op, u32 n, n x f32 serial-native, n x f32 pooled-native.
\ Every output buffer is surrounded by 64-byte $A5 guard regions.
\
\ Data stack: top-level script (no exported words). FP stack: balanced at exit.

require ../../../forthbrain.fs
require ../../../src/nn-ops.fs
require ../../../src/parallel-gemv-q4_0-q8_0.fs
require ../../../src/elementwise-native.fs

64 constant GUARD_SZ
$A5 constant GUARD_BYTE

: guard-bad ( addr n -- bad )
  { a n } 0 { b }
  n 0 ?do a i + c@ GUARD_BYTE <> if b 1+ to b then loop b ;

Create in-buf 1024 allot  Variable in-len 0 in-len !
Create out-buf 1024 allot Variable out-len 0 out-len !
: env-store ( a u buf len-var -- )
  { a u b lv }
  u 1024 > if s" 009I6R_ADV: path too long" exception throw then
  u lv !  a b u move ;

s" FB_ADV_IN"  getenv in-buf  in-len  env-store
s" FB_ADV_OUT" getenv out-buf out-len env-store
: env-nw ( -- n )
  s" FB_ADV_NW" getenv 0 0 2swap >number nip 0= if d>s else 2drop 8 then ;
env-nw Value adv-nw

in-buf in-len @ r/o open-file throw Value adv-fd
adv-fd file-size throw d>s Value fsize
fsize allocate throw Value buf
buf fsize adv-fd read-file throw drop
adv-fd close-file throw
out-buf out-len @ w/o create-file throw Value ofd

: adv-pool-start ( -- )
  adv-nw 1 > if adv-nw 30000 pool-set-spin pool-init then ;
adv-pool-start

: run-case ( off -- off' )
  { off | op n pa pb osraw opraw os opb hb }
  buf off + l@ to op
  buf off + 4 + l@ to n
  buf off + 8 + f@ { F: eps }
  buf off + 16 + to pa
  buf off + 16 + n 4 * + to pb
  n 4 * GUARD_SZ 2 * + allocate throw to osraw
  n 4 * GUARD_SZ 2 * + allocate throw to opraw
  osraw n 4 * GUARD_SZ 2 * + GUARD_BYTE fill
  opraw n 4 * GUARD_SZ 2 * + GUARD_BYTE fill
  osraw GUARD_SZ + to os
  opraw GUARD_SZ + to opb
  depth { d0 } fdepth { fd0 }
  op case
    0 of pa pb os  n eps fdup rms-norm-f32-forth-neon
         pa pb opb n      rms-norm-f32-forth-neon endof
    1 of pa pb os  n silu-mul-f32-forth-neon
         pa pb opb n pool-silu-mul            endof
    2 of pa pb os  n sigmoid-mul-f32-forth-neon
         pa pb opb n pool-sigmoid-mul         endof
    3 of pa pb os  n vec-add-f32-forth-neon
         pa pb opb n pool-vec-add             endof
  endcase
  depth d0 <> fdepth fd0 <> or if s" 009I6R_ADV_STACK_FAIL" exception throw then
  osraw GUARD_SZ guard-bad  osraw GUARD_SZ + n 4 * + GUARD_SZ guard-bad +
  opraw GUARD_SZ guard-bad  opraw GUARD_SZ + n 4 * + GUARD_SZ guard-bad + + to hb
  8 allocate throw { hdr }
  op hdr l!  n hdr 4 + l!
  hdr 8 ofd write-file throw
  os  n 4 * ofd write-file throw
  opb n 4 * ofd write-file throw
  hdr free throw
  ." ADV_CASE op=" op . ."  n=" n . ."  guard_bad=" hb . cr
  outfile-id flush-file drop
  osraw free throw opraw free throw
  off 16 + n 8 * + ;

: run-all ( -- )
  0 { off }
  begin
    off fsize < while
    off run-case to off
  repeat ;

run-all
ofd close-file throw
buf free throw
: adv-pool-stop ( -- ) pool-active @ if pool-destroy then ;
adv-pool-stop
: adv-top-check ( -- )
  depth 0= fdepth 0= and 0= if
    ." ADV_TOP depth=" depth . ." fdepth=" fdepth . cr
    s" 009I6R_ADV_TOP_STACK_FAIL" exception throw
  then ;
adv-top-check
." ADV_RUN_DONE nw=" adv-nw . cr bye
