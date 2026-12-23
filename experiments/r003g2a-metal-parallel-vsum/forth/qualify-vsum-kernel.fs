\ R003.G.2A — Forth-level kernel dispatch, stack-balance, and owned-resource
\ qualification for the production output-parallel strict vsum candidate.
\ Uses the archived production metal.fs interop (read-only) and the new
\ assembled production shader. Frozen fixture: B=2, nh=4, nkv=2, hd=80
\ (tail dims, partial workgroup), slot0=5, stride=16, cap=16.
require ../../../forthbrain.fs
s" experiments/r003f4c3-metal-deltanet-integration/forth/metal.fs" arch-source-abs included

2 constant VQ-B
4 constant VQ-NH
2 constant VQ-NKV
80 constant VQ-HD
5 constant VQ-SLOT0
16 constant VQ-STRIDE
16 constant VQ-CAP
2 constant VQ-GROUPS
VQ-NH VQ-HD * constant VQ-QDIM
VQ-NKV VQ-HD * constant VQ-KVDIM
VQ-B VQ-QDIM * constant VQ-OUTWORDS
VQ-OUTWORDS 4 * constant VQ-OUTBYTES
VQ-B VQ-NH * constant VQ-ROWS
VQ-ROWS VQ-STRIDE * constant VQ-PROBWORDS
VQ-CAP VQ-KVDIM * constant VQ-VWORDS

Create vq-probs VQ-PROBWORDS 4 * allot
Create vq-v VQ-VWORDS 4 * allot
Create vq-out-inc VQ-OUTWORDS 4 * allot
Create vq-out-opt VQ-OUTWORDS 4 * allot
Create vq-out-opt2 VQ-OUTWORDS 4 * allot
Create vq-hb 4 cells allot
Create vq-params 48 allot

Variable vq-d0
Variable vq-f0
Variable vq-diffs
Variable vq-repeat-diffs
Variable vq-repeat-inc-diffs
0 Value vq-dev
0 Value vq-queue
0 Value vq-src
0 Value vq-lib
0 Value vq-pipe-inc
0 Value vq-pipe-opt
0 Value vq-buf-probs
0 Value vq-buf-v
0 Value vq-buf-inc
0 Value vq-buf-opt

: vq-param! ( val idx -- ) 4 * vq-params + l! ;

: vq-prob-word ( row pos -- bits )
  { row pos | h b nvalid }
  row VQ-NH mod to h
  row VQ-NH / to b
  VQ-SLOT0 b + 1+ to nvalid
  h 1 = if 0 exit then
  h 2 = if pos nvalid 1- = if $3F800000 else 0 then exit then
  h 3 = if pos nvalid 1- = if 1 else 0 then exit then
  row pos + 9 mod 0= if 0 exit then
  row 131 * pos 7919 * + $003FFFFF and $3F000000 + ;

: vq-v-word ( index -- bits )
  { idx | bits }
  idx 1103515245 * $007FFFFF and $3F000000 + to bits
  idx 3 mod 0= if bits $80000000 xor to bits then
  idx 37 mod 0= if $00000000 to bits then
  idx 41 mod 0= if $80000000 to bits then
  idx 53 mod 0= if $00000001 to bits then
  bits ;

: vq-fill-prob-row ( row -- )
  { row | b nvalid base }
  row VQ-NH / to b
  VQ-SLOT0 b + 1+ to nvalid
  row VQ-STRIDE * 4 * vq-probs + to base
  VQ-STRIDE 0 ?do
    i nvalid < if
      row i vq-prob-word
      base i 4 * + l!
    else
      $7FC0BEEF base i 4 * + l!
    then
  loop ;

: vq-fill-probs ( -- )
  VQ-ROWS 0 ?do i vq-fill-prob-row loop ;

: vq-fill-v-pos ( pos -- )
  { pos | base maxvalid }
  VQ-SLOT0 VQ-B + to maxvalid
  pos VQ-KVDIM * 4 * vq-v + to base
  VQ-KVDIM 0 ?do
    pos maxvalid < if
      pos VQ-KVDIM * i + vq-v-word
      base i 4 * + l!
    else
      $7FC0BEEF base i 4 * + l!
    then
  loop ;

: vq-fill-v ( -- )
  VQ-CAP 0 ?do i vq-fill-v-pos loop ;

: vq-params-init ( -- )
  vq-params 48 0 fill
  VQ-B 0 vq-param!
  VQ-NH 1 vq-param!
  VQ-NKV 2 vq-param!
  VQ-HD 3 vq-param!
  VQ-QDIM 4 vq-param!
  VQ-KVDIM 5 vq-param!
  VQ-STRIDE 6 vq-param!
  VQ-SLOT0 7 vq-param!
  VQ-GROUPS 8 vq-param! ;

: vq-make-pipe ( device lib addr len -- pipe )
  { d l a n | z }
  a n >z to z
  d l z metal-pipeline
  z free drop ;

: vq-copy-to-buf ( buf host nbytes -- )
  >r swap fbm-buffer-contents r> move ;

: vq-copy-from-buf ( buf host nbytes -- )
  >r swap fbm-buffer-contents swap r> move ;

: vq-run ( pipe outbuf gx -- )
  { pipe outbuf gx }
  outbuf vq-hb 2 cells + !
  vq-queue pipe vq-hb 3 vq-params 48 gx VQ-ROWS 1 32 1 1 metal-dispatch ;

: vq-compare ( a b nwords -- diffs )
  { a b n | df }
  0 to df
  n 0 ?do
    a i 4 * + l@ b i 4 * + l@ <> if df 1+ to df then
  loop
  df ;

: vq-setup ( -- )
  metal-open to vq-queue to vq-dev
  s" experiments/r003g2a-metal-parallel-vsum/metal/kernels.metal" load-shader to vq-src
  vq-dev vq-src 0 metal-library to vq-lib
  vq-dev vq-lib s" r4d_attn_vsum_f32_exact" vq-make-pipe to vq-pipe-inc
  vq-dev vq-lib s" r4d_attn_vsum_f32_exact_perdim" vq-make-pipe to vq-pipe-opt
  vq-dev VQ-PROBWORDS 4 * metal-buffer to vq-buf-probs
  vq-dev VQ-VWORDS 4 * metal-buffer to vq-buf-v
  vq-dev VQ-OUTBYTES metal-buffer to vq-buf-inc
  vq-dev VQ-OUTBYTES metal-buffer to vq-buf-opt
  vq-buf-probs vq-hb 0 cells + !
  vq-buf-v vq-hb 1 cells + ! ;

: vq-upload-inputs ( -- )
  vq-buf-probs vq-probs VQ-PROBWORDS 4 * vq-copy-to-buf
  vq-buf-v vq-v VQ-VWORDS 4 * vq-copy-to-buf ;

: vq-cleanup ( -- )
  vq-buf-probs ?dup if fbm-buffer-release 0 to vq-buf-probs then
  vq-buf-v ?dup if fbm-buffer-release 0 to vq-buf-v then
  vq-buf-inc ?dup if fbm-buffer-release 0 to vq-buf-inc then
  vq-buf-opt ?dup if fbm-buffer-release 0 to vq-buf-opt then
  vq-pipe-inc ?dup if fbm-release 0 to vq-pipe-inc then
  vq-pipe-opt ?dup if fbm-release 0 to vq-pipe-opt then
  vq-lib ?dup if fbm-release 0 to vq-lib then
  vq-src ?dup if free drop 0 to vq-src then
  vq-dev vq-queue metal-close
  0 to vq-dev
  0 to vq-queue ;

: vq-main ( -- )
  depth vq-d0 !
  fdepth vq-f0 !
  vq-fill-probs
  vq-fill-v
  vq-params-init
  vq-setup
  vq-upload-inputs
  vq-pipe-inc vq-buf-inc VQ-GROUPS vq-run
  vq-pipe-opt vq-buf-opt VQ-HD vq-run
  vq-buf-inc vq-out-inc VQ-OUTBYTES vq-copy-from-buf
  vq-buf-opt vq-out-opt VQ-OUTBYTES vq-copy-from-buf
  vq-out-inc vq-out-opt VQ-OUTWORDS vq-compare vq-diffs !
  vq-buf-opt fbm-buffer-contents VQ-OUTBYTES $A5 fill
  vq-pipe-opt vq-buf-opt VQ-HD vq-run
  vq-buf-opt vq-out-opt2 VQ-OUTBYTES vq-copy-from-buf
  vq-out-opt vq-out-opt2 VQ-OUTWORDS vq-compare vq-repeat-diffs !
  vq-buf-inc fbm-buffer-contents VQ-OUTBYTES $AA fill
  vq-pipe-inc vq-buf-inc VQ-GROUPS vq-run
  vq-buf-inc vq-out-opt2 VQ-OUTBYTES vq-copy-from-buf
  vq-out-opt vq-out-opt2 VQ-OUTWORDS vq-compare vq-repeat-inc-diffs !
  vq-cleanup
  ." VQ_FORTH_PASS diffs=" vq-diffs @ .
  ." repeat_opt_diffs=" vq-repeat-diffs @ .
  ." repeat_inc_diffs=" vq-repeat-inc-diffs @ .
  ." depth_delta=" depth vq-d0 @ - .
  ." fdepth_delta=" fdepth vq-f0 @ - .
  ." live_bufs=" fbm-live-buffer-count .
  ." live_grps=" fbm-live-group-count . cr ;

vq-main
bye
