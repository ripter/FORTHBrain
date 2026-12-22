\ R003.F.4D — synthetic attention-kernel fixture harness (scores, softmax,
\ head RMSNorm stride, RoPE, Vsum). Env: R4D_OP, R4D_IN, R4D_OUT, R4D_SHADER.
require ../../../experiments/r003f4c3-metal-deltanet-integration/forth/metal.fs

: env-or ( ca cu da du -- addr u )
  { ca cu da du | a u }
  ca cu getenv to u to a
  u 0= if da du else a u then ;

Create hb 8 cells allot
Create hdr 64 allot
Variable dev0 Variable queue0 Variable lib0 Variable src0 Variable pipe0
Variable inb Variable inn

: h@ ( idx -- n ) 4 * hdr + l@ $ffffffff and ;

: mk-in ( off bytes idx -- )
  { off bytes idx | h dst }
  dev0 @ bytes metal-buffer to h
  h fbm-buffer-contents to dst
  inb @ off + dst bytes move
  h hb idx cells + ! ;

: mk-zero ( bytes idx -- )
  { bytes idx | h dst }
  dev0 @ bytes 4 max metal-buffer to h
  h fbm-buffer-contents to dst
  dst bytes 0 fill
  h hb idx cells + ! ;

: make-pipe ( addr u -- )
  { na nu | zz }
  na nu >z to zz
  dev0 @ lib0 @ zz metal-pipeline pipe0 !
  zz free drop ;

: run-dispatch-at ( pipe arr nbuf gx gy gz tx ty tz pbytes -- )
  { pipe arr nbuf gx gy gz tx ty tz pbytes }
  queue0 @ pipe arr nbuf hdr pbytes gx gy gz tx ty tz metal-dispatch ;

: append-buf ( handle bytes fd -- )
  { handle bytes fd | p }
  handle fbm-buffer-contents to p
  p bytes fd write-file throw ;

: main ( -- )
  { | op-a op-u in-a in-u in-b nbytes fd }
  s" R4D_OP" s" scores" env-or to op-u to op-a
  s" R4D_IN" s" " env-or to in-u to in-a
  in-a in-u slurp-file to nbytes to in-b
  in-b inb !  nbytes inn !
  in-b hdr 64 move
  metal-open { d q }
  d dev0 !  q queue0 !
  s" R4D_SHADER" s" experiments/r003f4d-metal-full-attention/metal/kernels.metal" env-or
  load-shader src0 !
  dev0 @ src0 @ 0 metal-library lib0 !

  op-a op-u s" scores" str= if
    { | B maxv nh nkv hd qdim kvdim stride qb kb ob }
    0 h@ to B  1 h@ to maxv  2 h@ to nh  3 h@ to nkv
    4 h@ to hd  5 h@ to qdim  6 h@ to kvdim  9 h@ to stride
    B qdim * 4 * to qb
    stride kvdim * 4 * to kb
    B nh * stride * 4 * to ob
    s" r4d_attn_scores_f32_exact" make-pipe
    64 qb 0 mk-in
    64 qb + kb 1 mk-in
    ob 2 mk-zero
    pipe0 @ hb 3 maxv B nh * 1 32 1 1 48 run-dispatch-at
    s" R4D_OUT" s" build/tmp/r003f4d/out.bin" env-or w/o create-file throw to fd
    hb 2 cells + @ ob fd append-buf
    fd close-file throw
  else op-a op-u s" softmax" str= if
    { | B nh slot0 stride rows rows4 eb pb hmax hexp hprobs }
    0 h@ to B  1 h@ to nh  2 h@ to slot0  3 h@ to stride
    B nh * to rows
    rows 4 * to rows4
    rows stride * 8 * to eb
    rows stride * 4 * to pb
    s" r4d_attn_softmax_max_f32" make-pipe
    pipe0 @ to hmax
    s" r4d_attn_exp_f64_exact" make-pipe
    pipe0 @ to hexp
    s" r4d_attn_softmax_norm_f32_exact" make-pipe
    pipe0 @ to hprobs
    64 rows stride * 4 * 0 mk-in
    rows4 1 mk-zero
    eb 2 mk-zero
    pb 3 mk-zero
    hmax hb 2 rows 1 1 128 1 1 24 run-dispatch-at
    hexp hb 3 slot0 B + B nh * 1 32 1 1 24 run-dispatch-at
    hprobs hb 2 cells + 2 rows 1 1 128 1 1 24 run-dispatch-at
    s" R4D_OUT" s" build/tmp/r003f4d/out.bin" env-or w/o create-file throw to fd
    hb 1 cells + @ rows4 fd append-buf
    hb 2 cells + @ eb fd append-buf
    hb 3 cells + @ pb fd append-buf
    fd close-file throw
  else op-a op-u s" rmshead" str= if
    { | rows cols xs ys xb wb yb }
    0 h@ to rows  1 h@ to cols  2 h@ to xs  3 h@ to ys
    rows xs * 4 * to xb
    cols 4 * to wb
    rows ys * 4 * to yb
    s" r4d_attn_rmsnorm_head_f32_exact" make-pipe
    64 xb 0 mk-in
    64 xb + wb 1 mk-in
    yb 2 mk-zero
    pipe0 @ hb 3 rows 3 + 4 / 128 * 1 1 128 1 1 32 run-dispatch-at
    s" R4D_OUT" s" build/tmp/r003f4d/out.bin" env-or w/o create-file throw to fd
    hb 2 cells + @ yb fd append-buf
    fd close-file throw
  else op-a op-u s" rope" str= if
    { | B heads hd nrot hs np pos0 cap vb tb total }
    0 h@ to B  1 h@ to heads  2 h@ to hd  3 h@ to nrot
    4 h@ to hs  5 h@ to np  6 h@ to pos0  8 h@ to cap
    B heads * hs * 4 * to vb
    cap np * 16 * to tb
    B heads * np * to total
    s" r4d_attn_rope_neox_exact" make-pipe
    64 vb 0 mk-in
    64 vb + tb 1 mk-in
    pipe0 @ hb 2 total 1 1 128 1 1 32 run-dispatch-at
    s" R4D_OUT" s" build/tmp/r003f4d/out.bin" env-or w/o create-file throw to fd
    hb 0 cells + @ vb fd append-buf
    fd close-file throw
  else op-a op-u s" vsum" str= if
    { | B nh nkv hd qdim kvdim stride slot0 groups pb kvb ob }
    0 h@ to B  1 h@ to nh  2 h@ to nkv  3 h@ to hd
    4 h@ to qdim  5 h@ to kvdim  6 h@ to stride  7 h@ to slot0
    8 h@ to groups
    B nh * stride * 4 * to pb
    stride kvdim * 4 * to kvb
    B qdim * 4 * to ob
    s" r4d_attn_vsum_f32_exact" make-pipe
    64 pb 0 mk-in
    64 pb + kvb 1 mk-in
    ob 2 mk-zero
    pipe0 @ hb 3 groups B nh * 1 32 1 1 48 run-dispatch-at
    s" R4D_OUT" s" build/tmp/r003f4d/out.bin" env-or w/o create-file throw to fd
    hb 2 cells + @ ob fd append-buf
    fd close-file throw
  else
    ." unknown op" cr
  then then then then then

  8 0 ?do hb i cells + @ ?dup if fbm-buffer-release 0 hb i cells + ! then loop
  pipe0 @ ?dup if fbm-release 0 pipe0 ! then
  lib0 @ ?dup if fbm-release 0 lib0 ! then
  src0 @ ?dup if free drop 0 src0 ! then
  dev0 @ queue0 @ metal-close
  ." ATTN_KERNEL_DONE" cr ;

main bye
