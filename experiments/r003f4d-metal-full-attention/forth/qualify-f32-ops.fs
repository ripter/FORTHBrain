\ R003.F.4D — strict f32 op and binary64 exp probe harness.
\ Env: R4D_OP (fma|add|mul|exp), R4D_IN, R4D_OUT, R4D_SHADER (default assembled)
require ../../../experiments/r003f4c3-metal-deltanet-integration/forth/metal.fs

: env-or ( ca cu da du -- addr u )
  { ca cu da du | a u }
  ca cu getenv to u to a
  u 0= if da du else a u then ;

Create hb 8 cells allot
Create pbuf 16 allot
Variable dev0
Variable queue0
Variable lib0
Variable src0
Variable pipe0

: mk-buf ( src-addr bytes idx -- )
  { sa bytes idx | h dst }
  dev0 @ bytes metal-buffer to h
  h fbm-buffer-contents to dst
  sa dst bytes move
  h hb idx cells + ! ;

: mk-buf-out ( bytes idx -- )
  { bytes idx }
  dev0 @ bytes 4 max metal-buffer hb idx cells + ! ;

: write-result ( addr bytes -- )
  { a u }
  s" R4D_OUT" s" build/tmp/r003f4d/out.bin" env-or w/o create-file throw { fd }
  a u fd write-file throw
  fd close-file throw ;

: make-pipe ( addr u -- )
  { na nu | zz }
  na nu >z to zz
  dev0 @ lib0 @ zz metal-pipeline pipe0 !
  zz free drop ;

: setup-metal ( -- )
  metal-open queue0 ! dev0 !
  s" R4D_SHADER" s" experiments/r003f4d-metal-full-attention/metal/kernels.metal" env-or
  load-shader src0 !
  dev0 @ src0 @ 0 metal-library lib0 ! ;

: main ( -- )
  { | in-a in-u in-b in-u2 n-a n op-a op-u }
  s" R4D_OP" s" fma" env-or to op-u to op-a
  s" R4D_IN" s" " env-or to in-u2 to in-a
  in-a in-u2 slurp-file to n to in-b
  in-b l@ to n-a
  in-b pbuf n 16 min move
  setup-metal
  op-a op-u s" fma" str= if
      s" r4d_f32_fma_probe" make-pipe
    in-b 8 + n-a 4 * 0 mk-buf
    in-b 8 + n-a 4 * + n-a 4 * 1 mk-buf
    in-b 8 + n-a 8 * + n-a 4 * 2 mk-buf
    n-a 4 * 3 mk-buf-out
    queue0 @ pipe0 @ hb 4 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 3 cells + @ fbm-buffer-contents n-a 4 * write-result
  else op-a op-u s" add" str= if
    s" r4d_f32_add_probe" make-pipe
    in-b 8 + n-a 4 * 0 mk-buf
    in-b 8 + n-a 4 * + n-a 4 * 1 mk-buf
    n-a 4 * 2 mk-buf-out
    queue0 @ pipe0 @ hb 3 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 2 cells + @ fbm-buffer-contents n-a 4 * write-result
  else op-a op-u s" mul" str= if
    s" r4d_f32_mul_probe" make-pipe
    in-b 8 + n-a 4 * 0 mk-buf
    in-b 8 + n-a 4 * + n-a 4 * 1 mk-buf
    n-a 4 * 2 mk-buf-out
    queue0 @ pipe0 @ hb 3 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 2 cells + @ fbm-buffer-contents n-a 4 * write-result
  else op-a op-u s" fma_hw" str= if
    s" r4d_f32_fma_hw_probe" make-pipe
    in-b 8 + n-a 4 * 0 mk-buf
    in-b 8 + n-a 4 * + n-a 4 * 1 mk-buf
    in-b 8 + n-a 8 * + n-a 4 * 2 mk-buf
    n-a 4 * 3 mk-buf-out
    queue0 @ pipe0 @ hb 4 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 3 cells + @ fbm-buffer-contents n-a 4 * write-result
  else op-a op-u s" gate" str= if
    s" r4d_gate_probe" make-pipe
    in-b 8 + n-a 4 * 0 mk-buf
    in-b 8 + n-a 4 * + n-a 4 * 1 mk-buf
    n-a 4 * 2 mk-buf-out
    queue0 @ pipe0 @ hb 3 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 2 cells + @ fbm-buffer-contents n-a 4 * write-result
  else op-a op-u s" badd" str= if
    s" r4d_b64_add_probe" make-pipe
    in-b 8 + n-a 8 * 0 mk-buf
    in-b 8 + n-a 8 * + n-a 8 * 1 mk-buf
    n-a 8 * 2 mk-buf-out
    queue0 @ pipe0 @ hb 3 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 2 cells + @ fbm-buffer-contents n-a 8 * write-result
  else op-a op-u s" bmul" str= if
    s" r4d_b64_mul_probe" make-pipe
    in-b 8 + n-a 8 * 0 mk-buf
    in-b 8 + n-a 8 * + n-a 8 * 1 mk-buf
    n-a 8 * 2 mk-buf-out
    queue0 @ pipe0 @ hb 3 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 2 cells + @ fbm-buffer-contents n-a 8 * write-result
  else op-a op-u s" bfma" str= if
    s" r4d_b64_fma_probe" make-pipe
    in-b 8 + n-a 8 * 0 mk-buf
    in-b 8 + n-a 8 * + n-a 8 * 1 mk-buf
    in-b 8 + n-a 16 * + n-a 8 * 2 mk-buf
    n-a 8 * 3 mk-buf-out
    queue0 @ pipe0 @ hb 4 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 3 cells + @ fbm-buffer-contents n-a 8 * write-result
  else op-a op-u s" ddexp" str= if
    s" r4d_exp_dd_probe" make-pipe
    in-b 8 + n-a 8 * 0 mk-buf
    n-a 16 * 1 mk-buf-out
    queue0 @ pipe0 @ hb 2 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 1 cells + @ fbm-buffer-contents n-a 16 * write-result
  else op-a op-u s" expold" str= if
    s" r4d_exp_archived_probe" make-pipe
    in-b 8 + n-a 8 * 0 mk-buf
    n-a 8 * 1 mk-buf-out
    queue0 @ pipe0 @ hb 2 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 1 cells + @ fbm-buffer-contents n-a 8 * write-result
  else
    s" r4d_exp_f64_probe" make-pipe
    in-b 8 + n-a 8 * 0 mk-buf
    n-a 8 * 1 mk-buf-out
    queue0 @ pipe0 @ hb 2 pbuf 8 n-a 1 1 128 1 1 metal-dispatch
    hb 1 cells + @ fbm-buffer-contents n-a 8 * write-result
  then then then then then then then then then then
  4 0 ?do hb i cells + @ ?dup if fbm-buffer-release then loop
  pipe0 @ fbm-release
  lib0 @ fbm-release
  src0 @ free drop
  dev0 @ queue0 @ metal-close
  ." PROBE_DONE n=" n-a . cr ;

main bye
