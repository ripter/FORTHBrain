\ FORTHBrain 009I.5C — Paired alternating A/B kernel benchmark for R002 BF16/FP16
\ batched GEMM candidates vs exact production incumbents (gemm-{bf16,f16}-f32-raw).
\
\ Verifies full buffer initialization and byte-for-byte output parity
\ (bytes_differ=0) on every comparison, records every individual round timing,
\ and reports min/med/max paired speedup ratios.

require ../../../forthbrain.fs
require ../../../src/r002-gemm-native.fs
require ../../../experiments/009i5b-strict-parity-kernel-integration/tools/r002e-common.fs

Variable t0-us
64 constant MAX-ROUNDS
Create a-times MAX-ROUNDS cells allot
Create b-times MAX-ROUNDS cells allot
Create r-milli MAX-ROUNDS cells allot
Create a-raw   MAX-ROUNDS cells allot
Create b-raw   MAX-ROUNDS cells allot

: sort-cells ( addr n -- )
  { arr n }
  n 1 ?do
    arr i cells + @ { key }
    i 1- { k }
    begin k 0>= while
      arr k cells + @ key > while
      arr k cells + @ arr k 1+ cells + !
      k 1- to k
    repeat then
    key arr k 1+ cells + !
  loop ;

: run-one-gemm ( W X Y B M K nw xt rec -- )
  { W X Y B M K nw xt rec }
  nw 1 <= if
    W X Y B M K M xt execute
  else
    \ M > 64 in all benchmark shapes, so pool-gemm-dispatch runs xt across all nw workers.
    W X Y B M K K 2 * xt ['] gemm-bf16-f32-forth-neon rec pool-gemm-dispatch
  then ;

: ab-compare ( W X YA YB la lu fmt$ B M K nw rounds axt ana anu bxt bna bnu rec -- )
  { W X YA YB la lu fa fu B M K nw rounds axt ana anu bxt bna bnu rec }
  rounds MAX-ROUNDS > if MAX-ROUNDS to rounds then
  nw 1 > if nw pool-init then
  \ Warmup both A and B (and verify 0 differing bytes)
  YA B M * 4 * 0 fill
  YB B M * 4 * 0 fill
  W X YA B M K nw axt rec run-one-gemm
  W X YB B M K nw bxt rec run-one-gemm
  YA YB B M * 4 * bytes-differ { dbad }
  dbad 0<> if
    ." 009I5C_AB_DIFF_FAIL label=" la lu type ."  B=" B . ." dbad=" dbad . cr mark
    nw 1 > if pool-destroy then
    1 (bye)
  then
  \ Alternating paired rounds
  rounds 0 ?do
    utime drop t0-us !
    W X YA B M K nw axt rec run-one-gemm
    utime drop t0-us @ - dup a-raw i cells + ! a-times i cells + !
    utime drop t0-us !
    W X YB B M K nw bxt rec run-one-gemm
    utime drop t0-us @ - dup b-raw i cells + ! b-times i cells + !
    a-raw i cells + @ 1000 * b-raw i cells + @ 1 max / r-milli i cells + !
  loop
  nw 1 > if pool-destroy then
  a-times rounds sort-cells
  b-times rounds sort-cells
  r-milli rounds sort-cells
  M K 2 * * { wb }
  a-times 0 cells + @ { amin } a-times rounds 2/ cells + @ { amed } a-times rounds 1- cells + @ { amax }
  b-times 0 cells + @ { bmin } b-times rounds 2/ cells + @ { bmed } b-times rounds 1- cells + @ { bmax }
  r-milli 0 cells + @ { rmin } r-milli rounds 2/ cells + @ { rmed } r-milli rounds 1- cells + @ { rmax }
  amin bmax <= bmin amax <= and { ovl }
  ." 009I5C_AB label=" la lu type ."  fmt=" fa fu type
  ."  M=" M . ." K=" K . ." B=" B . ." nw=" nw . ." rounds=" rounds .
  ."  wbytes=" wb . ." bytes_differ=" dbad .
  ."  A=" ana anu type ."  A_min=" amin . ." A_med=" amed . ." A_max=" amax .
  ."  B=" bna bnu type ."  B_min=" bmin . ." B_med=" bmed . ." B_max=" bmax .
  ."  r_min_milli=" rmin . ." r_med_milli=" rmed . ." r_max_milli=" rmax .
  ."  overlap=" ovl abs .
  ."  A_rounds=" rounds 0 ?do a-raw i cells + @ 0 .r i 1+ rounds < if ." ," then loop
  ."  B_rounds=" rounds 0 ?do b-raw i cells + @ 0 .r i 1+ rounds < if ." ," then loop
  cr mark ;

: bench-shape-all ( la lu M K nw rounds b2? b4? b8? -- )
  { la lu M K nw rounds b2? b4? b8? }
  8 { maxb }
  M K 2 * * allocate throw { W }
  maxb K * 4 * allocate throw { X }
  maxb M * 4 * allocate throw { YA }
  maxb M * 4 * allocate throw { YB }
  $13579BDF r002p-seed
  W M K r002e-fill-w-u16-finite
  X maxb K * fill-x-f32
  b2? if
    W X YA YB la lu s" bf16" 2 M K nw rounds ['] gemm-bf16-f32-raw s" gemm.raw" ['] r002-bf16-gemm-b4-pw-raw s" r002.b4_pw" kernel-contract-bf16 ab-compare
    W X YA YB la lu s" f16"  2 M K nw rounds ['] gemm-f16-f32-raw  s" gemm.raw" ['] r002-f16-gemm-b4-pw-raw  s" r002.b4_pw" kernel-contract-f16 ab-compare
  then
  b4? if
    K 1024 <= if
      W X YA YB la lu s" bf16" 4 M K nw rounds ['] gemm-bf16-f32-raw s" gemm.raw" ['] r002-bf16-gemm-b4-pw-raw s" r002.b4_pw" kernel-contract-bf16 ab-compare
      W X YA YB la lu s" f16"  4 M K nw rounds ['] gemm-f16-f32-raw  s" gemm.raw" ['] r002-f16-gemm-b4-pw-raw  s" r002.b4_pw" kernel-contract-f16 ab-compare
    else
      W X YA YB la lu s" bf16" 4 M K nw rounds ['] gemm-bf16-f32-raw s" gemm.raw" ['] r002-bf16-gemm-l1tile-raw s" r002.l1tile" kernel-contract-bf16 ab-compare
      W X YA YB la lu s" f16"  4 M K nw rounds ['] gemm-f16-f32-raw  s" gemm.raw" ['] r002-f16-gemm-l1tile-raw  s" r002.l1tile" kernel-contract-f16 ab-compare
    then
  then
  b8? if
    K 1024 <= if
      W X YA YB la lu s" bf16" 8 M K nw rounds ['] gemm-bf16-f32-raw s" gemm.raw" ['] r002-bf16-gemm-b4-pw-raw s" r002.b4_pw" kernel-contract-bf16 ab-compare
      W X YA YB la lu s" f16"  8 M K nw rounds ['] gemm-f16-f32-raw  s" gemm.raw" ['] r002-f16-gemm-b4-pw-raw  s" r002.b4_pw" kernel-contract-f16 ab-compare
    else
      W X YA YB la lu s" bf16" 8 M K nw rounds ['] gemm-bf16-f32-raw s" gemm.raw" ['] r002-bf16-gemm-l1tile-raw s" r002.l1tile" kernel-contract-bf16 ab-compare
      W X YA YB la lu s" f16"  8 M K nw rounds ['] gemm-f16-f32-raw  s" gemm.raw" ['] r002-f16-gemm-l1tile-raw  s" r002.l1tile" kernel-contract-f16 ab-compare
    then
  then
  W free throw X free throw YA free throw YB free throw ;

." 009I5C_AB_START" cr mark
\ 0.8B production shapes (15 rounds)
s" 08b_attn_q"       4096  1024 1  15 true true true bench-shape-all
s" 08b_attn_q"       4096  1024 8  15 true true true bench-shape-all
s" 08b_attn_o"       1024  2048 8  15 true true true bench-shape-all
s" 08b_ffn_gate"     3584  1024 8  15 true true true bench-shape-all
s" 08b_ffn_down"     1024  3584 8  15 true true true bench-shape-all
\ 27B production shapes (11 rounds)
s" 27b_attn_q"       12288 5120 1  11 true true true bench-shape-all
s" 27b_attn_q"       12288 5120 8  11 true true true bench-shape-all
s" 27b_attn_q"       12288 5120 10 11 true true true bench-shape-all
s" 27b_attn_k"       1024  5120 10 15 true true true bench-shape-all
s" 27b_attn_o"       5120  6144 10 11 true true true bench-shape-all
s" 27b_output_slice" 32768 5120 10 11 true true true bench-shape-all
." 009I5C_AB_DONE status=PASS" cr mark
bye
