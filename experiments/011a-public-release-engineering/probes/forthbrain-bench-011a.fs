\ FORTHBrain 011A — Bounded CPU-only benchmark driver (Qwen3.8-27B).
\
\ Executes `--gemm r002 --elem native`, batch size 8, greedy sampling, stream off,
\ context capacity 4096, on the exact identical 55-token W3 and 185-token CARD
\ token sequences used by `llama-bench-011a.c`.
\
\ Environment variables:
\   BENCH_MODEL     path to Qwen3.8-27B-UD-Q8_K_XL.gguf
\   BENCH_WORKERS   worker count (8, 10, 12, 16; default 10)
\   BENCH_BATCH     batch size (default 8)
\   BENCH_CTX       context capacity (default 4096)
\   BENCH_WARMUP    warmup iterations per prompt (default 1)
\   BENCH_REPS      timed repetitions per prompt (default 2)
\
\ Stack effects: top-level benchmark runner; no exported library state.

require ../../../forthbrain.fs
require ../../../tests/test-paths.fs

: env-int-or ( a u dflt -- n )
  { dflt } getenv dup 0= if 2drop dflt exit then
  0 0 2swap >number nip 0= if d>s else 2drop dflt then ;

s" BENCH_WORKERS" 10 env-int-or constant BENCH-NW
s" BENCH_BATCH"   8  env-int-or constant BENCH-NB
s" BENCH_CTX"     4096 env-int-or constant BENCH-CAP
s" BENCH_WARMUP"  1  env-int-or constant BENCH-WARMUP
s" BENCH_REPS"    2  env-int-or constant BENCH-REPS
8 constant BENCH-NGEN

: model-path$ ( -- a u )
  s" BENCH_MODEL" getenv dup 0> if exit then
  2drop fb-test-qwen27b$ ;

Create p-w3   64 cells allot   55 constant N-W3
Create p-card 256 cells allot  185 constant N-CARD

: init-w3 ( -- )
  248045 p-w3  0 cells + !  8678   p-w3  1 cells + !  198    p-w3  2 cells + !
  18844  p-w3  3 cells + !  10926  p-w3  4 cells + !  9522   p-w3  5 cells + !
  321    p-w3  6 cells + !  57879  p-w3  7 cells + !  13     p-w3  8 cells + !
  248046 p-w3  9 cells + !  198    p-w3 10 cells + !  248045 p-w3 11 cells + !
  846    p-w3 12 cells + !  198    p-w3 13 cells + !  814    p-w3 14 cells + !
  20139  p-w3 15 cells + !  303    p-w3 16 cells + !  2250   p-w3 17 cells + !
  2716   p-w3 18 cells + !  16916  p-w3 19 cells + !  3387   p-w3 20 cells + !
  3069   p-w3 21 cells + !  41275  p-w3 22 cells + !  4779   p-w3 23 cells + !
  32288  p-w3 24 cells + !  2485   p-w3 25 cells + !  82     p-w3 26 cells + !
  211342 p-w3 27 cells + !  45157  p-w3 28 cells + !  3349   p-w3 29 cells + !
  3992   p-w3 30 cells + !  1558   p-w3 31 cells + !  3817   p-w3 32 cells + !
  9191   p-w3 33 cells + !  383    p-w3 34 cells + !  13540  p-w3 35 cells + !
  11     p-w3 36 cells + !  321    p-w3 37 cells + !  30982  p-w3 38 cells + !
  829    p-w3 39 cells + !  7320   p-w3 40 cells + !  494    p-w3 41 cells + !
  3074   p-w3 42 cells + !  33686  p-w3 43 cells + !  16401  p-w3 44 cells + !
  13     p-w3 45 cells + !  248046 p-w3 46 cells + !  198    p-w3 47 cells + !
  248045 p-w3 48 cells + !  74455  p-w3 49 cells + !  198    p-w3 50 cells + !
  248068 p-w3 51 cells + !  271    p-w3 52 cells + !  248069 p-w3 53 cells + !
  271    p-w3 54 cells + ! ;

: init-card ( -- )
  248045 p-card   0 cells + !  8678   p-card   1 cells + !  198    p-card   2 cells + !
  2523   p-card   3 cells + !  513    p-card   4 cells + !  215330 p-card   5 cells + !
  629    p-card   6 cells + !  3536   p-card   7 cells + !  11     p-card   8 cells + !
  35644  p-card   9 cells + !  4830   p-card  10 cells + !  2225   p-card  11 cells + !
  314    p-card  12 cells + !  264    p-card  13 cells + !  1496   p-card  14 cells + !
  32247  p-card  15 cells + !  3775   p-card  16 cells + !  39686  p-card  17 cells + !
  5551   p-card  18 cells + !  7803   p-card  19 cells + !  791    p-card  20 cells + !
  2320   p-card  21 cells + !  383    p-card  22 cells + !  279    p-card  23 cells + !
  17631  p-card  24 cells + !  2948   p-card  25 cells + !  3045   p-card  26 cells + !
  55893  p-card  27 cells + !  13     p-card  28 cells + !  15174  p-card  29 cells + !
  5353   p-card  30 cells + !  25     p-card  31 cells + !  16570  p-card  32 cells + !
  36165  p-card  33 cells + !  15127  p-card  34 cells + !  9976   p-card  35 cells + !
  11456  p-card  36 cells + !  10573  p-card  37 cells + !  40670  p-card  38 cells + !
  16713  p-card  39 cells + !  11     p-card  40 cells + !  91893  p-card  41 cells + !
  440    p-card  42 cells + !  3498   p-card  43 cells + !  19786  p-card  44 cells + !
  17872  p-card  45 cells + !  11     p-card  46 cells + !  23116  p-card  47 cells + !
  22561  p-card  48 cells + !  8794   p-card  49 cells + !  11     p-card  50 cells + !
  70676  p-card  51 cells + !  10106  p-card  52 cells + !  11     p-card  53 cells + !
  321    p-card  54 cells + !  8619   p-card  55 cells + !  8785   p-card  56 cells + !
  7515   p-card  57 cells + !  13     p-card  58 cells + !  19427  p-card  59 cells + !
  25     p-card  60 cells + !  23443  p-card  61 cells + !  9506   p-card  62 cells + !
  9006   p-card  63 cells + !  5101   p-card  64 cells + !  3294   p-card  65 cells + !
  43299  p-card  66 cells + !  1021   p-card  67 cells + !  1332   p-card  68 cells + !
  12050  p-card  69 cells + !  61249  p-card  70 cells + !  3799   p-card  71 cells + !
  974    p-card  72 cells + !  279    p-card  73 cells + !  3289   p-card  74 cells + !
  1371   p-card  75 cells + !  8582   p-card  76 cells + !  364    p-card  77 cells + !
  5600   p-card  78 cells + !  2756   p-card  79 cells + !  506    p-card  80 cells + !
  264    p-card  81 cells + !  14084  p-card  82 cells + !  13     p-card  83 cells + !
  25823  p-card  84 cells + !  5426   p-card  85 cells + !  25     p-card  86 cells + !
  6266   p-card  87 cells + !  56959  p-card  88 cells + !  2460   p-card  89 cells + !
  11     p-card  90 cells + !  37027  p-card  91 cells + !  14991  p-card  92 cells + !
  31591  p-card  93 cells + !  28299  p-card  94 cells + !  11     p-card  95 cells + !
  30982  p-card  96 cells + !  23185  p-card  97 cells + !  37780  p-card  98 cells + !
  494    p-card  99 cells + !  17009  p-card 100 cells + !  11     p-card 101 cells + !
  321    p-card 102 cells + !  60445  p-card 103 cells + !  13234  p-card 104 cells + !
  6925   p-card 105 cells + !  1973   p-card 106 cells + !  44574  p-card 107 cells + !
  6005   p-card 108 cells + !  13     p-card 109 cells + !  248046 p-card 110 cells + !
  198    p-card 111 cells + !  248045 p-card 112 cells + !  846    p-card 113 cells + !
  198    p-card 114 cells + !  50     p-card 115 cells + !  2337   p-card 116 cells + !
  11     p-card 117 cells + !  279    p-card 118 cells + !  55893  p-card 119 cells + !
  449    p-card 120 cells + !  334    p-card 121 cells + !  19786  p-card 122 cells + !
  18137  p-card 123 cells + !  12431  p-card 124 cells + !  23145  p-card 125 cells + !
  888    p-card 126 cells + !  1518   p-card 127 cells + !  37119  p-card 128 cells + !
  321    p-card 129 cells + !  1330   p-card 130 cells + !  78902  p-card 131 cells + !
  314    p-card 132 cells + !  54908  p-card 133 cells + !  15264  p-card 134 cells + !
  7515   p-card 135 cells + !  13235  p-card 136 cells + !  279    p-card 137 cells + !
  3063   p-card 138 cells + !  329    p-card 139 cells + !  91152  p-card 140 cells + !
  1518   p-card 141 cells + !  279    p-card 142 cells + !  29262  p-card 143 cells + !
  7629   p-card 144 cells + !  303    p-card 145 cells + !  13     p-card 146 cells + !
  42470  p-card 147 cells + !  680    p-card 148 cells + !  17377  p-card 149 cells + !
  579    p-card 150 cells + !  22193  p-card 151 cells + !  1716   p-card 152 cells + !
  11     p-card 153 cells + !  279    p-card 154 cells + !  220    p-card 155 cells + !
  19     p-card 156 cells + !  23     p-card 157 cells + !  20580  p-card 158 cells + !
  11269  p-card 159 cells + !  63582  p-card 160 cells + !  286    p-card 161 cells + !
  9412   p-card 162 cells + !  11     p-card 163 cells + !  321    p-card 164 cells + !
  279    p-card 165 cells + !  59661  p-card 166 cells + !  3019   p-card 167 cells + !
  364    p-card 168 cells + !  31665  p-card 169 cells + !  279    p-card 170 cells + !
  18137  p-card 171 cells + !  2957   p-card 172 cells + !  22437  p-card 173 cells + !
  4523   p-card 174 cells + !  13     p-card 175 cells + !  248046 p-card 176 cells + !
  198    p-card 177 cells + !  248045 p-card 178 cells + !  74455  p-card 179 cells + !
  198    p-card 180 cells + !  248068 p-card 181 cells + !  271    p-card 182 cells + !
  248069 p-card 183 cells + !  271    p-card 184 cells + ! ;

init-w3 init-card
fb-use-native
BENCH-NW fb-set-workers
BENCH-NB fb-set-batch-size
utime drop Value bench-t0
model-path$ BENCH-CAP fb-open
utime drop bench-t0 - Value bench-open-us
BENCH-NW forthbrain-parallel-r002-gemm
forthbrain-elem-on
q35m-snapshot
fb-sampler-greedy
0 fb-set-stream
false fb-set-state-reuse

: run-one-prompt ( wname-a wname-u pbuf np -- )
  { wa wu pbuf np | ng }
  BENCH-WARMUP BENCH-REPS + 0 ?do
    fb-reset
    pbuf np BENCH-NGEN fb-generate-tokens to ng
    i BENCH-WARMUP >= if
      ." BENCH engine=forthbrain cfg=r002_elem_native nt=" BENCH-NW 0 .r
      ."  batch=" fb-last-effective-batch 0 .r
      ."  prompt=" wa wu type
      ."  rep=" i BENCH-WARMUP - 0 .r
      ."  np=" np 0 .r
      ."  gen=" ng 0 .r
      ."  fwd_calls=" ng 1- 0 max 0 .r
      ."  prefill_us=" fb-last-prefill-us 0 .r
      ."  ttft_us=" fb-last-ttft-us 0 .r
      ."  decode_fwd_us=" cgen-decode-fwd-us @ 0 .r
      ."  decode_us=" fb-last-decode-us 0 .r
      ."  sample_us=" cgen-sample-us @ 0 .r
      ."  total_us=" fb-last-total-us 0 .r
      ."  ids="
      ng 0 ?do
        i 0> if [char] , emit then
        i fb-last-token-id 0 .r
      loop
      cr stdout flush-file drop
    then
  loop ;

: run-bench ( -- )
  ." BENCH_LOAD engine=forthbrain cfg=r002_elem_native nt=" BENCH-NW 0 .r
  ."  batch=" BENCH-NB 0 .r
  ."  ctx=" fb-context-capacity 0 .r
  ."  vocab=" fb-model-vocab 0 .r
  ."  open_us=" bench-open-us 0 .r cr
  stdout flush-file drop
  s" W3" p-w3 N-W3 run-one-prompt
  s" CARD" p-card N-CARD run-one-prompt
  fb-close ;

run-bench bye
