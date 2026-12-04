\ Experiment 009I.4A — Isolated Kernel, Shape, Spin-Limit & Worker Scaling Benchmark
\ Parameterized by FB_EXP_27B (1=27B, 0=0.8B) and FB_WORKERS (1..16).
\ Initializes at most ONE persistent worker pool per process.

require ../../forthbrain.fs
backend-ensure-default

: env-u-or ( c-addr u default -- u )
  { ca cu def }
  ca cu getenv dup 0= if 2drop def exit then
  0 0 2swap >number 2drop d>s ;

Variable iso-is-27b
Variable iso-nw

: open-iso-brain ( -- )
  s" FB_EXP_27B" 1 env-u-or iso-is-27b !
  s" FB_WORKERS" 1 env-u-or iso-nw !
  fb-use-native
  iso-is-27b @ if
    s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 64 fb-open-experimental-27b
  else
    s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 64 fb-open
  then
  iso-nw @ 1 > if
    5000 pool-set-spin
    iso-nw @ pool-init
  then ;

open-iso-brain

0 Value iso-x-f32
0 Value iso-x-q8
0 Value iso-y

17408 4 * allocate throw to iso-x-f32
17408 32 / 34 * allocate throw to iso-x-q8
248320 4 * allocate throw to iso-y

: init-iso-inputs ( -- )
  17408 0 do
    i 17 mod 8 - s>f 0.03125e f* iso-x-f32 i 4 * + sf!
  loop
  iso-x-f32 iso-x-q8 17408 quantize-f32>q8_0-forth-neon ;

init-iso-inputs

Create sample-arr 64 cells allot
: sort-cells ( n -- )
  { n }
  n 1 ?do
    sample-arr i cells + @ { key }
    i 1- { j }
    begin
      j 0>= if sample-arr j cells + @ key > else false then
    while
      sample-arr j cells + @ sample-arr j 1+ cells + !
      j 1- to j
    repeat
    key sample-arr j 1+ cells + !
  loop ;

: bench-dispatch-spins ( -- )
  iso-nw @ 1 <= if exit then
  0 pool-set-spin
  30 0 do pool-dispatch-empty loop
  15 0 do
    utime drop { t0 } 200 0 do pool-dispatch-empty loop utime drop t0 - sample-arr i cells + !
  loop
  15 sort-cells
  ." DISPATCH_STAT spin=0 nw=" iso-nw @ 0 .r
  ."  reps=200 med_200_us=" sample-arr 7 cells + @ 0 .r
  ."  min_200_us=" sample-arr 0 cells + @ 0 .r
  ."  max_200_us=" sample-arr 14 cells + @ 0 .r cr

  5000 pool-set-spin
  30 0 do pool-dispatch-empty loop
  15 0 do
    utime drop { t0 } 200 0 do pool-dispatch-empty loop utime drop t0 - sample-arr i cells + !
  loop
  15 sort-cells
  ." DISPATCH_STAT spin=5000 nw=" iso-nw @ 0 .r
  ."  reps=200 med_200_us=" sample-arr 7 cells + @ 0 .r
  ."  min_200_us=" sample-arr 0 cells + @ 0 .r
  ."  max_200_us=" sample-arr 14 cells + @ 0 .r cr

  200000 pool-set-spin
  30 0 do pool-dispatch-empty loop
  15 0 do
    utime drop { t0 } 200 0 do pool-dispatch-empty loop utime drop t0 - sample-arr i cells + !
  loop
  15 sort-cells
  ." DISPATCH_STAT spin=200000 nw=" iso-nw @ 0 .r
  ."  reps=200 med_200_us=" sample-arr 7 cells + @ 0 .r
  ."  min_200_us=" sample-arr 0 cells + @ 0 .r
  ."  max_200_us=" sample-arr 14 cells + @ 0 .r cr

  5000 pool-set-spin ;

: bench-q8-one ( tid c-addr u kxt kname-a kname-u reps -- )
  { tid la lu kxt ka ku reps }
  tid brain-tensor-data { W nbytes }
  tid 1 brain-tensor-ne { M }
  tid 0 brain-tensor-ne { K }
  iso-nw @ 1 > if
    W iso-x-q8 iso-y M K 34 kxt pool-gemv-ex
    reps 0 do
      utime drop { t0 }
      W iso-x-q8 iso-y M K 34 kxt pool-gemv-ex
      utime drop t0 - sample-arr i cells + !
    loop
  else
    W iso-x-q8 iso-y M K kxt execute
    reps 0 do
      utime drop { t0 }
      W iso-x-q8 iso-y M K kxt execute
      utime drop t0 - sample-arr i cells + !
    loop
  then
  reps sort-cells
  ." ISO_GEMV model=" iso-is-27b @ if ." 27B" else ." 0.8B" then
  ."  label=" la lu type ."  fmt=q8_0 kernel=" ka ku type
  ."  M=" M 0 .r ."  K=" K 0 .r ."  bytes=" nbytes 0 .r
  ."  nw=" iso-nw @ 0 .r
  ."  med_us=" sample-arr reps 2/ cells + @ 0 .r
  ."  min_us=" sample-arr 0 cells + @ 0 .r
  ."  max_us=" sample-arr reps 1- cells + @ 0 .r cr ;

: bench-2b-one ( tid c-addr u fmt-a fmt-u kxt kname-a kname-u reps -- )
  { tid la lu fa fu kxt ka ku reps }
  tid brain-tensor-data { W nbytes }
  tid 1 brain-tensor-ne { M }
  tid 0 brain-tensor-ne { K }
  iso-nw @ 1 > if
    W iso-x-f32 iso-y M K K 2 * kxt pool-gemv-rowbytes
    reps 0 do
      utime drop { t0 }
      W iso-x-f32 iso-y M K K 2 * kxt pool-gemv-rowbytes
      utime drop t0 - sample-arr i cells + !
    loop
  else
    W iso-x-f32 iso-y M K kxt execute
    reps 0 do
      utime drop { t0 }
      W iso-x-f32 iso-y M K kxt execute
      utime drop t0 - sample-arr i cells + !
    loop
  then
  reps sort-cells
  ." ISO_GEMV model=" iso-is-27b @ if ." 27B" else ." 0.8B" then
  ."  label=" la lu type ."  fmt=" fa fu type ."  kernel=" ka ku type
  ."  M=" M 0 .r ."  K=" K 0 .r ."  bytes=" nbytes 0 .r
  ."  nw=" iso-nw @ 0 .r
  ."  med_us=" sample-arr reps 2/ cells + @ 0 .r
  ."  min_us=" sample-arr 0 cells + @ 0 .r
  ."  max_us=" sample-arr reps 1- cells + @ 0 .r cr ;

: run-iso ( -- )
  iso-is-27b @ if
    bench-dispatch-spins
    s" blk.0.ssm_alpha.weight" brain-tensor-find s" ssm_alpha_48x5120"
      ['] gemv-q8_0-q8_0-forth-fused2 s" fused2" 25 bench-q8-one
    s" blk.0.ssm_alpha.weight" brain-tensor-find s" ssm_alpha_48x5120"
      ['] gemv-q8_0-q8_0-forth-fused4 s" fused4" 25 bench-q8-one
    s" blk.0.attn_gate.weight" brain-tensor-find s" attn_gate_6144x5120"
      ['] gemv-q8_0-q8_0-forth-fused2 s" fused2" 9 bench-q8-one
    s" blk.0.attn_gate.weight" brain-tensor-find s" attn_gate_6144x5120"
      ['] gemv-q8_0-q8_0-forth-fused4 s" fused4" 9 bench-q8-one
    s" blk.0.ssm_out.weight" brain-tensor-find s" ssm_out_5120x6144"
      ['] gemv-q8_0-q8_0-forth-fused2 s" fused2" 9 bench-q8-one
    s" blk.0.attn_qkv.weight" brain-tensor-find s" attn_qkv_10240x5120"
      ['] gemv-q8_0-q8_0-forth-fused2 s" fused2" 9 bench-q8-one
    s" blk.0.attn_qkv.weight" brain-tensor-find s" attn_qkv_10240x5120"
      ['] gemv-q8_0-q8_0-forth-fused4 s" fused4" 9 bench-q8-one
    s" blk.0.ffn_gate.weight" brain-tensor-find s" ffn_gate_17408x5120"
      ['] gemv-q8_0-q8_0-forth-rowloop s" rowloop" 7 bench-q8-one
    s" blk.0.ffn_gate.weight" brain-tensor-find s" ffn_gate_17408x5120"
      ['] gemv-q8_0-q8_0-forth-fused2 s" fused2" 7 bench-q8-one
    s" blk.0.ffn_gate.weight" brain-tensor-find s" ffn_gate_17408x5120"
      ['] gemv-q8_0-q8_0-forth-fused4 s" fused4" 7 bench-q8-one
    s" blk.0.ffn_down.weight" brain-tensor-find s" ffn_down_5120x17408"
      ['] gemv-q8_0-q8_0-forth-rowloop s" rowloop" 7 bench-q8-one
    s" blk.0.ffn_down.weight" brain-tensor-find s" ffn_down_5120x17408"
      ['] gemv-q8_0-q8_0-forth-fused2 s" fused2" 7 bench-q8-one
    s" blk.0.ffn_down.weight" brain-tensor-find s" ffn_down_5120x17408"
      ['] gemv-q8_0-q8_0-forth-fused4 s" fused4" 7 bench-q8-one
    s" blk.3.attn_k.weight" brain-tensor-find s" attn_k_1024x5120" s" bf16"
      ['] gemv-bf16-f32-forth-fused2 s" fused2" 9 bench-2b-one
    s" blk.3.attn_k.weight" brain-tensor-find s" attn_k_1024x5120" s" bf16"
      ['] gemv-bf16-f32-forth-fused4 s" fused4" 9 bench-2b-one
    s" blk.3.attn_q.weight" brain-tensor-find s" attn_q_12288x5120" s" bf16"
      ['] gemv-bf16-f32-forth-rowloop s" rowloop" 7 bench-2b-one
    s" blk.3.attn_q.weight" brain-tensor-find s" attn_q_12288x5120" s" bf16"
      ['] gemv-bf16-f32-forth-fused2 s" fused2" 7 bench-2b-one
    s" blk.3.attn_q.weight" brain-tensor-find s" attn_q_12288x5120" s" bf16"
      ['] gemv-bf16-f32-forth-fused4 s" fused4" 7 bench-2b-one
    s" output.weight" brain-tensor-find s" output_248320x5120" s" bf16"
      ['] gemv-bf16-f32-forth-fused2 s" fused2" 5 bench-2b-one
    s" output.weight" brain-tensor-find s" output_248320x5120" s" bf16"
      ['] gemv-bf16-f32-forth-fused4 s" fused4" 5 bench-2b-one
  else
    s" blk.0.ssm_alpha.weight" brain-tensor-find s" ssm_alpha_16x1024" s" f16"
      ['] gemv-f16-f32-forth-fused2 s" fused2" 25 bench-2b-one
    s" blk.0.ssm_alpha.weight" brain-tensor-find s" ssm_alpha_16x1024" s" f16"
      ['] gemv-f16-f32-forth-fused4 s" fused4" 25 bench-2b-one
    s" blk.3.attn_k.weight" brain-tensor-find s" attn_k_512x1024" s" f16"
      ['] gemv-f16-f32-forth-fused2 s" fused2" 15 bench-2b-one
    s" blk.7.attn_k.weight" brain-tensor-find s" attn_k_512x1024_q8"
      ['] gemv-q8_0-q8_0-forth-fused2 s" fused2" 15 bench-q8-one
    s" blk.0.attn_gate.weight" brain-tensor-find s" attn_gate_2048x1024" s" f16"
      ['] gemv-f16-f32-forth-fused2 s" fused2" 11 bench-2b-one
    s" blk.0.attn_gate.weight" brain-tensor-find s" attn_gate_2048x1024" s" f16"
      ['] gemv-f16-f32-forth-fused4 s" fused4" 11 bench-2b-one
    s" blk.0.attn_qkv.weight" brain-tensor-find s" attn_qkv_6144x1024"
      ['] gemv-q8_0-q8_0-forth-fused2 s" fused2" 11 bench-q8-one
    s" blk.0.attn_qkv.weight" brain-tensor-find s" attn_qkv_6144x1024"
      ['] gemv-q8_0-q8_0-forth-fused4 s" fused4" 11 bench-q8-one
    s" blk.0.ffn_gate.weight" brain-tensor-find s" ffn_gate_3584x1024"
      ['] gemv-q8_0-q8_0-forth-fused2 s" fused2" 11 bench-q8-one
    s" blk.0.ffn_gate.weight" brain-tensor-find s" ffn_gate_3584x1024"
      ['] gemv-q8_0-q8_0-forth-fused4 s" fused4" 11 bench-q8-one
    s" blk.3.attn_q.weight" brain-tensor-find s" attn_q_4096x1024" s" f16"
      ['] gemv-f16-f32-forth-fused2 s" fused2" 11 bench-2b-one
    s" blk.3.attn_q.weight" brain-tensor-find s" attn_q_4096x1024" s" f16"
      ['] gemv-f16-f32-forth-fused4 s" fused4" 11 bench-2b-one
    s" token_embd.weight" brain-tensor-find s" vocab_248320x1024" s" f16"
      ['] gemv-f16-f32-forth-fused2 s" fused2" 7 bench-2b-one
    s" token_embd.weight" brain-tensor-find s" vocab_248320x1024" s" f16"
      ['] gemv-f16-f32-forth-fused4 s" fused4" 7 bench-2b-one
  then
  pool-active @ if pool-destroy then
  iso-x-f32 free throw
  iso-x-q8  free throw
  iso-y     free throw
  fb-close ;

run-iso
bye
