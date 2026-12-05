\ Experiment 009I.4D Milestone B — Real-Tensor Batched GEMM vs Sequential GEMV Benchmark.
\ Sweeps across distinct layer weight tensors (>500 MB on 27B) so measurements
\ reflect true unified-DRAM weight streaming rather than unrealistic L2/SLC hits.
\ Compares B sequential calls to pool-gemv-* against 1 batched call to pool-gemm-*
\ for candidate batch sizes B in {1, 2, 4, 8, 16}.

require ../../../src/brain.fs
require ../../../src/backends.fs
require ../../../src/f16-native.fs
require ../../../src/bf16-native.fs
require ../../../src/model-native.fs
require ../../../src/gemm-native.fs

Create kname-buf 128 allot
: blk-tensor-tid ( blk suffix-a suffix-u -- tid )
  { blk sa su | na nu }
  s" blk." kname-buf swap move
  blk s>d <# #s #> to nu to na
  na kname-buf 4 + nu move
  [char] . kname-buf 4 nu + + c!
  sa kname-buf 5 nu + + su move
  kname-buf 5 nu + su + brain-tensor-find
  dup 0< if s" bench-kernels: tensor not found" exception throw then ;

16 constant KB-MAX
Create ktids 32 cells allot

: bench-tensor-group ( label-a label-u ntids M K fmt B reps -- )
  { la lu ntids M K fmt B reps | xbuf xqbuf ybuf qstride xstride dt-seq dt-bat }
  KB-MAX K * 4 * allocate throw to xbuf
  KB-MAX K batch-q8-bytes allocate throw to xqbuf
  KB-MAX M * 4 * allocate throw to ybuf
  K 5 rshift 34 * to qstride
  K 4 * to xstride

  B K * 0 do
    i 31 * 97 mod 48 - s>f 0.03125e f* xbuf i 4 * + sf!
  loop

  \ Warmup both paths across all ntids tensors to fault mmap pages
  ntids 0 do
    ktids i cells + @ brain-tensor-data drop { wptr }
    fmt 8 = if
      xbuf xqbuf B K quantize-f32>q8_0-batch-default
      wptr xqbuf ybuf B M K pool-gemm-q8_0
    else
      fmt 30 = if
        wptr xbuf ybuf B M K pool-gemm-bf16
      else
        wptr xbuf ybuf B M K pool-gemm-f16
      then
    then
  loop

  reps 0 do
    \ 1. Sequential: token-outer, layer-inner (matches actual sequential prefill!)
    utime drop { t0 }
    B 0 ?do
      i { b }
      ntids 0 ?do
        ktids i cells + @ brain-tensor-data drop { wptr }
        fmt 8 = if
          xbuf b xstride * +  xqbuf  K quantize-f32>q8_0-forth-neon
          wptr  xqbuf  ybuf b M * 4 * +  M K pool-gemv-q8_0
        else
          fmt 30 = if
            wptr  xbuf b xstride * +  ybuf b M * 4 * +  M K pool-gemv-bf16
          else
            wptr  xbuf b xstride * +  ybuf b M * 4 * +  M K pool-gemv-f16
          then
        then
      loop
    loop
    utime drop t0 - to dt-seq

    \ 2. Batched: 1 batch quantize + 1 pool-gemm call per tensor
    utime drop { tb0 }
    ntids 0 do
      ktids i cells + @ brain-tensor-data drop { wptr }
      fmt 8 = if
        xbuf xqbuf B K quantize-f32>q8_0-batch-default
        wptr xqbuf ybuf B M K pool-gemm-q8_0
      else
        fmt 30 = if
          wptr xbuf ybuf B M K pool-gemm-bf16
        else
          wptr xbuf ybuf B M K pool-gemm-f16
        then
      then
    loop
    utime drop tb0 - to dt-bat

    ." KBENCH group=" la lu type
    ."  fmt=" fmt 0 .r
    ."  ntensors=" ntids 0 .r
    ."  M=" M 0 .r
    ."  K=" K 0 .r
    ."  workers=" pool-nw @ 0 .r
    ."  B=" B 0 .r
    ."  rep=" i 0 .r
    ."  seq_us=" dt-seq 0 .r
    ."  bat_us=" dt-bat 0 .r cr
  loop

  xbuf free throw  xqbuf free throw  ybuf free throw ;

: run-08b-kernels ( -- )
  s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" brain-open
  30000 pool-set-spin
  8 pool-init

  \ Group 1: 18 recurrent ffn_gate Q8_0 [3584, 1024] (70.2 MB)
  0 { idx }
  24 0 do
    i 1+ 4 mod 0<> if
      i s" ffn_gate.weight" blk-tensor-tid ktids idx cells + !
      idx 1+ to idx
    then
  loop
  s" qwen08b_q8_ffn_gate" idx 3584 1024 8  1 5 bench-tensor-group
  s" qwen08b_q8_ffn_gate" idx 3584 1024 8  2 5 bench-tensor-group
  s" qwen08b_q8_ffn_gate" idx 3584 1024 8  4 5 bench-tensor-group
  s" qwen08b_q8_ffn_gate" idx 3584 1024 8  8 5 bench-tensor-group
  s" qwen08b_q8_ffn_gate" idx 3584 1024 8 16 5 bench-tensor-group

  \ Group 2: 6 full-attn attn_q F16 [4096, 1024] (50.3 MB)
  0 to idx
  6 0 do
    i 4 * 3 + s" attn_q.weight" blk-tensor-tid ktids idx cells + !
    idx 1+ to idx
  loop
  s" qwen08b_f16_attn_q" idx 4096 1024 1  1 5 bench-tensor-group
  s" qwen08b_f16_attn_q" idx 4096 1024 1  2 5 bench-tensor-group
  s" qwen08b_f16_attn_q" idx 4096 1024 1  4 5 bench-tensor-group
  s" qwen08b_f16_attn_q" idx 4096 1024 1  8 5 bench-tensor-group
  s" qwen08b_f16_attn_q" idx 4096 1024 1 16 5 bench-tensor-group

  pool-destroy
  brain-close ;

: run-27b-kernels ( -- )
  s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" brain-open
  30000 pool-set-spin
  10 pool-init

  \ Group 3: 8 layers of ffn_gate Q8_0 [17408, 5120] (757.6 MB >> L2+SLC!)
  8 0 do
    i s" ffn_gate.weight" blk-tensor-tid ktids i cells + !
  loop
  s" qwen27b_q8_ffn_gate" 8 17408 5120 8  1 3 bench-tensor-group
  s" qwen27b_q8_ffn_gate" 8 17408 5120 8  2 3 bench-tensor-group
  s" qwen27b_q8_ffn_gate" 8 17408 5120 8  4 3 bench-tensor-group
  s" qwen27b_q8_ffn_gate" 8 17408 5120 8  8 3 bench-tensor-group
  s" qwen27b_q8_ffn_gate" 8 17408 5120 8 16 3 bench-tensor-group

  \ Group 4: 8 recurrent layers of attn_qkv Q8_0 [10240, 5120] (445.6 MB >> L2+SLC!)
  0 { idx }
  12 0 do
    i 1+ 4 mod 0<> idx 8 < and if
      i s" attn_qkv.weight" blk-tensor-tid ktids idx cells + !
      idx 1+ to idx
    then
  loop
  s" qwen27b_q8_attn_qkv" 8 10240 5120 8  1 3 bench-tensor-group
  s" qwen27b_q8_attn_qkv" 8 10240 5120 8  2 3 bench-tensor-group
  s" qwen27b_q8_attn_qkv" 8 10240 5120 8  4 3 bench-tensor-group
  s" qwen27b_q8_attn_qkv" 8 10240 5120 8  8 3 bench-tensor-group
  s" qwen27b_q8_attn_qkv" 8 10240 5120 8 16 3 bench-tensor-group

  \ Group 5: 4 full-attention layers of attn_q BF16 [12288, 5120] (503.3 MB >> L2+SLC!)
  4 0 do
    i 4 * 3 + s" attn_q.weight" blk-tensor-tid ktids i cells + !
  loop
  s" qwen27b_bf16_attn_q" 4 12288 5120 30  1 3 bench-tensor-group
  s" qwen27b_bf16_attn_q" 4 12288 5120 30  2 3 bench-tensor-group
  s" qwen27b_bf16_attn_q" 4 12288 5120 30  4 3 bench-tensor-group
  s" qwen27b_bf16_attn_q" 4 12288 5120 30  8 3 bench-tensor-group
  s" qwen27b_bf16_attn_q" 4 12288 5120 30 16 3 bench-tensor-group

  pool-destroy
  brain-close ;

run-08b-kernels
run-27b-kernels
." KBENCH_DONE" cr
bye
