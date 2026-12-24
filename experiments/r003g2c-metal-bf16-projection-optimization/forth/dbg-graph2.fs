\ R003.G.2C debug (not production): dump the first graph=2 batched BF16 Q
\ projection (M=12288) input/output under the a7 selector for offline compare.
require ../../../forthbrain.fs
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;
8192 constant MAXP
Create prompt-buf MAXP cells allot
Create dump-x 32 5120 4 * allot
Create dump-y 32 12288 4 * allot
Variable dump-B 0 dump-B !
: dump-flush ( -- )
  s" build/tmp/r003g2c/dbg2-x.bin" r/w create-file throw { fx }
  dump-x dump-B @ 5120 * 4 * fx write-file throw
  fx close-file throw
  s" build/tmp/r003g2c/dbg2-y.bin" r/w create-file throw { fy }
  dump-y dump-B @ 12288 * 4 * fy write-file throw
  fy close-file throw
  ." DUMPED B=" dump-B @ . cr ;
: dbg-matmul-bf16 ( W X Y B M K -- )
  { W X Y B M K }
  cr ." DBGCALL M=" M . ." K=" K . ." B=" B . ." X=" X . ." Y=" Y .
  M 12288 = B 32 <= and if B dump-B ! X dump-x B K * 4 * move then
  s" (metal-bf16-gemm)" find-name 0= if s" missing metal-bf16-gemm" exception throw then name>interpret execute
  M 12288 = B 32 = and if Y dump-y B M * 4 * move dump-flush then ;
: dbg-matmul-bf16-early ( W X Y B M K -- ) { W X Y B M K } cr ." DBGCALL0 M=" M . ." B=" B . ;
: bind-defer ( xt a u -- )
  find-name 0= if s" missing defer" exception throw then name>interpret >body ! ;
: main ( -- )
  { | ma mu nw }
  s" G4_MODEL" getenv dup 0= if 2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" then to mu to ma
  s" G4_WORKERS" 10 env-u to nw
  ma mu 4096 fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" find-name ?dup if name>interpret execute then
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-graph-layer" opt-run
  s" metal-use-bf16-auto" opt-run
  s" DBG_SEL" getenv dup 0= if 2drop s" a7" then
  2dup s" inc" str= if 2drop s" metal-use-bf16-inc" opt-run else 2drop s" metal-use-bf16-a7" opt-run then
  32 fb-set-batch-size
  fb-sampler-greedy
  ['] dbg-matmul-bf16 s" op-matmul-bf16" bind-defer
  fb-reset
  248045 8678 198 18844 10926 9522 321 57879 13 248046
  198 248045 846 198 814 20139 303 2250 2716 16916
  3387 3069 41275 4779 32288 2485 82 211342 45157 3349
  3992 1558 3817 9191 383 13540 11 321 30982 829
  7320 494 3074 33686 16401 13 248046 198 248045 74455
  198 248068 271 248069 271
  prompt-buf 55 1 fb-generate-tokens drop
  ." DBG_DONE graph=" fb-gpu-graph-mode$ type ."  bf16_kernel=" fb-gpu-bf16-kernel$ type
  ."  a7_calls=" fb-gpu-bf16-a7-calls . cr
  fb-close ;
main bye
