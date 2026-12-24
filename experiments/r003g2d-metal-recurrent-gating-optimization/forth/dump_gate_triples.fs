require ../../../forthbrain.fs
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: env-u ( a u def -- n ) { a u def } a u getenv dup 0= if 2drop def exit then 0 0 2swap >number nip 0= if d>s else 2drop def then ;
: env-s ( a u da du -- a u ) { a u da du } a u getenv dup 0= if 2drop da du then ;

200000 constant MAXE
Create triples MAXE 12 * allot
Create pbuf 64 cells allot
Variable tcount 0 tcount !
0 Value orig-gate
: my-gate ( alpha dtb a g n -- )
  { al dt a g n }
  n 0 ?do
    tcount @ MAXE < if
      tcount @ 12 * triples + { p }
      al i 4 * + sf@ p sf!
      dt i 4 * + sf@ p 4 + sf!
      a  i 4 * + sf@ p 8 + sf!
      1 tcount +!
    then
  loop
  al dt a g n orig-gate execute ;

: main ( -- )
  { | ma mu nw d0 f0 out-a out-u fd }
  depth to d0 fdepth to f0
  s" G4_MODEL" getenv dup 0= if 2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" then to mu to ma
  s" OUT_FILE" s" /tmp/gate_triples.bin" env-s to out-u to out-a
  s" G4_WORKERS" 8 env-u to nw
  ma mu 256 fb-load
  nw fb-set-workers
  fb-use-native
  s" forthbrain-parallel-r002-gemm" find-name ?dup if nw swap name>interpret execute then
  s" forthbrain-elem-on" opt-run
  s" op-ssm-gate" find-name name>interpret defer@ to orig-gate
  s" ' my-gate is op-ssm-gate" evaluate
  8 fb-set-batch-size
  fb-sampler-greedy
  17 0 ?do 760 i 37 * + 5000 mod 100 + pbuf i cells + ! loop
  0 tcount !
  pbuf 17 2 fb-generate-tokens drop
  out-a out-u w/o create-file throw to fd
  triples tcount @ 12 * fd write-file throw
  fd close-file throw
  cr ." DUMP model=" fb-model-config$ type ." elements=" tcount @ . ." bytes=" tcount @ 12 * . cr
  fb-close
  ." DEPTH=" depth d0 - . ." FDEPTH=" fdepth f0 - . cr ;
main bye
