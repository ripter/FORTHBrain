require ../../../forthbrain.fs
: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
Create p1 1 cells allot
: init-p1 760 p1 ! ;
: diff32 ( a b n -- nd ) { a b n | nd } 0 to nd n 0 ?do a i 4 * + l@ b i 4 * + l@ <> if nd 1+ to nd then loop nd ;

\ captured CPU layer-0/token-0 values (sizes are model dims fixed for 0.8B)
Create cap-pre 6144 4 * allot
Create cap-post 6144 4 * allot
Create cap-beta 16 4 * allot
Create cap-g 16 4 * allot
Create cap-qk 4096 4 * allot
Create cap-attn 2048 4 * allot
Create cap-norm 2048 4 * allot
Create cap-gated 2048 4 * allot
Create tmpf 4 allot

0 Value orig-sig  0 Value orig-gate 0 Value orig-conv
0 Value orig-delta 0 Value orig-silu
Variable n-sig 0 n-sig !  Variable n-gate 0 n-gate !  Variable n-conv 0 n-conv !
Variable n-delta 0 n-delta ! Variable n-silu 0 n-silu !

: wrap-sig ( vec n -- ) { vec n }
  vec n orig-sig execute
  n-sig @ 0= if vec cap-beta n 4 * move then
  1 n-sig +! ;
: wrap-gate ( alpha dtb a g n -- ) { alpha dtb a g n }
  alpha dtb a g n orig-gate execute
  n-gate @ 0= if g cap-g n 4 * move then
  1 n-gate +! ;
: wrap-conv ( x hist out newhist w cd kk -- ) { x hist out newhist w cd kk }
  n-conv @ 0= if x cap-pre cd 4 * move then
  x hist out newhist w cd kk orig-conv execute
  n-conv @ 0= if out cap-post cd 4 * move then
  1 n-conv +! ;
: wrap-delta ( state q k v decay beta out nv nk sk -- )
  { st q k v decay beta out nv nk sk }
  n-delta @ 0= if
    q cap-qk nk sk * 4 * move
    k cap-qk nk sk * 4 * + nk sk * 4 * move
  then
  st q k v decay beta out nv nk sk orig-delta execute
  n-delta @ 0= if out cap-attn nv sk * 4 * move then
  1 n-delta +! ;
: wrap-silu ( gate up dst n -- ) { gate up dst n }
  n-silu @ 0= if up cap-norm n 4 * move then
  gate up dst n orig-silu execute
  n-silu @ 0= if dst cap-gated n 4 * move then
  1 n-silu +! ;

: install-wrappers
  s" op-ssm-sigmoid" dyn-xt defer@ to orig-sig
  s" op-ssm-gate" dyn-xt defer@ to orig-gate
  s" op-ssm-conv" dyn-xt defer@ to orig-conv
  s" op-ssm-delta" dyn-xt defer@ to orig-delta
  s" op-silu-mul" dyn-xt defer@ to orig-silu
  ['] wrap-sig   s" op-ssm-sigmoid" dyn-xt defer!
  ['] wrap-gate  s" op-ssm-gate" dyn-xt defer!
  ['] wrap-conv  s" op-ssm-conv" dyn-xt defer!
  ['] wrap-delta s" op-ssm-delta" dyn-xt defer!
  ['] wrap-silu  s" op-silu-mul" dyn-xt defer! ;
: restore-wrappers
  orig-sig s" op-ssm-sigmoid" dyn-xt defer!
  orig-gate s" op-ssm-gate" dyn-xt defer!
  orig-conv s" op-ssm-conv" dyn-xt defer!
  orig-delta s" op-ssm-delta" dyn-xt defer!
  orig-silu s" op-silu-mul" dyn-xt defer! ;

: cmp-obs ( cap n na nu -- )
  { cap n na nu | ctx cnt nd first }
  s" gx-default-ctx" dyn-call0 to ctx
  ctx s" gx-obs-count" dyn-xt execute to cnt
  ." TAP " na nu type ." obs_cnt=" cnt . ." expected=" n .
  0 to nd -1 to first
  n 0 ?do
    ctx i s" gx-obs@" dyn-xt execute tmpf sf!
    cap i 4 * + l@ $ffffffff and tmpf l@ $ffffffff and <> if
      nd 0= if i to first then
      nd 1+ to nd
    then
  loop
  ." diffs=" nd . ." first=" first . cr ;
: enable-tap ( tap -- )
  s" gx-default-ctx" dyn-call0 swap 0 0 s" gx-obs-enable-tap" dyn-xt execute ;
: disable-tap s" gx-default-ctx" dyn-call0 s" gx-obs-disable" dyn-xt execute ;
: run
  { | d0 fd0 nv ctx }
  depth to d0 fdepth to fd0
  init-p1
  s" FORTHBRAIN_QWEN35_08B" getenv dup 0= if
    2drop s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then 128 fb-load
  8 fb-set-workers
  fb-use-metal
  8 s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run
  32 fb-set-batch-size
  fb-sampler-greedy
  fb-model-vocab to nv
  s" gx-default-ctx" dyn-call0 to ctx
  install-wrappers
  s" metal-use-graph-layer" opt-run
  fb-reset p1 1 1 fb-generate-tokens drop
  restore-wrappers
  ." CPU captures: sig=" n-sig @ . ." gate=" n-gate @ . ." conv=" n-conv @ . ." delta=" n-delta @ . ." silu=" n-silu @ . cr
  s" metal-use-graph-rec" opt-run
  s" mt-rec-ensure-state" opt-run
  \ tap PRE-CONV 8
  8 enable-tap fb-reset p1 1 1 fb-generate-tokens drop cap-pre 6144 s" PRE-CONV" cmp-obs disable-tap
  9 enable-tap fb-reset p1 1 1 fb-generate-tokens drop cap-post 6144 s" POST-CONV" cmp-obs disable-tap
  10 enable-tap fb-reset p1 1 1 fb-generate-tokens drop cap-beta 16 s" BETA" cmp-obs disable-tap
  11 enable-tap fb-reset p1 1 1 fb-generate-tokens drop cap-g 16 s" SSM-G" cmp-obs disable-tap
  12 enable-tap fb-reset p1 1 1 fb-generate-tokens drop cap-qk 4096 s" SSM-QK" cmp-obs disable-tap
  13 enable-tap fb-reset p1 1 1 fb-generate-tokens drop cap-attn 2048 s" SSM-ATTN" cmp-obs disable-tap
  14 enable-tap fb-reset p1 1 1 fb-generate-tokens drop cap-norm 2048 s" SSM-NORM" cmp-obs disable-tap
  15 enable-tap fb-reset p1 1 1 fb-generate-tokens drop cap-gated 2048 s" SSM-GATED" cmp-obs disable-tap
  fb-close
  depth d0 - . ." depth_delta" cr ;
run
bye
