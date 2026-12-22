\ R003.F.4D — bounded memory/accounting probe (graph=3 and graph=4).
\ Env: G4_MODEL, G4_WORKERS, G4_CONTEXT, G4_GRAPH (3|4), G4_BACKEND (metal|native)
require ../../../forthbrain.fs

: dyn-xt ( a u -- xt ) find-name dup 0= if s" missing" exception throw then name>interpret ;
: dyn-call0 ( a u -- v ) dyn-xt execute ;
: dyn-var@ ( a u -- v ) dyn-xt execute @ ;
: opt-run ( a u -- ) find-name ?dup if name>interpret execute then ;
: env-u ( a u def -- n )
  { a u def } a u getenv dup 0= if 2drop def exit then
  0 0 2swap >number nip 0= if d>s else 2drop def then ;
: env-s ( a u da du -- a u )
  { a u da du } a u getenv dup 0= if 2drop da du then ;

Create pb 17 cells allot
: init-p 17 0 ?do 760 i 37 * + 5000 mod 100 + pb i cells + ! loop ;

: main ( -- )
  { | ma mu nw ctx grp live0 live1 }
  depth >r
  s" G4_MODEL" s" /Users/chrisrichards/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" env-s to mu to ma
  s" G4_WORKERS" 8 env-u to nw
  s" G4_CONTEXT" 4096 env-u to ctx
  s" G4_GRAPH" 4 env-u to grp
  init-p
  ma mu ctx fb-load
  nw fb-set-workers
  fb-use-metal
  nw s" forthbrain-parallel-r002-gemm" dyn-xt execute
  s" forthbrain-elem-on" opt-run
  s" mt-overlay-q8" opt-run
  s" metal-use-bf16-auto" opt-run
  grp 3 = if s" metal-use-graph-rec" opt-run else s" metal-use-graph-full" opt-run then
  32 fb-set-batch-size
  fb-sampler-greedy
  fb-gpu-live-buffers to live0
  pb 17 4 fb-generate-tokens drop
  fb-gpu-live-buffers to live1
  ." MEMORY"
  ."  model=" fb-model-config$ type
  ."  graph=" fb-gpu-graph-mode$ type
  ."  workers=" nw 0 .r
  ."  context_cap=" ctx 0 .r
  ."  prompt_n=" fb-last-prompt-tokens 0 .r
  ."  gen_n=" 4 0 .r
  ."  n_full=" s" q35-n-full" dyn-var@ 0 .r
  ."  n_linear=" s" q35r-n-linear" dyn-var@ 0 .r
  ."  n_head=" s" q35-n-head" dyn-var@ 0 .r
  ."  n_kv=" s" q35-n-kv" dyn-var@ 0 .r
  ."  hd=" s" q35-hd" dyn-var@ 0 .r
  ."  kv_dim=" s" q35-kv-dim" dyn-var@ 0 .r
  ."  kv_len=" s" q35-kv-len-v" dyn-var@ 0 .r
  ."  kv_alloc_b=" s" mt4-stat-kv-allocated-bytes" dyn-call0 0 .r
  ."  kv_populated_b=" s" mt4-stat-kv-populated-bytes" dyn-call0 0 .r
  ."  kv_scratch_b=" s" mt4-stat-scratch-allocated-bytes" dyn-call0 0 .r
  ."  kv_writes=" s" mt4-kv-writes" dyn-var@ 0 .r
  ."  kv_uploads=" s" mt4-kv-uploads" dyn-var@ 0 .r
  ."  kv_downloads=" s" mt4-kv-downloads" dyn-var@ 0 .r
  ."  kv_upload_b=" s" mt4-kv-upload-bytes" dyn-var@ 0 .r
  ."  kv_download_b=" s" mt4-kv-download-bytes" dyn-var@ 0 .r
  ."  kv_rope_build_us=" s" mt4-stat-rope-build-us" dyn-call0 0 .r
  ."  attn_blocks=" s" mt4-stat-attn-blocks" dyn-call0 0 .r
  ."  attn_batch_blocks=" s" mt4-stat-attn-batch-blocks" dyn-call0 0 .r
  ."  attn_fallbacks=" s" mt4-stat-attn-fallbacks" dyn-call0 0 .r
  ."  gx_arena_b=" s" gx-default-ctx" dyn-call0 dup if s" gx-arena-bytes" dyn-xt execute else drop 0 then 0 .r
  ."  gx_rec_b=" s" gx-default-ctx" dyn-call0 dup if s" gx-rec-bytes" dyn-xt execute else drop 0 then 0 .r
  ."  mapped_b=" fb-gpu-mapped-bytes 0 .r
  ."  copied_b=" fb-gpu-weight-bytes 0 .r
  ."  weight_bufs=" fb-gpu-weight-buffers 0 .r
  ."  live_bufs_after_run=" live1 0 .r
  ."  close_live_bufs=" fb-gpu-live-buffers 0 .r
  ."  close_live_grps=" fb-gpu-live-groups 0 .r
  cr
  fb-close
  ." CLOSE live_bufs=" fb-gpu-live-buffers 0 .r
  ."  live_grps=" fb-gpu-live-groups 0 .r
  ."  stack=" depth r> - . cr ;
main bye
