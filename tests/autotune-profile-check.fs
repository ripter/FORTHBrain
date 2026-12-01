\ Experiment 009 focused profile / cache / intervention / generation checks.
require ../src/autotune.fs

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
8 model-alloc
at-hw-build at-hw-cores-read at-brain-id-build at-brain-sha-build
at-alloc at-prepare-workloads at-register-defaults

: tryload ( c-addr u -- )
  ." TRY " 2dup type ." -> "
  ['] at-profile-load catch dup 0= if ." LOADED" else ." REJECTED" then . cr ;

." === profile rejection ===" cr
s" build/autotune/bad-hw.json" tryload
s" build/autotune/bad-brain.json" tryload
s" build/autotune/bad-version.json" tryload
s" build/autotune/bad-workers.json" tryload
s" build/autotune/bad-q4.json" tryload
s" build/autotune/bad-status.json" tryload
s" build/autotune/bad-quant.json" tryload

\ Custom user intervention must survive profile application.
0 Value orig-cblk
action-of op-transformer-block-cached to orig-cblk
: my-cblk ( inp out pos blk -- )
  { inp out pos blk }
  inp out pos blk orig-cblk execute ;
' my-cblk is op-transformer-block-cached

64 kv-alloc
." KV_BEFORE=" kv-valid? . cr
s" build/autotune/direct-workers1.json" at-profile-load
at-config-save
at-profile-apply
." KV_AFTER_APPLY=" kv-valid? . cr
." CUSTOM_PRESERVED=" action-of op-transformer-block-cached ' my-cblk = . cr
." APPLIED_Q4=" action-of matvec-q4-q8 .xt-name cr
kv-reset
." KV_AFTER_RESET=" kv-valid? . cr

\ Generation path through the existing cached boundaries (no tokenizer dependency).
Create gen-ids 8 cells allot
Create gen-out-a 8 cells allot
Create gen-out-b 8 cells allot
Create gen-logits 49152 floats allot
: init-gen-ids 8 0 do 100 i 10 * + gen-ids i cells + ! loop ;
init-gen-ids

: gen-four ( out-addr -- )
  { out }
  kv-reset
  gen-ids 8 gen-logits model-cached-prefill
  gen-logits 49152 logits-argmax out 0 cells + !
  3 0 do
    out i cells + @ gen-logits model-cached-step
    gen-logits 49152 logits-argmax out i 1+ cells + !
  loop ;
gen-out-a gen-four
." GEN_A=" gen-out-a 0 cells + @ . gen-out-a 1 cells + @ . gen-out-a 2 cells + @ . gen-out-a 3 cells + @ . cr

at-config-restore
orig-cblk is op-transformer-block-cached
forthbrain-use-native
gen-out-b gen-four
." GEN_B=" gen-out-b 0 cells + @ . gen-out-b 1 cells + @ . gen-out-b 2 cells + @ . gen-out-b 3 cells + @ . cr
." GEN_MATCH=" gen-out-a 0 cells + @ gen-out-b 0 cells + @ = gen-out-a 1 cells + @ gen-out-b 1 cells + @ = and gen-out-a 2 cells + @ gen-out-b 2 cells + @ = and gen-out-a 3 cells + @ gen-out-b 3 cells + @ = and . cr

\ Portable reference still exact on the representative q4 workload.
model-use-portable
at-tid-q4a @ brain-tensor-data drop at-q8x at-y-out at-q4a-m at-q4a-k gemv-q4-q8-scalar
at-y-out at-ref-q4a at-q4a-m at-maxabs-diff 0e f= ." PORTABLE_EXACT=" . cr

." PROFILE_CHECK_DONE" cr
at-free model-free brain-close
bye
