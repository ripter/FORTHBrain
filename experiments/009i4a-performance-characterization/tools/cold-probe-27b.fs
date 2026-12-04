\ Experiment 009I.4A — Cold vs Warm 27B Single-Token & Active-Ops Probe
require ../../forthbrain.fs

: .kv-u ( c-addr u u -- ) -rot type ." =" 0 .r cr ;

Variable t-open0
Variable open-us
: open-27b-timed ( -- )
  s" FB_QWEN_MODEL" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then
  fb-use-native
  utime drop t-open0 !
  128 fb-open-experimental-27b
  utime drop t-open0 @ - open-us ! ;

open-27b-timed

Create p-toks 16 cells allot
0 Value p-logits

: run-cold-warm ( -- )
  s" OPEN_TOTAL_US" open-us @ .kv-u
  s" BRAIN_OPEN_US" brain-open-us @ .kv-u
  s" GGUF_META_US"  g-meta-us @ .kv-u
  s" GGUF_TDIR_US"  g-tdir-us @ .kv-u
  s" FILE_BYTES"    brain-file-size .kv-u
  s" ALLOC_BYTES"   q35m-alloc-bytes .kv-u
  s" STATE_BYTES"   arch-context-bytes .kv-u
  s" SCRATCH_BYTES" arch-model-scratch-bytes .kv-u
  s" TOK_MEM_BYTES" tok-mem-usage .kv-u
  s" EXEC_KIND"     fb-execution-kind .kv-u
  s" WORKERS"       fb-worker-count .kv-u
  s" BF16_ACT_MODE" bf16-act-mode .kv-u
  ." PROFILE=" fb-profile$ type cr
  ." OPS_BEGIN" cr
  arch-ops-info
  ."   op-select-token  -> " action-of op-select-token .xt-name cr
  ." OPS_END" cr

  fb-model-vocab 4 * allocate throw to p-logits
  760 p-toks !

  \ Pass 0 (cold) through Pass 5 (warm): trunk + logits + greedy sample
  6 0 do
    utime drop { tr0 }
    fb-reset
    utime drop tr0 - { rst-us }

    utime drop { tt0 }
    760 q35m-core
    utime drop tt0 - { trunk-us }

    utime drop { tl0 }
    p-logits q35m-logits
    utime drop tl0 - { logits-us }

    utime drop { ts0 }
    p-logits fb-model-vocab op-select-token { top1 }
    utime drop ts0 - { sample-us }

    ." PASS=" i 0 .r
    ."  RESET_US=" rst-us 0 .r
    ."  TRUNK_US=" trunk-us 0 .r
    ."  LOGITS_US=" logits-us 0 .r
    ."  SAMPLE_US=" sample-us 0 .r
    ."  STEP_TOTAL_US=" trunk-us logits-us + sample-us + 0 .r
    ."  TOP1=" top1 0 .r cr
  loop

  p-logits free throw
  fb-close ;

run-cold-warm
bye
