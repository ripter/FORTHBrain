\ FORTHBrain Experiment 007D — Interactive Native Cached Attention REPL Demonstration
\
\ Single continuous Gforth session (zero restarts):
\   1. Open SmolLM2-135M and allocate persistent FP32 KV cache (cap=512).
\   2. Generate 16 chat tokens using Experiment 007C portable cached attention.
\   3. Switch live to Experiment 007D native NEON cached attention (`attn-use-neon-stages`),
\      verify cache validity policy detects the change, rebuild, and generate again.
\   4. Also inspect shared GQA-3 (`attn-use-neon-gqa3`) and return to `attn-use-neon-stages`.
\   5. Install a user-defined attention intervention (`mask-head0-attn`: zeroes query head 0's
\      attention output), rebuild cache, observe changed predictions, then restore native
\      attention, rebuild, and confirm exact reproduction of the native baseline!
\
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/attn-repl-demo.fs

require ../src/generate-cached.fs

Create nat-base-ids 64 cells allot
Variable nat-base-n

: save-ids ( -- )
  cgen-n-gen @ nat-base-n !
  cgen-n-gen @ 0 ?do cgen-out-ids i cells + @ nat-base-ids i cells + ! loop ;

: .ids ( -- )
  ."   gen_ids=[ " cgen-n-gen @ 0 ?do cgen-out-ids i cells + @ 0 .r space loop ." ]" cr ;

: ids-match? ( -- flag )
  cgen-n-gen @ nat-base-n @ <> if false exit then
  cgen-n-gen @ 0 ?do
    cgen-out-ids i cells + @ nat-base-ids i cells + @ <> if false unloop exit then
  loop true ;

\ User-defined attention intervention: zeroes query head 0 output (elements 0..head_dim-1)
0 Value orig-attn-xt
: mask-head0-attn ( Q Kl Vl out pos nh nkv hd sbuf -- )
  { Q Kl Vl out pos nh nkv hd sbuf }
  Q Kl Vl out pos nh nkv hd sbuf orig-attn-xt execute
  out hd 4 * 0 fill ;

: run-demo ( -- )
  ." === 1. Open SmolLM2-135M & allocate persistent FP32 KV cache (cap=512, 4T_lmhead) ===" cr
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
  512 cgen-alloc
  4 model-parallel-lmhead-on
  brain-info
  kv-info

  ." === 2. Generate 16 chat tokens using PORTABLE cached attention ===" cr
  attn-use-portable
  ."   op-attn-cached -> " action-of op-attn-cached .xt-name cr
  ."   [Portable attn]: "
  s" What is the capital of France?" 16 generate-chat-cached drop cr
  .ids
  ."   portable prefill_us=" cgen-prefill-us @ 0 .r
  ."  decode_fwd_us=" cgen-decode-fwd-us @ 0 .r
  ."  total_us=" cgen-total-us @ 0 .r cr

  ." === 3. Switch live to NATIVE NEON cached attention -> stale detected -> generate ===" cr
  attn-use-neon-stages
  ."   op-attn-cached -> " action-of op-attn-cached .xt-name cr
  ."   kv-valid? before rebuild = " kv-valid? if ." yes" else ." no (STALE DETECTED!)" then cr
  ."   [Native neon-stages]: "
  s" What is the capital of France?" 16 generate-chat-cached drop cr
  save-ids .ids
  ."   native prefill_us=" cgen-prefill-us @ 0 .r
  ."  decode_fwd_us=" cgen-decode-fwd-us @ 0 .r
  ."  total_us=" cgen-total-us @ 0 .r cr

  ." === 4. Inspect shared GQA-3 candidate (`attn-use-neon-gqa3`) ===" cr
  attn-use-neon-gqa3
  ."   op-attn-cached -> " action-of op-attn-cached .xt-name cr
  ."   [Native neon-gqa3]: "
  s" What is the capital of France?" 16 generate-chat-cached drop cr
  .ids
  ."   gqa3 prefill_us=" cgen-prefill-us @ 0 .r
  ."  decode_fwd_us=" cgen-decode-fwd-us @ 0 .r
  ."  total_us=" cgen-total-us @ 0 .r cr

  ." === 5. Install user attention intervention (`mask-head0-attn`: ablate head 0) ===" cr
  attn-use-neon-stages
  action-of op-attn-cached to orig-attn-xt
  ['] mask-head0-attn is op-attn-cached
  ."   op-attn-cached -> " action-of op-attn-cached .xt-name cr
  ."   kv-valid? after installing mask-head0-attn = " kv-valid? if ." yes" else ." no (STALE DETECTED!)" then cr
  ."   [Intervened head-0 masked]: "
  s" What is the capital of France?" 16 generate-chat-cached drop cr
  .ids

  ." === 6. Restore native cached attention & confirm exact baseline reproduction ===" cr
  orig-attn-xt is op-attn-cached
  ."   op-attn-cached -> " action-of op-attn-cached .xt-name cr
  ."   [Restored neon-stages]: "
  s" What is the capital of France?" 16 generate-chat-cached drop cr
  .ids
  ."   Restored==NativeBaseline exact token match: "
  ids-match? if ." EXACT_MATCH" else ." MISMATCH" then cr

  ." === 7. Clean shutdown ===" cr
  model-parallel-off
  cgen-free
  brain-close
  ."   brain-open?=" brain-open? . ." kv-ready=" kv-ready @ . cr ;

run-demo bye
