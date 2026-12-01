\ FORTHBrain Experiment 009 — Runnable autotuning demonstration.
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast examples/autotune-demo.fs
\
\ The tuner, correctness gate, selection policy, profile validation, and apply/
\ restore logic are all in src/autotune.fs (Forth). This file only drives them.

require ../src/autotune.fs

Create demo-ids 8 cells allot
Create demo-out-a 8 cells allot
Create demo-out-b 8 cells allot
Create demo-logits 49152 floats allot

: demo-init-ids 8 0 do 100 i 10 * + demo-ids i cells + ! loop ;
: demo-gen ( out -- )
  { out }
  kv-reset
  demo-ids 8 demo-logits model-cached-prefill
  demo-logits 49152 logits-argmax out 0 cells + !
  3 0 do
    out i cells + @ demo-logits model-cached-step
    demo-logits 49152 logits-argmax out i 1+ cells + !
  loop ;
: demo-print-gen ( out -- )
  { out } ." ids=[" 4 0 do out i cells + @ . loop ." ]" cr ;

." === 1. Open reference Brain; inspect hardware/model identity and current ops ===" cr
s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
8 model-alloc
at-hw-build at-hw-cores-read at-brain-id-build at-brain-sha-build
." hardware=" at-hw-id type cr
." brain=" at-brain-id type cr
." gguf_sha256=" at-brain-sha type cr
forthbrain-ops-info

." === 2. Bounded autotuning session (staged, correctness-gated) ===" cr
demo-init-ids
9 at-set-reps
at-tune
at-write-raw

." === 3. Apply selected configuration through existing operation boundaries ===" cr
at-apply-selected
." q4_gemv=" action-of matvec-q4-q8 .xt-name cr
." q8_gemv=" action-of op-matvec-q8_0 .xt-name cr
." q41_gemv=" action-of op-matvec-q4_1 .xt-name cr
." attn_cached=" action-of op-attn-cached .xt-name cr
." workers=" at-sel-workers @ 0 .r ." spin=" at-sel-spin @ 0 .r cr

." === 4. Generate tokens under the selected configuration ===" cr
128 kv-alloc
demo-out-a demo-gen
." selected_tokens=" demo-out-a demo-print-gen

." === 5. Save profile, restore original configuration, reload and re-apply ===" cr
at-default-profile-path at-profile-save
." saved_profile=" at-default-profile-path type cr
at-config-restore
." restored_q4=" action-of matvec-q4-q8 .xt-name cr
at-default-profile-path at-profile-load
." profile_load_us=" at-profile-load-us @ 0 .r cr
at-profile-apply
." reapplied_q4=" action-of matvec-q4-q8 .xt-name cr
demo-out-b demo-gen
." reloaded_tokens=" demo-out-b demo-print-gen
." roundtrip_match=" demo-out-a 0 cells + @ demo-out-b 0 cells + @ = demo-out-a 1 cells + @ demo-out-b 1 cells + @ = and demo-out-a 2 cells + @ demo-out-b 2 cells + @ = and demo-out-a 3 cells + @ demo-out-b 3 cells + @ = and . cr

." === 6. Clean shutdown; profile remains under build/autotune ===" cr
at-config-restore
kv-free at-free model-free brain-close
." done" cr
bye
