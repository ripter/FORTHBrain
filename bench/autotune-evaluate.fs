\ FORTHBrain Experiment 009 — Independent evaluation of configurations A/B/C/D.
\ Uses the existing KV-cache prefill/step boundaries directly (no tokenizer needed).
\ Run from repository root:
\   FORTHBRAIN_LIBDIR="$PWD/build" gforth-fast bench/autotune-evaluate.fs

require ../src/autotune.fs

Create ev-ids 1024 cells allot
Create ev-ctx-ids 1023 cells allot
Variable ev-np 0 ev-np !
Create ev-logits 49152 floats allot
Create ev-out 32 cells allot
Variable ev-ngen 0 ev-ngen !
Create ev-ctxs 16 , 128 , 384 , 768 , 1023 ,
5 constant EV-NCTX

: ev-fill-prompt ( -- )
  0 ev-np !
  16 0 do
    100 i 100 * + ev-ids i cells + !
  loop
  16 ev-np ! ;

: ev-name$ ( id -- c-addr u )
  { id }
  id 0 = if s" A-portable" else
  id 1 = if s" B-native" else
  id 2 = if s" C-autotuned" else
  s" D-manual-strong" then then then ;

: ev-fill-ctx ( n -- )
  { n } n 0 do ev-ids i ev-np @ mod cells + @ ev-ctx-ids i cells + ! loop ;

: ev-configure ( id -- )
  { id }
  id 0 = if forthbrain-use-portable then
  id 1 = if forthbrain-use-native then
  id 2 = if at-default-profile-path at-profile-load at-profile-apply then
  id 3 = if forthbrain-use-native 8 model-parallel-all-on attn-use-neon-gqa3 then ;

Variable ev-id
Variable ev-prefill
Variable ev-decode
Variable ev-t0
Variable ev-ctx
Variable ev-sum

: ev-dispatch ( id -- )
  ev-id !
  ev-id @ 2 = ev-id @ 3 = or if
    pool-active @ if
      0 ev-sum !
      15 0 do
        utime drop pool-dispatch-empty utime drop swap - ev-sum +! 
      loop
      ." DISPATCH config=" ev-id @ ev-name$ type ." us=" ev-sum @ 15 / . cr
    then
  then ;

: ev-scales ( id -- )
  ev-id !
  ev-id @ 0 = if 2 else EV-NCTX then { nctx }
  nctx 0 do
    i ev-ctxs swap cells + @ ev-ctx !
    kv-reset
    ev-ctx @ ev-fill-ctx
    utime drop ev-t0 !
    ev-ctx-ids ev-ctx @ 0 model-cached-prefill
    utime drop ev-t0 @ -
    ." SCALE config=" ev-id @ ev-name$ type ." ctx=" ev-ctx @ . ." prefill_us=" . cr
  loop ;

: ev-one ( id -- )
  ev-id !
  ev-id @ ev-configure
  kv-reset
  utime drop ev-t0 !
  ev-ids ev-np @ ev-logits model-cached-prefill
  utime drop ev-t0 @ - ev-prefill !
  utime drop ev-t0 !
  ev-logits 49152 logits-argmax ev-out 0 cells + !
  1 ev-ngen !
  7 0 do
    ev-out i cells + @ ev-logits model-cached-step
    ev-logits 49152 logits-argmax ev-out i 1+ cells + !
    1 ev-ngen +!
  loop
  utime drop ev-t0 @ - ev-decode !
  ." EVAL config=" ev-id @ ev-name$ type
  ." prefill_us=" ev-prefill @ .
  ." decode_us=" ev-decode @ .
  ." total_us=" ev-prefill @ ev-decode @ + .
  ." tokens=" ev-ngen @ . ." ids="
  ev-ngen @ 0 do ev-out i cells + @ . loop
  cr
  ev-id @ ev-scales
  ev-id @ ev-dispatch ;

: ev-run ( -- )
  ev-fill-prompt
  s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
  ." open" cr
  8 model-alloc
  ." model" cr
  at-hw-build at-hw-cores-read at-brain-id-build at-brain-sha-build
  ." ids" cr
  at-alloc
  ." atalloc" cr
  at-prepare-workloads
  ." prep" cr
  at-register-defaults
  ." reg" cr
  1024 kv-alloc
  ." kv" cr
  ." PROMPT tokens=" ev-np @ . cr
  0 ev-one
  1 ev-one
  2 ev-one
  ." PROFILE tuning_us=" at-ld-tuning-us @ . ." load_us=" at-profile-load-us @ . cr
  3 ev-one
  kv-free model-free brain-close ;

ev-run
bye
