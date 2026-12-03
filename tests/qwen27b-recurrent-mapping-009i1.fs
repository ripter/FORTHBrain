\ Experiment 009I.1 — target-dimension recurrent head mapping.
\
\ Runs the portable DeltaNet operation with the actual target geometry
\   n_v=48 value heads, n_k=16 key heads, s_k=128,
\ including a non-zero initial state, one decay/predict/correct/output step.
\ The Python validator checks head h against key head h mod 16 and confirms that
\ other plausible mappings do not reproduce the result.

require ../src/qwen35-recurrent.fs

Variable dfd
: dump-file ( addr n a u -- )
  w/o create-file throw dfd !  dfd @ write-file throw  dfd @ close-file throw ;

48 constant NV
16 constant NK
128 constant SK

create st  NV SK * SK * cells allot
create qv  NK SK * cells allot
create kv  NK SK * cells allot
create vv  NV SK * cells allot
create decay NV 8 * allot
create beta  NV cells allot
create outv NV SK * cells allot

: fill-inputs ( -- )
  NV SK * SK * 0 ?do
    i 13 mod 6 - s>f 20e f/ st i 4 * + sf!
  loop
  NK SK * 0 ?do
    i 7 * 17 mod 8 - s>f 10e f/ qv i 4 * + sf!
    i 5 * 19 mod 9 - s>f 10e f/ kv i 4 * + sf!
  loop
  NV SK * 0 ?do
    i 11 * 23 mod 11 - s>f 10e f/ vv i 4 * + sf!
  loop
  NV 0 ?do
    9e i 3 mod s>f 0.01e f* f+ decay i 8 * + df!
    i 5 mod s>f 0.05e f* 0.5e f+ beta i 4 * + sf!
  loop ;

: dump-inputs ( -- )
  st NV SK * SK * 4 * s" build/009i1/rec-state-in.bin" dump-file
  qv NK SK * 4 * s" build/009i1/rec-q.bin" dump-file
  kv NK SK * 4 * s" build/009i1/rec-k.bin" dump-file
  vv NV SK * 4 * s" build/009i1/rec-v.bin" dump-file
  decay NV 8 * s" build/009i1/rec-decay.bin" dump-file
  beta NV 4 * s" build/009i1/rec-beta.bin" dump-file ;

fill-inputs
dump-inputs
st qv kv vv decay beta outv NV NK SK ssm-delta-f32
outv NV SK * 4 * s" build/009i1/rec-out.bin" dump-file
st NV SK * SK * 4 * s" build/009i1/rec-state-out.bin" dump-file
." RECURRENT_DONE=1" cr
bye
