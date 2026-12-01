\ 009A.1 — complete portable reference-model execution.
\ Run from an isolated tree with no Apple numerical libraries:
\   FORTHBRAIN_PORTABLE_CORE=1 gforth-fast tests/portable-complete.fs
include ../src/generate-cached.fs
include ../src/act-probe.fs

: sv ( a n path-a path-u -- ) w/o create-file throw >r r@ write-file throw r> close-file throw ;
: .ids ( addr n -- ) 0 do dup i cells + @ . loop drop ;

s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" brain-open
256 cgen-alloc
forthbrain-use-portable
." PORTABLE_Q4=" action-of matvec-q4-q8 .xt-name cr
." PORTABLE_ATTN=" action-of op-attn-cached .xt-name cr

Create ids 64 cells allot
Create logits 49152 floats allot
Variable np
s" The capital of France is" ids 64 true false tok-encode np !
." PROMPT_TOKENS=" np @ . ." IDS="
ids np @ .ids cr

\ Numerical agreement data: cached prefill logits for the prompt.
cgen-reset
ids np @ cgen-logits-buf model-cached-prefill
s" mkdir -p build/portable-check" system
cgen-logits-buf model-vocab-size 4 * s" build/portable-check/forth-logits.bin" sv
." LOGITS_WRITTEN=1" cr

\ Complete cached generation (tokenize -> prefill -> sample -> decode).
cgen-reset
ids np @ 2 cgen-from-tokens Value ngen
." GEN_TOKENS=" ngen . ." IDS=" cgen-out-ids ngen .ids cr
." GEN_TEXT=" cgen-out-ids 0 cells + @ model-token-piece type cr

\ Observation.
act-obs-alloc
0 act-obs-enable
cgen-reset
ids np @ 1 cgen-from-tokens drop
0 act-obs-disable
." OBS_BLK0_ELEM0=" 0 0 act-obs@ f. cr

\ Intervention, then exact restoration.
cgen-reset
ids np @ 1 cgen-from-tokens Value base-ngen
cgen-out-ids 0 cells + @ Value base-tok
act-install
0e 0 0 ACT-OP-SET ACT-POS-ALL 0 act-int-set
cgen-reset
ids np @ 1 cgen-from-tokens Value int-ngen
cgen-out-ids 0 cells + @ Value int-tok
act-int-clear
act-restore
cgen-reset
ids np @ 1 cgen-from-tokens Value rest-ngen
cgen-out-ids 0 cells + @ Value rest-tok
." BASELINE_TOK=" base-tok . ." INTERVENED_TOK=" int-tok . ." RESTORED_TOK=" rest-tok . cr
." RESTORED_EXACT=" base-tok rest-tok = base-ngen rest-ngen = and . cr
." OBS_BYTES=" act-obs-bytes @ . cr
." PORTABLE_COMPLETE_OK" cr
cgen-free brain-close
bye
