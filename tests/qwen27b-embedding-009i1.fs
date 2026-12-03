\ Experiment 009I.1 — bounded Q8_0 embedding-row validation on the 27B target.
\
\ Reads selected token rows and dumps the decoded F32 activations. It does not
\ allocate model state or execute any transformer layer.
\
\ Inputs (environment):
\   FORTHBRAIN_QWEN38_27B   path to the target GGUF
\ Outputs: build/009i1/emb-<id>.bin, synthetic-q8-decoded.bin
\
\ The Python validator independently decodes the same rows from the GGUF and
\ checks the synthetic block values.

require ../src/qwen35-model.fs

Variable dfd
Variable sfd
Variable plen
Create path-buf 128 allot

: dump-file ( addr n a u -- )
  w/o create-file throw dfd !  dfd @ write-file throw  dfd @ close-file throw ;

: target-path ( -- c-addr u )
  s" FORTHBRAIN_QWEN38_27B" getenv dup 0= if
    2drop s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf"
  then ;

: emb-path ( tok -- c-addr u )
  { tok | na nu }
  s" build/009i1/emb-" path-buf swap move
  16 plen !
  tok s>d <# #s #> to nu to na
  na path-buf 16 + nu move
  plen @ nu + plen !
  s" .bin" path-buf plen @ + swap move
  plen @ 4 + plen !
  path-buf plen @ ;

target-path brain-open
q35m-validate-target-27b
q35m-init

." TOK_TYPE=" q35m-tok-type @ . cr
." ROW_BYTES=" q35m-tok-row-bytes @ . cr
." TOK_NBYTES=" q35m-tok-tid @ brain-tensor-nbytes . cr
." TOK_NE0=" q35m-tok-tid @ 0 brain-tensor-ne . cr
." TOK_NE1=" q35m-tok-tid @ 1 brain-tensor-ne . cr
." VOCAB=" q35m-vocab . cr

create row q35-d-model @ cells allot

: emb-dump ( tok -- )
  { tok }
  tok row q35m-embedding
  row q35-d-model @ 4 *  tok emb-path  dump-file
  ." EMB_" tok 0 .r ." _OFF="
  tok q35m-row-bytes * . cr ;

: emb-invalid ( tok -- )
  { tok }
  tok row ['] q35m-embedding catch
  ." INVALID_" tok 0 .r ." _EXC=" . cr ;

0 emb-dump
1 emb-dump
760 emb-dump
3841 emb-dump
13477 emb-dump
37550 emb-dump
33075 emb-dump
248044 emb-dump
248046 emb-dump
248055 emb-dump
248319 emb-dump

-1 emb-invalid
248320 emb-invalid
1000000000 emb-invalid

\ Synthetic Q8_0 row: two 32-element blocks with negative, zero and positive
\ signed values, decoded through the same architecture dispatch.
create synth-src 68 allot
create synth-dst 64 cells allot
s" build/009i1/synthetic-q8.bin" r/o open-file throw sfd !
synth-src 68 sfd @ read-file throw drop
sfd @ close-file throw
synth-src 8 64 synth-dst q35m-decode-row
synth-dst 64 4 * s" build/009i1/synthetic-q8-decoded.bin" dump-file
." SYNTH_OK=1" cr
." EMBEDDING_DONE=1" cr
q35m-free brain-close bye
