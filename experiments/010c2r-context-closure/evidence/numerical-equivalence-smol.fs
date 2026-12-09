\ 010C.2.R — SmolLM2 capacity-independence probe (separate process: the engine
\ allows one architecture per process).

require /Users/<user>/dev/FORTHBrain/forthbrain.fs

: check ( flag a u -- ) rot if 2drop else type cr -999 exception throw then ;
: m-smol ( -- a u ) s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf" ;

0 Value ns-ids
Create ns-txt 4000 allot

: ns-fill ( len -- ) { len | pos rem }
  0 to pos
  begin pos len < while
    len pos - to rem
    rem 45 >= if
      s" The quick brown fox jumps over the lazy dog. " ns-txt pos + swap move
      pos 45 + to pos
    else
      [char] . ns-txt pos + c!
      pos 1+ to pos
    then
  repeat ;

: ns-dump ( fa fu -- ) { fa fu | fh }
  fa fu w/o create-file throw to fh
  cgen-logits-buf fb-model-vocab 4 * fh write-file throw
  fh close-file throw ;

: ns-run ( cap fa fu -- ) { cap fa fu | nt }
  m-smol cap fb-load
  fb-sampler-greedy
  0 fb-seed
  600 ns-fill
  ns-txt 600 ns-ids 20000 0 0 tok-encode to nt
  ns-ids nt 1 cgen-from-tokens-incremental drop
  fa fu ns-dump
  ." NQ_SML|" cap 0 .r ." |tokens=" nt . ." |vocab=" fb-model-vocab . cr
  fb-close ;

20000 cells allocate throw to ns-ids
s" The quick brown fox jumps over the lazy dog. " nip 45 =
  s" NS pangram unit is 45 bytes" check
512  s" build/tmp/010c2r/data/nq-sml-512.f32"  ns-run
4096 s" build/tmp/010c2r/data/nq-sml-4096.f32" ns-run
." NQ_SMOL_DONE" cr
bye
