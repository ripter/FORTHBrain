\ R002.S — bounded 27B current-state decode measurement (public engine API).
\ Mirrors 009I.4A W2: 13-token Hi prompt, greedy, 10 workers, batch 8.
\ Reports prefill us, decode us, and decode tok/s. Warmup + 2 measured passes.

require ../../../forthbrain.fs
require ../../../src/chat-session.fs

: check ( flag a u -- ) rot if 2drop else exception throw then ;
: mark ( -- ) outfile-id flush-file drop ;
s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" 2constant m27

Create pids 248045 , 846 , 198 , 12675 , 248046 , 198 , 248045 , 74455 , 198 , 248068 , 271 , 248069 , 271 ,

Variable r002-nt

: emit-label ( n -- )
  case
    0 of ." warmup" endof
    1 of ." pass1"  endof
    2 of ." pass2"  endof
  endcase ;

: one-pass ( n -- )
  fb-use-native
  10 fb-set-workers
  8 fb-set-batch-size
  m27 128 fb-open-experimental-27b
  fb-worker-count 10 = s" expected 10 workers" check
  fb-reset
  pids 13 8 fb-generate-tokens drop
  fb-last-token-count r002-nt !
  emit-label ."  tokens=" r002-nt @ . ."  prefill_us=" fb-last-prefill-us . ."  decode_us=" fb-last-decode-us .
  r002-nt @ 1 > if r002-nt @ 1 - s>f fb-last-decode-us s>f f/ 1000000e0 f* f. ."  tok/s (incl sample)" then
  cr mark
  fb-close ;

." R002S_27B_START" cr mark
0 one-pass
1 one-pass
2 one-pass
." R002S_27B_DONE" cr mark
bye
