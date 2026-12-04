\ Experiment 009I.4D Milestone A — Sequential prefill baseline collector.
\ Env vars:
\   FB_BASE_KIND    : qwen08b | smollm2
\   FB_BASE_PATH    : model path
\   FB_BASE_WORKERS : worker count
\   FB_BASE_CAP     : context capacity
\   FB_BASE_NP      : prompt token count (e.g. 8, 32, 128, 256)
\   FB_BASE_GEN     : decode token count (e.g. 8)
\   FB_BASE_REPS    : timed repetitions after 1 warmup

require ../../../forthbrain.fs

: env-or ( a u da du -- a2 u2 )
  { da du } getenv dup 0= if 2drop da du then ;

: env-int-or ( a u dflt -- n )
  { dflt } getenv dup 0= if 2drop dflt exit then
  0 0 2swap >number nip 0= if d>s else 2drop dflt then ;

: kind$ ( -- a u ) s" FB_BASE_KIND" s" qwen08b" env-or ;
: default-path$ ( -- a u )
  kind$ s" smollm2" str= if
    s" build/models/SmolLM2-135M-Instruct-Q4_0.gguf"
  else
    s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf"
  then ;
: model-path$ ( -- a u ) s" FB_BASE_PATH" default-path$ env-or ;

Create b-ids 4096 cells allot

\ Deterministic valid prompt token sequence from real text tokens
: fill-prompt ( n -- )
  { n }
  kind$ s" smollm2" str= if
    n 0 ?do
      i 8 mod case
        0 of 1 endof  1 of 450 endof  2 of 3437 endof  3 of 310 endof
        4 of 278 endof  5 of 1904 endof  6 of 338 endof  29889
      endcase
      b-ids i cells + !
    loop
  else
    n 0 ?do
      i 8 mod case
        0 of 760 endof   1 of 3841 endof  2 of 13477 endof 3 of 2614 endof
        4 of 315 endof   5 of 279 endof   6 of 1614 endof  374
      endcase
      b-ids i cells + !
    loop
  then ;

: run-baseline ( -- )
  s" FB_BASE_WORKERS" 8 env-int-or { nw }
  s" FB_BASE_CAP" 512 env-int-or { cap }
  s" FB_BASE_NP" 32 env-int-or { np }
  s" FB_BASE_GEN" 8 env-int-or { ngen }
  s" FB_BASE_REPS" 3 env-int-or { reps }

  kind$ s" smollm2" str= 0= if
    fb-use-native
    nw fb-set-workers
  else
    nw 1 > if fb-use-native nw fb-set-workers then
  then

  utime drop { t0 }
  model-path$ cap fb-open
  utime drop t0 - { open-us }

  fb-sampler-greedy
  0 fb-set-stream
  np fill-prompt

  \ 1 warmup pass to fault pages identically
  b-ids np ngen fb-generate-tokens drop

  ." BASE_META kind=" kind$ type
  ."  workers=" fb-worker-count 0 .r
  ."  cap=" fb-context-capacity 0 .r
  ."  np=" np 0 .r
  ."  ngen=" ngen 0 .r
  ."  open_us=" open-us 0 .r
  ."  profile=" fb-profile$ type cr

  reps 0 do
    b-ids np ngen fb-generate-tokens { ng }
    ." SAMPLE rep=" i 0 .r
    ."  prefill_us=" fb-last-prefill-us 0 .r
    ."  ttft_us=" fb-last-ttft-us 0 .r
    ."  decode_us=" fb-last-decode-us 0 .r
    ."  total_us=" fb-last-total-us 0 .r
    ."  ng=" ng 0 .r
    ."  tok0=" ng 0> if 0 fb-last-token-id else -1 then 0 .r cr
  loop

  fb-close
  ." BASE_DONE" cr ;

run-baseline
bye
