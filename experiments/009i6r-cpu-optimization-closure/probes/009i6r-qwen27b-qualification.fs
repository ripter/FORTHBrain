\ FORTHBrain 009I.6.R — bounded real Qwen3.8-27B qualification probe.
\
\ Independent verification (009I.6.R) of the 009I.6 native elementwise and
\ normalization integration on the actual 27B Brain. Bounded by design:
\   * 10 workers, batch size 8, explicit context capacity (FB27B_CAP, default 4096)
\   * deterministic greedy sampling, stream off, state reuse on
\   * two prompts: the historical 55-token W3 token sequence used by the pinned
\     llama.cpp comparison, and the synthetic character-card prompt from 009I.6
\   * complete-logit (all 248,320 logits) byte comparisons against the incumbent
\     reference captured in this same process
\
\ Environment:
\   FB27B_CAP   context capacity (default 4096)
\   FB27B_REPS  timed repetitions per configuration (default 3)
\   FB27B_PATH  optional model path override (a small model may be used to
\               exercise the script itself)
\
\ Stack effects: top-level script; no exported words.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;
: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d }
  n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;
: env-int-or ( a u dflt -- n )
  { dflt } getenv dup 0= if 2drop dflt exit then
  0 0 2swap >number nip 0= if d>s else 2drop dflt then ;
: env-str-or ( a u da du -- a2 u2 )
  { da du } getenv dup 0= if 2drop da du then ;

s" FB27B_PATH"
s" /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf" env-str-or 2constant M27B
s" FB27B_CAP"  4096 env-int-or constant CAP
s" FB27B_REPS" 3    env-int-or constant REPS
10 constant NW
8  constant NB
8  constant NDEC

\ --- Workloads -------------------------------------------------------------
Create p-w3 64 cells allot   Variable n-w3   0 n-w3 !
Create p-card 512 cells allot Variable n-card 0 n-card !

: set-w3-55 ( -- )
  55 n-w3 !
  248045 p-w3  0 cells + !  8678   p-w3  1 cells + !  198    p-w3  2 cells + !
  18844  p-w3  3 cells + !  10926  p-w3  4 cells + !  9522   p-w3  5 cells + !
  321    p-w3  6 cells + !  57879  p-w3  7 cells + !  13     p-w3  8 cells + !
  248046 p-w3  9 cells + !  198    p-w3 10 cells + !  248045 p-w3 11 cells + !
  846    p-w3 12 cells + !  198    p-w3 13 cells + !  814    p-w3 14 cells + !
  20139  p-w3 15 cells + !  303    p-w3 16 cells + !  2250   p-w3 17 cells + !
  2716   p-w3 18 cells + !  16916  p-w3 19 cells + !  3387   p-w3 20 cells + !
  3069   p-w3 21 cells + !  41275  p-w3 22 cells + !  4779   p-w3 23 cells + !
  32288  p-w3 24 cells + !  2485   p-w3 25 cells + !  82     p-w3 26 cells + !
  211342 p-w3 27 cells + !  45157  p-w3 28 cells + !  3349   p-w3 29 cells + !
  3992   p-w3 30 cells + !  1558   p-w3 31 cells + !  3817   p-w3 32 cells + !
  9191   p-w3 33 cells + !  383    p-w3 34 cells + !  13540  p-w3 35 cells + !
  11     p-w3 36 cells + !  321    p-w3 37 cells + !  30982  p-w3 38 cells + !
  829    p-w3 39 cells + !  7320   p-w3 40 cells + !  494    p-w3 41 cells + !
  3074   p-w3 42 cells + !  33686  p-w3 43 cells + !  16401  p-w3 44 cells + !
  13     p-w3 45 cells + !  248046 p-w3 46 cells + !  198    p-w3 47 cells + !
  248045 p-w3 48 cells + !  74455  p-w3 49 cells + !  198    p-w3 50 cells + !
  248068 p-w3 51 cells + !  271    p-w3 52 cells + !  248069 p-w3 53 cells + !
  271    p-w3 54 cells + ! ;
set-w3-55

\ --- Load ------------------------------------------------------------------
fb-use-native NW fb-set-workers NB fb-set-batch-size
utime drop Value t-open
M27B CAP fb-open
utime drop t-open - Value open-us
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

\ Synthetic character-card prompt (same text as the 009I.6 small-model bench).
s\" <|im_start|>system\nYou are Sera Voss, quartermaster of a high-altitude meteorological station perched on the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. Setting: isolated stone observatory above timberline where winter fronts cut off the switchback trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, distinguish verified readings from estimates, and prioritize crew safety without theatrics.<|im_end|>\n<|im_start|>user\nSera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells missed the winch sled before the fog closed in. Lay out tonight's shelter check, the 48-hour battery rationing schedule, and the safest plan for clearing the mast once visibility returns.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p-card 512 fb-tokenize n-card !
n-card @ 0 > s" card prompt tokenized" check

fb-model-vocab 4 * constant LOGIBS
LOGIBS allocate throw constant ref-w3-pre
LOGIBS allocate throw constant ref-w3-dec2
LOGIBS allocate throw constant ref-w3-dec8
LOGIBS allocate throw constant ref-card-pre
LOGIBS allocate throw constant ref-card-dec8

." Q27B_META vocab=" fb-model-vocab . ."  cap=" fb-context-capacity .
."  workers=" fb-worker-count . ."  batch=" fb-batch-size .
."  open_us=" open-us . ."  w3_toks=" n-w3 @ . ."  card_toks=" n-card @ .
."  logit_bytes=" LOGIBS . cr flushout
n-w3 @ 55 = s" W3 is 55 tokens" check

\ --- Configuration helpers ---------------------------------------------------
: cfg-name ( cfg -- a u )
  case
    0 of s" incumbent" endof
    1 of s" elem_native" endof
    2 of s" r002_elem_native" endof
    3 of s" strict_r002_elem" endof
  endcase ;

: apply-cfg ( cfg -- )
  case
    0 of NW forthbrain-parallel-on               forthbrain-elem-off endof
    1 of NW forthbrain-parallel-on               forthbrain-elem-on  endof
    2 of NW forthbrain-parallel-r002-gemm        forthbrain-elem-on  endof
    3 of NW forthbrain-parallel-r002-strict-gemm forthbrain-elem-on  endof
  endcase
  q35m-snapshot ;

Variable v-cases 0 v-cases !
: chk-logits ( ref name-a name-u -- )
  { ref na nu }
  ref cgen-logits-buf LOGIBS bytes-diff { db }
  1 v-cases +!
  ." Q27B_LOGIT case=" na nu type ."  bytes_differ=" db . cr flushout
  db 0= s" 0-byte logit parity" check ;

\ Production-invocation counting proxies (thin wrappers around the real words).
Variable cnt-rms 0 cnt-rms !  Variable cnt-silu 0 cnt-silu !
Variable cnt-sig 0 cnt-sig !  Variable cnt-add 0 cnt-add !
: px-rms  ( x w y n -- ) ( F: eps -- ) 1 cnt-rms  +! rms-norm-f32-forth-neon ;
: px-silu ( g u d n -- )               1 cnt-silu +! pool-silu-mul ;
: px-sig  ( x g d n -- )               1 cnt-sig  +! pool-sigmoid-mul ;
: px-add  ( a b d n -- )               1 cnt-add  +! vec-add-f32-forth-neon ;

\ Dynamic-context dirty-slot helpers (010C.2.R compatibility).
Variable reset-w3   Variable reset-card
: poison-kv ( val -- )
  { v }
  q35-n-full @ 0 ?do
    q35-k-base i q35-kv-layer-bytes * + q35-kv-layer-bytes v fill
    q35-v-base i q35-kv-layer-bytes * + q35-kv-layer-bytes v fill
  loop
  q35-pos-base q35-kv-cap-v @ cells v fill ;

: tail-intact? ( dirty val -- flag )
  { d v }
  q35-kv-cap-v @ { cap }
  q35-kv-dim @ 4 * { sbytes }
  q35-n-full @ 0 ?do
    q35-k-base i q35-kv-layer-bytes * + d sbytes * +  cap d - sbytes * { a n }
    n 0 ?do a i + c@ v <> if false unloop unloop exit then loop
    q35-v-base i q35-kv-layer-bytes * + d sbytes * +  cap d - sbytes * { av nv }
    nv 0 ?do av i + c@ v <> if false unloop unloop exit then loop
  loop true ;

: run-timed ( paddr plen ref label-a label-u cfg rep -- )
  { pa pn ref la lu cfg rep | t0 dt }
  cfg apply-cfg
  fb-reset
  utime drop to t0
  pa pn NDEC fb-generate-tokens { ng }
  utime drop t0 - to dt
  ng NDEC = s" gen=8" check
  ref cgen-logits-buf LOGIBS bytes-diff { db }
  db 0= s" timed 0-byte logit parity" check
  ." Q27B_BENCH prompt=" la lu type ."  cfg=" cfg cfg-name type
  ."  rep=" rep . ."  ptoks=" pn . ."  dtoks=" ng .
  ."  eff_b=" fb-last-effective-batch .
  ."  prefill_us=" fb-last-prefill-us .
  ."  decode_us=" fb-last-decode-us .
  ."  ttft_us=" fb-last-ttft-us .
  ."  total_us=" fb-last-total-us .
  ."  wall_us=" dt .
  ."  bytes_differ=" db .
  ."  ids=" NDEC 0 ?do i fb-last-token-id . loop
  cr flushout ;

: bench-prompt ( paddr plen ref label-a label-u -- )
  { pa pn ref la lu }
  3 0 ?do i apply-cfg fb-reset pa pn 1 fb-generate-tokens drop loop
  REPS 0 ?do
    i { r }
    3 0 ?do i { c } pa pn ref la lu c r run-timed loop
  loop ;

: run-qualification ( -- )
  \ --- 1. Incumbent references (B=8, nw=10) ---------------------------------
  0 apply-cfg fb-reset NB fb-set-batch-size
  p-w3 n-w3 @ 0 fb-generate-tokens drop
  cgen-logits-buf ref-w3-pre LOGIBS move
  p-w3 n-w3 @ 2 fb-generate-tokens 2 = s" ref w3 dec2" check
  cgen-logits-buf ref-w3-dec2 LOGIBS move
  fb-reset
  p-w3 n-w3 @ NDEC fb-generate-tokens NDEC = s" ref w3 dec8" check
  cgen-logits-buf ref-w3-dec8 LOGIBS move
  fb-reset
  p-card n-card @ 0 fb-generate-tokens drop
  cgen-logits-buf ref-card-pre LOGIBS move
  p-card n-card @ NDEC fb-generate-tokens NDEC = s" ref card dec8" check
  cgen-logits-buf ref-card-dec8 LOGIBS move
  ." Q27B_REF_DONE" cr flushout

  \ --- 2. Actual production invocation counts (elem-native, counting proxies)
  1 apply-cfg
  action-of op-rmsnorm     ['] rms-norm-f32-forth-neon = s" prod rmsnorm bound" check
  action-of op-silu-mul    ['] pool-silu-mul           = s" prod silu bound" check
  action-of op-sigmoid-mul ['] pool-sigmoid-mul        = s" prod sigmul bound" check
  action-of op-vec-add     ['] vec-add-f32-forth-neon  = s" prod vecadd bound" check
  ['] px-rms  is op-rmsnorm  ['] px-silu is op-silu-mul
  ['] px-sig  is op-sigmoid-mul  ['] px-add is op-vec-add
  q35m-snapshot fb-reset NB fb-set-batch-size
  0 cnt-rms ! 0 cnt-silu ! 0 cnt-sig ! 0 cnt-add !
  p-w3 n-w3 @ 1 fb-generate-tokens 1 = s" prod proxy gen 1" check
  fb-last-effective-batch NB = s" prod eff=8" check
  ." Q27B_DISPATCH_COUNTS rmsnorm=" cnt-rms @ . ." silu_mul=" cnt-silu @ .
  ." sigmoid_mul=" cnt-sig @ . ." vec_add=" cnt-add @ . cr flushout
  cnt-rms @ 0> cnt-silu @ 0> and cnt-sig @ 0> and cnt-add @ 0> and s" all 4 ops invoked" check
  1 apply-cfg

  \ --- 3. Complete-logit parity matrix --------------------------------------
  1 apply-cfg fb-reset NB fb-set-batch-size
  p-w3 n-w3 @ 0 fb-generate-tokens drop       ref-w3-pre   s" elem.w3.pre"   chk-logits
  p-w3 n-w3 @ 2 fb-generate-tokens 2 = s" elem dec2" check
                                              ref-w3-dec2  s" elem.w3.dec2"  chk-logits
  fb-reset
  p-card n-card @ 0 fb-generate-tokens drop   ref-card-pre s" elem.card.pre" chk-logits

  2 apply-cfg fb-reset NB fb-set-batch-size
  p-w3 n-w3 @ 0 fb-generate-tokens drop       ref-w3-pre   s" r002elem.w3.pre"   chk-logits
  p-w3 n-w3 @ 2 fb-generate-tokens 2 = s" r002 dec2" check
                                              ref-w3-dec2  s" r002elem.w3.dec2"  chk-logits
  fb-reset
  p-card n-card @ 0 fb-generate-tokens drop   ref-card-pre s" r002elem.card.pre" chk-logits

  3 apply-cfg fb-reset NB fb-set-batch-size
  p-w3 n-w3 @ 0 fb-generate-tokens drop       ref-w3-pre   s" strictr002elem.w3.pre" chk-logits

  \ Sequential (B=1) incumbent, and partial final batch at B=16 (55 = 3x16 + 7)
  0 apply-cfg fb-reset 1 fb-set-batch-size
  p-w3 n-w3 @ 0 fb-generate-tokens drop
  fb-last-effective-batch 1 = s" B=1 eff=1" check
                                              ref-w3-pre   s" incumbent.B1.w3.pre" chk-logits

  2 apply-cfg fb-reset 16 fb-set-batch-size
  p-w3 n-w3 @ 0 fb-generate-tokens drop
  fb-last-effective-batch 16 = s" B=16 eff=16" check
                                              ref-w3-pre   s" r002elem.B16.partial.w3.pre" chk-logits

  \ --- 4. Persistent state: incremental reuse, edited replay, continuation --
  2 apply-cfg fb-reset NB fb-set-batch-size
  p-card 32 1 fb-generate-tokens 1 = s" incr seed" check
  p-card n-card @ 0 fb-generate-tokens-incremental drop
  fb-last-reused-tokens 32 = fb-last-full-replay? 0= and s" incr reused=32" check
                                              ref-card-pre s" incr.card.pre" chk-logits
  p-w3 n-w3 @ 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" edited history forces replay" check
                                              ref-w3-pre   s" edited.replay.w3.pre" chk-logits

  2 apply-cfg fb-reset NB fb-set-batch-size
  p-w3 n-w3 @ 1 fb-generate-tokens 1 = s" cont seed" check
  1 fb-continue 1 = s" cont step" check
                                              ref-w3-dec2 s" cont.w3.step2" chk-logits

  \ Implementation-selection invalidation (incumbent -> elem-native mid-conversation)
  0 apply-cfg fb-reset NB fb-set-batch-size
  p-w3 n-w3 @ 1 fb-generate-tokens 1 = s" sw inc seed" check
  forthbrain-elem-on
  q35m-sig-matches? 0= fb-cache-valid? 0= and s" inc->elem invalidates sig & cache" check
  p-w3 n-w3 @ 0 fb-generate-tokens-incremental drop
  fb-last-full-replay? s" inc->elem full replay" check
                                              ref-w3-pre s" sw.inc2elem.w3.pre" chk-logits
  forthbrain-elem-off
  q35m-sig-matches? 0= fb-cache-valid? 0= and s" elem->inc invalidates sig & cache" check

  \ Custom-operation fallback
  2 apply-cfg
  ['] 2drop is op-matmul-f16
  q35m-ops-batch-compatible? 0= s" custom f16 mm rejected" check
  2 apply-cfg

  \ --- 5. Dynamic-context dirty-slot reset ----------------------------------
  2 apply-cfg fb-reset NB fb-set-batch-size
  fb-reset $A5 poison-kv
  p-w3 n-w3 @ 0 fb-generate-tokens drop
  q35-kv-dirty-slots n-w3 @ = s" dyn dirty=55" check
  n-w3 @ $A5 tail-intact? s" dyn tail untouched" check
                                              ref-w3-pre s" dyn.w3.pre" chk-logits
  fb-reset
  q35-kv-reset-bytes reset-w3 !
  q35-kv-reset-bytes n-w3 @ 0 > and s" dyn reset nonzero" check
  n-w3 @ $A5 tail-intact? s" dyn post-reset tail untouched" check
  p-card n-card @ 0 fb-generate-tokens drop
  fb-reset
  q35-kv-reset-bytes reset-card !
  reset-w3 @ n-card @ * reset-card @ n-w3 @ * = s" reset bytes proportional to dirty slots" check
  ." Q27B_DYN dirty_w3=" n-w3 @ . ."  reset_bytes_w3=" reset-w3 @ .
  ."  dirty_card=" n-card @ . ."  reset_bytes_card=" reset-card @ .
  ."  slot_bytes=" reset-w3 @ n-w3 @ / . cr flushout
  ." Q27B_PARITY_DONE cases=" v-cases @ . cr flushout

  \ --- 6. Bounded timing (alternating configurations, 0-byte parity each run)
  p-w3   n-w3 @   ref-w3-dec8   s" w3_55" bench-prompt
  p-card n-card @ ref-card-dec8 s" card"  bench-prompt ;

run-qualification
fb-close
ref-w3-pre free throw ref-w3-dec2 free throw ref-w3-dec8 free throw
ref-card-pre free throw ref-card-dec8 free throw
depth 0= fdepth 0= and s" top-level stack balanced" check
." Q27B_QUALIFICATION_DONE cases=" v-cases @ . cr flushout bye
