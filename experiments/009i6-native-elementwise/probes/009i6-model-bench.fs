\ FORTHBrain 009I.6 — Complete-Model Prefill & Decode Benchmark (Qwen3.5-0.8B)
\
\ Benchmarks Qwen3.5-0.8B (nw=8, B=8, cap=1024, greedy) across:
\   0 = incumbent (forthbrain-parallel-on, elem incumbent)
\   1 = elem-native (forthbrain-parallel-on, forthbrain-elem-on)
\   2 = r002-gemm (forthbrain-parallel-r002-gemm, elem incumbent)
\   3 = r002+elem-native (forthbrain-parallel-r002-gemm, forthbrain-elem-on)
\   4 = strict+r002+elem (forthbrain-parallel-r002-strict-gemm, forthbrain-elem-on)
\
\ Uses alternating execution order (5 reps per config after 1 warmup) on:
\   Prompt A: 184-token Sera Voss card prompt + 16 greedy decode steps
\   Prompt B: ~328-token extended Sera Voss card prompt + 16 greedy decode steps
\ Verifies 0-byte logit parity vs incumbent on every measured run.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;
: bytes-diff ( a b n -- cnt )
  { a b n } 0 { d } n 0 ?do a i + c@ b i + c@ <> if d 1+ to d then loop d ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B
8 constant NW
8 constant NB
16 constant NDEC

fb-use-native NW fb-set-workers NB fb-set-batch-size
M08B 1024 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Create p-card 512 cells allot  Variable n-card
Create p-long 512 cells allot  Variable n-long

s\" <|im_start|>system\nYou are Sera Voss, quartermaster of a high-altitude meteorological station perched on the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. Setting: isolated stone observatory above timberline where winter fronts cut off the switchback trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, distinguish verified readings from estimates, and prioritize crew safety without theatrics.<|im_end|>\n<|im_start|>user\nSera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells missed the winch sled before the fog closed in. Lay out tonight's shelter check, the 48-hour battery rationing schedule, and the safest plan for clearing the mast once visibility returns.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p-card 512 fb-tokenize n-card !

s\" <|im_start|>system\nYou are Sera Voss, quartermaster of a high-altitude meteorological station perched on the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. Setting: isolated stone observatory above timberline where winter fronts cut off the switchback trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, distinguish verified readings from estimates, and prioritize crew safety without theatrics.<|im_end|>\n<|im_start|>user\nSera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells missed the winch sled before the fog closed in. Lay out tonight's shelter check, the 48-hour battery rationing schedule, and the safest plan for clearing the mast once visibility returns. Include exact fuel counts for the north hut, reserve kerosene drums, barometer drift notes from the last three synoptic hours, winch cable inspection items, and radio schedule windows for both base camp and the lower relay.<|im_end|>\n<|im_start|>user\nAlso summarize the backup generator load table, frost-clearing rope anchor points, emergency ration tins in locker three, spare thermistor probes, copper grounding clamps, sled runner wax inventory, and cold-weather checklist for the night watch crew.<|im_end|>\n<|im_start|>user\nConfirm the morning barometer calibration offset, snow stake depth markers along the east ridge, emergency flare count, battery bank voltage floor before cutoff, and shift rotation times for all four observers through tomorrow noon.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
p-long 512 fb-tokenize n-long !

." BENCH_INIT card_toks=" n-card @ . ."  long_toks=" n-long @ .
."  batch_scratch_bytes=" fb-batch-scratch-bytes . cr flushout

fb-model-vocab 4 * constant LOGIBS
LOGIBS allocate throw constant ref-card
LOGIBS allocate throw constant ref-long

: cfg-name ( cfg -- a u )
  case
    0 of s" incumbent" endof
    1 of s" elem_native" endof
    2 of s" r002_gemm" endof
    3 of s" r002_elem_native" endof
    4 of s" strict_r002_elem" endof
  endcase ;

: apply-cfg ( cfg -- )
  case
    0 of NW forthbrain-parallel-on              forthbrain-elem-off endof
    1 of NW forthbrain-parallel-on              forthbrain-elem-on  endof
    2 of NW forthbrain-parallel-r002-gemm       forthbrain-elem-off endof
    3 of NW forthbrain-parallel-r002-gemm       forthbrain-elem-on  endof
    4 of NW forthbrain-parallel-r002-strict-gemm forthbrain-elem-on  endof
  endcase ;

\ Capture greedy post-16-decode logit references under incumbent
0 apply-cfg fb-reset
p-card n-card @ NDEC fb-generate-tokens NDEC = s" ref card dec" check
cgen-logits-buf ref-card LOGIBS move
fb-reset
p-long n-long @ NDEC fb-generate-tokens NDEC = s" ref long dec" check
cgen-logits-buf ref-long LOGIBS move

: run-one ( paddr plen ref label-a label-u cfg rep -- )
  { pa pn ref la lu cfg rep | t0 dt }
  cfg apply-cfg
  fb-reset
  utime drop to t0
  pa pn NDEC fb-generate-tokens { ng }
  utime drop t0 - to dt
  ng NDEC = s" gen=16" check
  ref cgen-logits-buf LOGIBS bytes-diff { db }
  db 0= s" bench 0-byte logit parity" check
  ." MODEL_BENCH prompt=" la lu type
  ."  cfg=" cfg cfg-name type
  ."  rep=" rep .
  ."  ptoks=" pn .
  ."  dtoks=" ng .
  ."  eff_b=" fb-last-effective-batch .
  ."  prefill_us=" fb-last-prefill-us .
  ."  decode_us=" fb-last-decode-us .
  ."  ttft_us=" fb-last-ttft-us .
  ."  total_us=" fb-last-total-us .
  ."  wall_us=" dt .
  ."  scratch_b=" fb-batch-scratch-bytes .
  ."  bytes_differ=" db . cr flushout ;

: bench-prompt ( paddr plen ref label-a label-u -- )
  { pa pn ref la lu }
  \ 1 warmup per config
  5 0 ?do
    i apply-cfg fb-reset
    pa pn NDEC fb-generate-tokens drop
  loop
  \ 5 alternating reps across the 5 configs
  5 0 ?do
    i { r }
    5 0 ?do
      i { c }
      pa pn ref la lu c r run-one
    loop
  loop ;

p-card n-card @ ref-card s" card_184" bench-prompt
p-long n-long @ ref-long s" long_328" bench-prompt

fb-close
ref-card free throw
ref-long free throw
depth 0= fdepth 0= and s" stack balanced" check
." 009I6_MODEL_BENCH_DONE" cr flushout bye
