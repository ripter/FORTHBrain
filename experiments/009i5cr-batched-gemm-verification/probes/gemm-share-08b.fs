\ FORTHBrain 009I.5C.R — In-production GEMM time share on Qwen3.5-0.8B.
\
\ Installs timing proxies at the contract dispatch-token level (CONTRACT-RAW and
\ CONTRACT-INLINE) for the Q8_0, BF16 and F16 families, then runs a real batched
\ prefill. The proxies forward to the real production kernels and are qualified
\ TIER-FUSED2, so the batch gate and state signature remain satisfied.
\ Production code is NOT modified.
\
\ Output: total prefill microseconds, accumulated GEMM microseconds per family,
\ and call counts. The residual (total - GEMM) is the non-GEMM share.

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;

s" /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf" 2constant M08B
8 constant NWORK

fb-use-native NWORK fb-set-workers 8 fb-set-batch-size
M08B 4096 fb-open
fb-sampler-greedy 0 fb-set-stream true fb-set-state-reuse

Variable tq-us   0 tq-us !
Variable tb-us   0 tb-us !
Variable tf-us   0 tf-us !
Variable tq-n    0 tq-n !
Variable tb-n    0 tb-n !
Variable tf-n    0 tf-n !

: tq-raw ( W X Y B M K ldy -- )  utime drop { t0 }
  gemm-q8_0-q8_0-raw utime drop t0 - 1 tq-us atomic+!@ drop 1 tq-n atomic+!@ drop ;
: tq-inl ( W X Y B M K -- )      utime drop { t0 }
  gemm-q8_0-q8_0-forth-neon utime drop t0 - 1 tq-us atomic+!@ drop 1 tq-n atomic+!@ drop ;
: tb-raw ( W X Y B M K ldy -- )  utime drop { t0 }
  gemm-bf16-f32-raw utime drop t0 - 1 tb-us atomic+!@ drop 1 tb-n atomic+!@ drop ;
: tb-inl ( W X Y B M K -- )      utime drop { t0 }
  gemm-bf16-f32-forth-neon utime drop t0 - 1 tb-us atomic+!@ drop 1 tb-n atomic+!@ drop ;
: tf-raw ( W X Y B M K ldy -- )  utime drop { t0 }
  gemm-f16-f32-raw utime drop t0 - 1 tf-us atomic+!@ drop 1 tf-n atomic+!@ drop ;
: tf-inl ( W X Y B M K -- )      utime drop { t0 }
  gemm-f16-f32-forth-neon utime drop t0 - 1 tf-us atomic+!@ drop 1 tf-n atomic+!@ drop ;

kernel-contract-bf16 CONTRACT-RAW    ' tb-raw TIER-FUSED2 contract-qualify-kernel
kernel-contract-bf16 CONTRACT-INLINE ' tb-inl TIER-FUSED2 contract-qualify-kernel
kernel-contract-f16  CONTRACT-RAW    ' tf-raw TIER-FUSED2 contract-qualify-kernel
kernel-contract-f16  CONTRACT-INLINE ' tf-inl TIER-FUSED2 contract-qualify-kernel

: install-proxies ( -- )
  NWORK forthbrain-parallel-on
  kernel-contract-bf16 ['] pool-gemv-bf16 ['] tb-raw ['] tb-inl ['] pool-gemm-bf16 pool-bf16-kernel
    s" pool-gemv-bf16" s" pool-gemm-bf16" contract-publish-pooled-fused2
  kernel-contract-f16  ['] pool-gemv-f16  ['] tf-raw ['] tf-inl ['] pool-gemm-f16  pool-f16-kernel
    s" pool-gemv-f16"  s" pool-gemm-f16"  contract-publish-pooled-fused2
  q35m-snapshot
  q35m-ops-batch-compatible? s" gate compatible with timing proxies" check ;
install-proxies

Create buf-card 600 cells allot  Variable len-card
s\" <|im_start|>system\nYou are Sera Voss, quartermaster of a high-altitude meteorological station perched on the northern basalt ridge. Character profile: twenty-two seasons keeping snowbound crews supplied, meticulous with barometer logs, spare copper wire, lantern fuel, and radio dry cells. Setting: isolated stone observatory above timberline where winter fronts cut off the switchback trail for ten days at a stretch. Behavior rules: speak crisply, cite inventory quantities accurately, distinguish verified readings from estimates, and prioritize crew safety without theatrics.<|im_end|>\n<|im_start|>user\nSera, the ridge anemometer mast frosted over before dawn and two crates of lithium backup cells missed the winch sled before the fog closed in. Lay out tonight's shelter check, the 48-hour battery rationing schedule, and the safest plan for clearing the mast once visibility returns.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
buf-card 600 fb-tokenize len-card !

." SH_INIT toks=" len-card @ . cr flushout

: one-run ( -- ) { | pus }
  fb-reset
  buf-card len-card @ 0 fb-generate-tokens drop
  fb-last-prefill-us to pus
  ." SH_RUN prefill_us=" pus .
  ."  eff=" fb-last-effective-batch .
  ."  q8_us=" tq-us @ . ."  q8_calls=" tq-n @ .
  ."  bf16_us=" tb-us @ . ."  bf16_calls=" tb-n @ .
  ."  f16_us=" tf-us @ . ."  f16_calls=" tf-n @ .
  ."  gemm_us_total=" tq-us @ tb-us @ + tf-us @ + .
  ."  non_gemm_us=" pus tq-us @ - tb-us @ - tf-us @ - . cr flushout ;

\ warm-up, then measured run with counters reset
one-run
0 tq-us ! 0 tb-us ! 0 tf-us ! 0 tq-n ! 0 tb-n ! 0 tf-n !
one-run
one-run

fb-close
." SH_DONE" cr flushout bye
