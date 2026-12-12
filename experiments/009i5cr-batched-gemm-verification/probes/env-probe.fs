\ FORTHBrain 009I.5C.R — Post-reboot environment availability probe.
\ Verifies Gforth, libcc, prebuilt native GEMM libraries, R002 dispatcher
\ definitions, contract records, and worker-pool availability.
\ Read-only: loads modules, exercises B=0/M=0 safe no-ops, changes no bindings
\ that persist (no files written, no production code modified).

require ../../../forthbrain.fs

: check ( flag a u -- ) rot 0= if exception throw else 2drop then ;
: flushout ( -- ) outfile-id flush-file drop ;

." ENV_BEGIN" cr flushout

\ Load the native Apple ARM64 backend (this is what pulls in r002-gemm-native.fs,
\ gemm-native.fs, the libcc ABI glue and the prebuilt dylibs).
s" apple-arm64" backend-load s" apple backend loaded" check
." ENV_BACKEND_LOAD ok" cr flushout

\ --- 1. R002 dispatcher words present -------------------------------------------
s" r002-gemm-bf16-raw"        find-name 0<> s" r002-gemm-bf16-raw defined"        check
s" r002-gemm-f16-raw"         find-name 0<> s" r002-gemm-f16-raw defined"         check
s" r002-gemm-bf16-forth-neon" find-name 0<> s" r002-gemm-bf16-forth-neon defined" check
s" r002-gemm-f16-forth-neon"  find-name 0<> s" r002-gemm-f16-forth-neon defined"  check
s" r002-bf16-gemm-b4-pw-raw"  find-name 0<> s" r002-bf16-gemm-b4-pw-raw defined"  check
s" r002-bf16-gemm-l1tile-raw" find-name 0<> s" r002-bf16-gemm-l1tile-raw defined" check
s" r002-f16-gemm-b4-pw-raw"   find-name 0<> s" r002-f16-gemm-b4-pw-raw defined"   check
s" r002-f16-gemm-l1tile-raw"  find-name 0<> s" r002-f16-gemm-l1tile-raw defined"  check
." ENV_WORDS r002_dispatchers=present" cr flushout

\ --- 2. Incumbent reference words present ---------------------------------------
s" gemm-bf16-f32-raw"         find-name 0<> s" gemm-bf16-f32-raw defined"  check
s" gemm-f16-f32-raw"          find-name 0<> s" gemm-f16-f32-raw defined"   check
s" gemv-bf16-f32-forth-fused2" find-name 0<> s" gemv-bf16-f32-forth-fused2 defined" check
s" gemv-f16-f32-forth-fused2"  find-name 0<> s" gemv-f16-f32-forth-fused2 defined"  check
s" gemm-q8_0-q8_0-raw"        find-name 0<> s" gemm-q8_0-q8_0-raw defined" check
." ENV_WORDS incumbents=present" cr flushout

\ --- 3. Native library bindings resolve (B=0/M=0 safe no-op prewarm) -----------
0 0 0 0 0 32 0 r002-bf16-gemm-b4-pw-raw
0 0 0 0 0 32 0 r002-bf16-gemm-l1tile-raw
0 0 0 0 0 32 0 r002-f16-gemm-b4-pw-raw
0 0 0 0 0 32 0 r002-f16-gemm-l1tile-raw
0 0 0 0 0 32 0 gemm-bf16-f32-raw
0 0 0 0 0 32 0 gemm-f16-f32-raw
0 0 0 0 0 32 0 gemm-q8_0-q8_0-raw
." ENV_LIBC r002_and_incumbent_bindings=resolved" cr flushout

\ --- 4. Contract records + qualification tiers ----------------------------------
kernel-contract-bf16 contract-tier-field @ { t-bf16 }
kernel-contract-f16  contract-tier-field @ { t-f16 }
kernel-contract-q8   contract-tier-field @ { t-q8 }
." ENV_CONTRACT bf16_tier=" t-bf16 . ."  f16_tier=" t-f16 . ."  q8_tier=" t-q8 . cr flushout
." ENV_CONTRACT bf16_maxb=" kernel-contract-bf16 contract-max-b @ .
."  f16_maxb=" kernel-contract-f16 contract-max-b @ .
."  q8_maxb=" kernel-contract-q8 contract-max-b @ .
."  bf16_minalign=" kernel-contract-bf16 contract-min-align-field @ .
."  bf16_mparity=" kernel-contract-bf16 contract-m-parity @ .
."  bf16_poolsafe=" kernel-contract-bf16 contract-pool-safe @ .
."  bf16_winv=" kernel-contract-bf16 contract-worker-invariant @ . cr flushout

\ --- 5. Backend selection words -------------------------------------------------
s" forthbrain-use-r002-gemm"          find-name 0<> s" forthbrain-use-r002-gemm" check
s" forthbrain-parallel-r002-gemm"     find-name 0<> s" forthbrain-parallel-r002-gemm" check
s" forthbrain-use-r002-strict-gemm"   find-name 0<> s" forthbrain-use-r002-strict-gemm" check
s" forthbrain-parallel-r002-strict-gemm" find-name 0<> s" forthbrain-parallel-r002-strict-gemm" check
." ENV_BACKEND selection_words=present" cr flushout

\ --- 6. Worker pool lifecycle ---------------------------------------------------
8 forthbrain-parallel-on
." ENV_POOL active=" pool-active @ . ."  nw=" pool-nw @ . cr flushout
8 forthbrain-parallel-r002-gemm
." ENV_POOL r002_gemm_active=" pool-active @ . ."  nw=" pool-nw @ .
."  pool_bf16_mm=" pool-bf16-gemm-kernel @ >name name>string type
."  pool_f16_mm=" pool-f16-gemm-kernel @ >name name>string type cr flushout
pool-busy @ 0= s" pool idle after selection" check
forthbrain-parallel-off
pool-active @ 0= s" pool destroyed" check
." ENV_POOL lifecycle=ok" cr flushout

depth 0= fdepth 0= and s" env probe stack clean" check
." ENV_RESULT status=PASS" cr flushout bye
