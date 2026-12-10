s" r002-gemm-bf16-raw" find-name 0= [IF]
\ FORTHBrain 009I.5C — Independently loadable qualified R002 BF16/FP16 batched
\ GEMM module (R002.C Step 3).
\
\ Loads and prewarms the qualified R002 BF16/FP16 batched GEMM candidates
\ (`r002-{bf16,f16}-gemm-{b4-pw,l1tile}-raw`) on the main thread, provides
\ bounded production dispatchers preserving strict TIER-FUSED2 parity, and
\ registers their numerical identity (`CONTRACT-RAW` and `CONTRACT-INLINE`,
\ `TIER-FUSED2`) through `kernel-contract.fs`. Registration never alters active
\ bindings.
\
\ Bounded dispatch policy:
\   - B > 8 or K > 16384 -> incumbent `gemm-{bf16,f16}-f32-raw` (protects
\     against the research `b4_pw` K > 16384 silent-return guard and keeps
\     unmeasured B > 8 on the verified incumbent).
\   - K > 1024 and B >= 4 -> `r002-{bf16,f16}-gemm-l1tile-raw`
\     (M_STRIP=32, K_TILE=1024, ~40.1 KiB working set inside 48 KiB probed stack).
\   - K > 5120 (with B <= 3) -> incumbent `gemm-{bf16,f16}-f32-raw`
\     (avoids `b4_pw`'s `_kbig` B=1 fallback, which regresses ~37% at K=6144).
\   - Otherwise (K <= 1024, or B <= 3 with K <= 5120) -> `r002-{bf16,f16}-gemm-b4-pw-raw`.
\
\ Selection happens only through explicit backend words in
\ `backends/apple-arm64/backend.fs`:
\   `forthbrain-use-r002-gemm`, `forthbrain-parallel-r002-gemm`,
\   `forthbrain-use-r002-strict-gemm`, `forthbrain-parallel-r002-strict-gemm`.

require kernel-contract.fs
[defined] gemv-f16-f32-forth-fused2  0= [IF] require f16-native.fs   [THEN]
[defined] gemv-bf16-f32-forth-fused2 0= [IF] require bf16-native.fs  [THEN]
[defined] gemv-q8_0-q8_0-forth-fused2 0= [IF] require model-native.fs [THEN]
require gemm-native.fs
require r002-strict-native.fs
require arm64/bind-r002-gemm.fs

\ Prewarm all four libcc bindings on the main thread (B=0 / M=0 safe no-op).
0 0 0 0 0 32 0 r002-bf16-gemm-b4-pw-raw
0 0 0 0 0 32 0 r002-bf16-gemm-l1tile-raw
0 0 0 0 0 32 0 r002-f16-gemm-b4-pw-raw
0 0 0 0 0 32 0 r002-f16-gemm-l1tile-raw

\ Bounded raw BF16 batched GEMM dispatcher.
\   Data stack:  ( W X Y B M K ldy -- )
\   FP stack:    ( -- )
\   Return stack: no net change
\   Ownership:   read-only W and X; writes Y[0..B-1, 0..M-1] at stride ldy; zero heap.
\   Exceptions:  none directly; forwards to Forth-authored ARM64 kernels.
: r002-gemm-bf16-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  B 8 > K 16384 > or if
    W X Y B M K ldy gemm-bf16-f32-raw exit
  then
  K 1024 > B 4 >= and if
    W X Y B M K ldy r002-bf16-gemm-l1tile-raw exit
  then
  K 5120 > if
    W X Y B M K ldy gemm-bf16-f32-raw exit
  then
  W X Y B M K ldy r002-bf16-gemm-b4-pw-raw ;

\ Bounded raw FP16 batched GEMM dispatcher.
\   Data stack:  ( W X Y B M K ldy -- )
\   FP stack:    ( -- )
\   Return stack: no net change
\   Ownership:   read-only W and X; writes Y[0..B-1, 0..M-1] at stride ldy; zero heap.
\   Exceptions:  none directly; forwards to Forth-authored ARM64 kernels.
: r002-gemm-f16-raw ( W X Y B M K ldy -- )
  { W X Y B M K ldy }
  B 8 > K 16384 > or if
    W X Y B M K ldy gemm-f16-f32-raw exit
  then
  K 1024 > B 4 >= and if
    W X Y B M K ldy r002-f16-gemm-l1tile-raw exit
  then
  K 5120 > if
    W X Y B M K ldy gemm-f16-f32-raw exit
  then
  W X Y B M K ldy r002-f16-gemm-b4-pw-raw ;

\ Bounds-checked single-worker / inline (M <= 64) BF16 batched GEMM wrapper.
\   Data stack:  ( W X Y B M K -- )
\   FP stack:    ( -- )
\   Return stack: no net change
\   Ownership:   zero heap allocation; delegates B=1 to incumbent fused2 GEMV.
\   Exceptions:  throws on ?batch-bmk or contract-check-dispatch failure.
: r002-gemm-bf16-forth-neon ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  kernel-contract-bf16 B M K W contract-check-dispatch
  B 1 = if W X Y M K gemv-bf16-f32-forth-fused2 exit then
  W X Y B M K M r002-gemm-bf16-raw ;

\ Bounds-checked single-worker / inline (M <= 64) FP16 batched GEMM wrapper.
\   Data stack:  ( W X Y B M K -- )
\   FP stack:    ( -- )
\   Return stack: no net change
\   Ownership:   zero heap allocation; delegates B=1 to incumbent fused2 GEMV.
\   Exceptions:  throws on ?batch-bmk or contract-check-dispatch failure.
: r002-gemm-f16-forth-neon ( W X Y B M K -- )
  { W X Y B M K }
  B M K ?batch-bmk
  kernel-contract-f16 B M K W contract-check-dispatch
  B 1 = if W X Y M K gemv-f16-f32-forth-fused2 exit then
  W X Y B M K M r002-gemm-f16-raw ;

\ Register strict TIER-FUSED2 numerical qualifications (exact 4-accumulator
\ binary64 tree matching gemm-{bf16,f16}-f32-raw).
kernel-contract-bf16 CONTRACT-RAW    ' r002-gemm-bf16-raw        TIER-FUSED2 contract-qualify-kernel
kernel-contract-bf16 CONTRACT-INLINE ' r002-gemm-bf16-forth-neon TIER-FUSED2 contract-qualify-kernel
kernel-contract-f16  CONTRACT-RAW    ' r002-gemm-f16-raw         TIER-FUSED2 contract-qualify-kernel
kernel-contract-f16  CONTRACT-INLINE ' r002-gemm-f16-forth-neon  TIER-FUSED2 contract-qualify-kernel

[THEN]
