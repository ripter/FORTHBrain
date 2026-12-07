s" r002-bf16-f2-pw-ldnp" find-name 0= [IF]
\ FORTHBrain 009I.5B — Independently loadable qualified strict-parity
\ R002 BF16/FP16 GEMV module.
\
\ Loads and prewarms the qualified strict fused2 pre-widened LDNP candidates
\ (`r002-bf16-f2-pw-ldnp`, `r002-f16-f2-pw-ldnp`) on the main thread and
\ registers their numerical identity (CONTRACT-GEMV role, TIER-FUSED2) through
\ the kernel-contract qualification table. Registration is independent of
\ selection: it proves identity, it never changes an active binding.
\
\ Selection happens only through the explicit backend words
\ `forthbrain-use-r002-strict` (single worker) and
\ `forthbrain-parallel-r002-strict` (worker pool), published by
\ `backends/apple-arm64/backend.fs`.
\
\ Numerical evidence: R002.C `candidate-qualification.md` — 13/13 byte parity
\ with `gemv-bf16-f32-forth-fused2` / `gemv-f16-f32-forth-fused2`,
\ binary64 accumulation contract, worker-invariant, pool-safe, no heap
\ allocation in the timed path. Re-verified in
\ `experiments/009i5b-strict-parity-kernel-integration/`.

require kernel-contract.fs
require arm64/bind-r002-strict.fs

\ Prewarm both libcc bindings on the main thread (M=0 / n=0 safe no-op).
0 0 0 0 0 r002-bf16-f2-pw-ldnp
0 0 0 0 0 r002-f16-f2-pw-ldnp

\ Publish the independently established FUSED2 identities. Family records
\ already exist for the q8/f16/bf16 families; only the GEMV role of the f16
\ and bf16 families is extended.
kernel-contract-bf16 CONTRACT-GEMV ' r002-bf16-f2-pw-ldnp TIER-FUSED2 contract-qualify-kernel
kernel-contract-f16  CONTRACT-GEMV ' r002-f16-f2-pw-ldnp  TIER-FUSED2 contract-qualify-kernel

[THEN]