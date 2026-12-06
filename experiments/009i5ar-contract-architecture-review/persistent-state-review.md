# Persistent-state compatibility

**Finding: a supported change to the pooled GEMM record can reuse incompatible recurrent and attention state.** With an eight-token committed 0.8B prefix, the probe changed only `kernel-contract-q8 contract-gemm-raw-xt`. The replacement calls the incumbent then adds a fixed FP32 output offset. The model still reported a valid signature and cache, and `fb-continue` accepted the old pending token. In a fresh trial under the same mutation, `fb-generate-tokens-incremental` reused eight tokens. The replacement actually ran 744 times during the suffix. Against a full replay of the same 16 tokens and same new binding, **888,804 of 993,280 logit bytes differed**. This is a targeted state-provenance diagnostic, not a candidate or an alternate numerical tolerance.

[`q35m-snapshot` and `q35m-sig-matches?`](../../src/qwen35-model.fs#L70) include top-level op actions, the live GEMV pool slots, legacy GEMM slots, hook actions, and partition keys. The new signature slots contain fixed family record addresses and their tiers. A record change reuses the same addresses; the actual pooled `raw` and `single` tokens now used in [`gemm-native.fs`](../../src/gemm-native.fs#L105) are missing. Hashing a forgotten mirror slot cannot substitute for the selected worker token.

There is a separate profile bug: the signature stores and compares the **address** of `kernel-contract-profile`, without `@`. With a rowloop-tier declaration active, clearing the profile disabled batch eligibility but left the old cache valid and let pending-token continuation proceed.

| Change or boundary | Production observation |
|---|---|
| Top-level operation rebind | Signature invalidated. `fb-continue` refused the pending token. Incremental entry replayed with `state-invalidated`, reused zero tokens, and produced byte-identical logits to an explicit full replay under the new binding. |
| Tier changed in-place | Signature invalidated; this is the literal D2 example and works. Same-tier republishes of execution tokens are not covered. |
| Numerical profile value | Changed eligibility but left both signature and cache valid. |
| Live pooled raw GEMM word | Did not invalidate; stale prefix reuse and different logits demonstrated. Live record inline token is likewise absent from the signature by inspection. |
| Layer hook | Hook rebind invalidated state and forced `hook-active`, B=1. Attention-gate, FFN-activation and recurrent convolution hook identities remain checked by the same unchanged gate and signature. |
| Worker count | `partition-align4` remained in its model-proven aligned regime at 8→3; compatibility key stayed zero, and the eight-token prefix was reused. The existing focused 3→16 test also passed. A change to `partition-uniform` invalidated the signature. |
| Pending boundary | A real `arch-step` advanced the committed boundary without updating the pending provenance. `fb-continue` refused the stale boundary. That check cannot detect a semantics change that leaves the boundary and incomplete signature equal. |

`fb-generate-tokens-incremental` checks architecture validity before deciding whether it can reuse the committed prefix, and its reset/replay behavior works for a detected invalidation. `fb-continue` also checks architecture validity and pending length before running. Correct the equality inputs rather than relaxing either entry point. Fingerprint the actual selected operation chain (both reachable GEMM ABIs, concrete pooled GEMV, and selected profile **value**) plus any qualification/dispatch property that can change the semantics selected for the same workload. Fixed addresses and nominal precision cannot stand in for equivalent execution.

The observations, including exact bytes and replay reasons, are in [production-path-verification.json](production-path-verification.json) and [production.log](evidence/production.log).
