# Persistent-state signature

## What the signature covers

`q35m-snapshot` / `q35m-sig-matches?` (50 cells) capture the **effective
numerical execution policy**, not only outer operation identities:

- cells 0–1: Brain map address and generation id;
- cells 2–31: op-level single-token actions (rmsnorm, silu, attention, all four
  matvecs, quant, hooks, row-decode, recurrent ops, preparation, sigmoid, and
  all four op-matmul actions) — unchanged;
- cells 22–24: the live pooled **GEMV** slots (`pool-q8/f16/bf16-kernel @`);
- cells 32–34: the legacy pooled **GEMM** slot mirrors (retained);
- cells 35–36: partition identity and worker-compatibility key (unchanged);
- cells 37–42: the kernel-contract record address and declared tier per family;
- cells 44–49: **the actual raw and single GEMM dispatch tokens from each
  family record** (`kernel-contract-* contract-gemm-raw-xt @` / `-single-xt @`);
- cell 43: **the numerical profile VALUE** (`kernel-contract-profile @`), fixing
  the D2 profile bug that stored/compared the variable's address.

## Preserved protections

Attention KV state, gated DeltaNet recurrent state, convolution state, worker
partition compatibility, layer hooks, activation interventions, pending-token
boundaries, committed conversation history and incremental conversation reuse
all continue to rely on the unchanged signature cells (hook actions, partition
keys, `cgen-*` pending/boundary checks in `generate-cached.fs`, and the
architecture-level validity in `q35m-valid?`).

## What now invalidates

A change affecting numerical execution invalidates incompatible state **before**
reuse:

| Change | Signature effect |
|---|---|
| top-level operation rebind | op-action cells differ → invalidate |
| tier changed in place | tier cell differs → invalidate |
| **pooled raw GEMM token changed** (`contract-gemm-raw-xt !`) | cell 44/46/48 differs → invalidate |
| **pooled inline GEMM token changed** | cell 45/47/49 differs → invalidate |
| live pooled GEMV slot changed | cell 22/23/24 differs → invalidate (and the gate refuses via the concrete check) |
| **numerical profile value changed/cleared** | cell 43 differs → invalidate |
| layer hook rebind | cell 10/11/12/25 differs → invalidate |
| partitioner change | cell 35/36 differ → invalidate |

Only reuse across bindings that the contract has explicitly established as
equivalent is preserved — concretely, an op-level *forwarder* declared with
`contract-register-forwarding` resolves to the same live slot value, so its
selection does not change the signature. This is the only equivalence assumed.

## Conservative invalidation

Equal accumulator precision is **not** treated as equivalence: the signature
fingerprints the actual dispatch tokens, so a numerically different kernel that
mutates a record cell behind an unchanged op identity (e.g. a raw GEMM rewrite)
invalidates state before reuse. Any such mutation is therefore documented as
requiring either a full explicit invalidation (`fb-invalidate`) or a qualified
re-publication, both of which are already exercised by the 
`fb-generate-tokens-incremental` and `fb-continue` entry points (which keep their
`state-invalidated` replay and pending-boundary rejection).

## Verified behaviour (see `before-after-reproductions.json` / `009i5a1-verify-after.fs`)

- `changed_raw_only`: `valid=0 sig=0`, pending rejected, `reused=0`, full
  replay under the new binding, **0** differing logit bytes vs an independent
  fresh replay;
- restoring the incumbent: incremental reuse restored (whole prefix reused);
- profile clear: invalidates and rejects the pending token.