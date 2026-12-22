# R003.F.4D — Programmability, Taps, Custom Bindings and Lifecycle Validation

Raw evidence:

- `evidence/state/qualify-state-units.log` — independent-context/KV state units
- `evidence/graph4-interactions/taps-custom-{08b,27b}.log`
- `evidence/graph4-interactions/faults-{08b,27b}.log`
- `evidence/whole-model/qualify-{08b,27b}.log`

## 1. Independent persistent KV state units (58/58 PASS)

`forth/qualify-graph4-state-units.fs` builds two `gx-ctx` and two `g4-ctx`
contexts and runs synthetic KV writes + full attention on both:

- layer-offset isolation and batch span (`B=3`, `slot0=5`), exact K/V bit
  equality, poison canaries (`0x7fc0beef`) preserved in all unpopulated slots;
- distinct finite non-zero synthetic attention outputs per context;
- reset of A clears exactly its `len=3` positions per layer, preserves
  non-populated canaries and slot5/layer1 writes beyond length, resets owners
  to CPU, and leaves B's K/V/output byte-identical;
- destroying A releases exactly 6 g4 buffers while B survives;
- injected KV allocation failure leaves zero buffer leaks and retry succeeds;
- unallocated slot access rejected; final `live_bufs=0 live_grps=0 depth=0
  fdepth=0` (`SUMMARY passed=58 failed=0`).

## 2. Full-attention tap 16 (ATTN-GATED)

`GX-TAP-ATTN-GATED` carries `GATED` output with row length `qdim` per token
(2048 on 0.8B, 6144 on 27B). Observation and SET intervention use `-1/-1`
target matching (all blocks/blocks positions) to exercise every eligible full
block:

| Model | Observation | Intervention | Restore |
|---|---|---|---|
| 0.8B | `nelem=2048 expected=2048 logit_diffs=0 waits_delta=3 splits_delta=3` | `effect_diffs=248320 waits_delta=0` | `restore_diffs=0` |
| 27B | `nelem=6144 expected=6144 logit_diffs=0 waits_delta=16 splits_delta=16` | `effect_diffs=248319 waits_delta=0` | `restore_diffs=0` |

Observation does not alter logits and records one split per eligible full
block (3 GPU-eligible full blocks on 0.8B, 16 on 27B). SET intervention changes
the logits (248,320 of 248,320 on 0.8B; 248,319 on 27B with one logit naturally
equal) and clearing restores the baseline exactly.

## 3. Custom operations and hooks are never bypassed

`qualify-graph4-taps-custom.fs` replaces the incumbent defers with delegating
wrappers that count invocations, runs the same single-token prompt, compares
all 248,320 logits with baseline, then restores the original binding and
`fb-reset`s. Because non-default bindings/hooks make graph=4 eligible=false,
the wrappers run on the incumbent path and logits stay exact:

| Binding/hook | 0.8B hits / diffs | 27B hits / diffs |
|---|---|---|
| `op-attn-cached` wrapper | `6 / 0` | `16 / 0` |
| `op-sigmoid-mul` wrapper | `6 / 0` | `16 / 0` |
| `op-rmsnorm` wrapper | `397 / 0` | `2881 / 0` |
| `q35-attn-gate-hook` legacy hook | `6 / 0` | `16 / 0` |

Model signature lifecycle (`q35m-sig-matches?`) transitions
`before=-1 → after_bind=0 → after_restore=-1` on both models, confirming that
binding changes invalidate state reuse rather than consuming stale cached
state. Closeout on both models: `GC_LIVE_BUFS_CLOSED=0
GC_LIVE_GRPS_CLOSED=0 GC_DEPTH=0 GC_FDEPTH=0`.

## 4. Fault injection, cancellation and recovery (both models)

`forth/qualify-graph4-faults.fs` results (`FAULT_*` and recovery diffs):

| Scenario | 0.8B | 27B |
|---|---|---|
| KV download fault (`mt4-fault-kv-download`) | `caught=-1 live_grps=0 quiescent=1`, recovery `diffs=0` | `caught=-1`, recovery `diffs=0` |
| KV upload fault (`mt4-fault-kv-upload`) | model incremental `caught=-1`, direct `direct_caught=-1`, recovery `diffs=0` | model incremental safely falls back `caught=0`; direct owned-layer upload fault `direct_caught=-1`; recovery `diffs=0` |
| Unfaulted upload retry | `UPLOAD_OK caught=0 upload_attempts=1` | `UPLOAD_OK caught=0 upload_attempts=1` |
| Mid-attention fault (`mt4-fault-attn-mid`) | `caught=-1`, recovery `diffs=0` | `caught=-1`, recovery `diffs=0` |
| Decode cancellation (`cancel-after-2`) | `ngen=2`, `live_grps=0 quiescent=1`, recovery `diffs=0` | same |
| Prefill cancellation (progress callback) | `caught=-1`, `live_grps=0 quiescent=1`, recovery `diffs=0` | same |
| KV allocation fault on reload | `caught=-1`, `live_grps=0`, recovery `diffs=0` | same |
| Unload with open gx group | `live_bufs=0 live_grps=0 depth=0 fdepth=0` | same |

Note on 27B upload: with KV CPU-owned after an explicit sync, the incremental
model path may have an earlier linear-layer GPU group open; graph=4
intentionally declines that full block and runs CPU attention safely
(`attn_fallbacks+`) instead of modifying an open group. The owned-layer upload
helper was therefore fault-injected directly to cover the upload fault path on
27B; the same helper succeeds unfaulted on both models.

## 5. Mode/backend transitions and incremental state

Whole-model `qualify-graph4-model.fs` (both models 17/17 cases, all
`diffs=0 tok_diffs=0 ngen_eq=1`):

- graph 4→3→2→1→0→4 roundtrip vs graph=3 reference (`graph_switch_roundtrip_g4`)
- native CPU→graph=4 backend roundtrip (`backend_roundtrip_g4`)
- incremental graph 4→3 and 3→4 transitions force full replay and match fresh
  runs (`trans_g4_to_g3`, `trans_g3_to_g4`)
- incremental continuation (`reused=20`) vs fresh graph=0 replay; edited
  history full replay; repeated prompt and unrelated conversation isolation
- context overflow error caught (`caught=1`) with clean recovery (`diffs=0`)
- final `NQ_LIVE_BUFS_CLOSED=0 NQ_LIVE_GRPS_CLOSED=0 NQ_DEPTH=0 NQ_FDEPTH=0`

The 27B CLI/server demo additionally confirms real conversational prefix reuse,
edited-history replay, mid-stream cancellation and recovery through the user
interfaces (see `CLI-SERVER-DEMO.md`). Multi-turn reuse-on vs reuse-off
contrast (`tools/run_incremental_r003f4d.py`) is archived as
`evidence/incremental-27b-graph4-reuse-{on,off}.log` and
`evidence/incremental-27b-graph4.json`.
