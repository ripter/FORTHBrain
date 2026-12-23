# R003.G.2A — Whole-Model Correctness Qualification (Milestone 4)

## 1. Models

Verified by `tools/verify_models.py` → `evidence/model-identity.json`:

| Model | Size (bytes) | SHA-256 |
|---|---:|---|
| Qwen3.8-27B-UD-Q8_K_XL.gguf | 31,457,991,680 (expected match) | `af36ecb6b5db1407953345b746c14ac93f0657dda413910b4348683a2d990377` (expected match) |
| Qwen3.5-0.8B-UD-Q8_K_XL.gguf | 1,186,443,520 | `167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805` |

Both GGUF magic checks pass.

## 2. Drivers and scope

`tools/run_whole_model_qualification.py` runs (sequentially, recorded owned
PIDs under `build/tmp/r003g2a/pids/`) all drivers with the production
integration (`forthbrain.fs` loads the R003.G.2A graph=4 module) and
`FORTHBRAIN_METAL_VSUM=optimized`, writing raw logs under
`evidence/whole-model/` and structured summary
`evidence/whole-model-qualification.json` (`all_ok=true`, 10/10 driver/model
combinations):

1. **Archived R003.F.4D whole-model qualification**
   (`experiments/r003f4d-metal-full-attention/forth/qualify-graph4-model.fs`,
   unmodified read-only):
   - 0.8B: 17/17 cases, every complete **248,320-element FP32 logit vector
     `diffs=0 max_abs=0 nonfin=0 tok_diffs=0 ngen_eq=1`**. Covers graph4 vs
     graph3 (B=1, p17/B=8, B=32, p55/B=32), vs graph0, vs native CPU R002;
     complete persistent state (conv 1,327,104 B, rec 18,874,368 B, KV layer
     1,048,576 B, `kv_diffs=0` at lengths 20 and 121); long p400/B=32; seeded;
     incremental continuation (`reused`); edited-history replay; repeated
     prompt; unrelated-conversation isolation; graph
     4→3→2→1→0→4 roundtrip; native CPU↔Metal backend roundtrip; incremental
     graph 4↔3 transitions; overflow error and recovery. `caught=1`, final
     `NQ_LIVE_BUFS_CLOSED=0 NQ_LIVE_GRPS_CLOSED=0 NQ_DEPTH=0 NQ_FDEPTH=0`.
   - 27B: 17/17 cases, every complete **248,320-logit vector `diffs=0
     max_abs=0 nonfin=0 tok_diffs=0 ngen_eq=1`**. Covers graph4 vs graph3
     (bf16 auto/strict), vs graph0, vs native CPU R002; complete persistent
     state (conv 5,898,240 B, rec 150,994,944 B, KV layer 2,097,152 B,
     `kv_diffs=0` at length 20); long p166/B=32; seeded; incremental; edited;
     repeated; unrelated; graph/backend roundtrips; transitions; overflow
     recovery; `NQ_LIVE_*_CLOSED=0 ... DEPTH=0 FDEPTH=0`.
2. **New direct selector comparison driver**
   (`forth/qualify-graph4-vsum-selectors.fs`): compares original graph=4 vsum
   (selector incumbent) against optimized graph=4 vsum on both models with
   complete 248,320-logit vectors and generated token sequences:
   - B=1 p17/t4, batched B=8 p17/t4, batched B=32 p55/t5 (partial final chunk),
     partial final batch p67/B=32 (chunks 32+32+3), sequential B=1 p55/t4,
     longer populated context (27B p166/B=32; 0.8B p200/B=32), seeded sampling
     (temp 0.8, top-k 40, top-p 0.95, seed 123456789), greedy. All 7 cases per
     model: `diffs=0 max_abs=0 nonfin=0 tok_diffs=0 ngen_eq=1`, and counters
     show incumbent runs dispatched incumbent-only and optimized runs
     optimized-only with `fallbacks=0`.
   - Complete persistent state comparison between selectors at p17/B=8/t4:
     0.8B conv 1,327,104 B / rec 18,874,368 B / KV 1,048,576 B layer /
     `conv_diffs=0 rec_diffs=0 kv_diffs=0 logit_diffs=0 tok_diffs=0`; 27B conv
     5,898,240 B / rec 150,994,944 B / KV layer 2,097,152 B / all diffs 0,
     identical state digests.
   - Selector-switch state-signature rule: after an incumbent turn,
     `metal-use-vsum-optimized` (runtime selector change without `fb-reset`)
     invalidates the signature (`fb-cache-valid?` true→false); the next
     incremental request reports `reused=0`, `full_replay=true`,
     `reason=state-invalidated`, and matches a fresh optimized full replay
     with `diffs=0 tok_diffs=0`. No cached state is retained across the
     selector change.
   - Close/lifecycle: `VSUM_SEL_LIVE_BUFS=36 LIVE_GRPS=0` while open,
     `VSUM_SEL_CLOSED_BUFS=0 LIVE_GRPS=0 DEPTH=0 FDEPTH=0`.
3. **Archived taps/custom-op qualification**
   (`qualify-graph4-taps-custom.fs`, unmodified read-only) with optimized
   selector on both models:
   - `TAP_OBS name=attn_gated tap=16 nelem=qdim expected=qdim logit_diffs=0`
     (0.8B 2048, 27B 6144);
   - `TAP_INT name=attn_gated tap=16 effect_diffs>0 restore_diffs=0`;
   - custom `op-attn-cached`, `op-sigmoid-mul`, `op-rmsnorm` bindings and
     legacy `q35-attn-gate-hook` each hit >0, `logit_diffs=0` (non-bypass and
     exact incumbent CPU fallback); state signature changes on binding;
   - `GC_LIVE_BUFS_CLOSED=0 GC_LIVE_GRPS_CLOSED=0 GC_DEPTH=0 GC_FDEPTH=0`.
4. **New SET/ADD/MUL intervention qualification**
   (`forth/qualify-vsum-interventions.fs`) on both models with optimized
   selector: tap 16 observation non-perturbing (`logit_diffs=0`,
   `nelem=qdim`); all three intervention ops (`MUL` op 0, `ADD` op 1, `SET`
   op 2) mutate complete logits (`effect_diffs>0`) and restore exactly
   (`restore_diffs=0`); `INT_DEPTH=0 INT_FDEPTH=0`, zero live buffers/groups
   after close.
5. **Archived fault/cancellation qualification**
   (`qualify-graph4-faults.fs`, unmodified read-only) with optimized selector
   on both models:
   - KV download fault caught, recovery diffs 0;
   - KV upload fault (0.8B path caught; 27B direct upload caught) and recovery
     diffs 0; unfaulted upload retry `caught=0 upload_attempts=1`;
   - mid-attention fault caught, reset/recovery diffs 0;
   - decode cancellation (`ngen=2`) and prefill progress-callback cancellation
     caught, both recover with diffs 0;
   - KV allocation fault caught, recovery diffs 0;
   - unload with open group: `live_bufs=0 live_grps=0 depth=0 fdepth=0`,
     `GF4_DONE`.

## 3. Totals

- Archived whole-model qualification: 34/34 cases, 34 × 248,320 = 8,442,880
  compared logit words, 0 differences (3 complete persistent-state records,
  all 0 diffs).
- Direct selector comparison: 14/14 cases (both models), 14 × 248,320 logit
  words, 0 differences, 2 complete persistent-state comparisons (all 0 diffs),
  2 selector-switch state-signature tests (both replay with state-invalidated
  and 0 diffs).
- Observation/intervention: 2 observation checks, 6 intervention ops
  (MUL/ADD/SET × 2 models), all effect/restore checks pass.
- Taps/custom-op: 2 models, all logit diffs 0, all resource checks pass.
- Faults/cancellation: 2 models, all recovery diffs 0, zero live groups/buffers
  and stack balance 0/0.

## 4. Reproduction

```sh
export TMPDIR="$PWD/build/tmp/r003g2a"
export XDG_CACHE_HOME="$PWD/build/cache"
export FORTHBRAIN_LIBDIR="$PWD/build"
python3 experiments/r003g2a-metal-parallel-vsum/tools/verify_models.py
python3 experiments/r003g2a-metal-parallel-vsum/tools/run_whole_model_qualification.py \
  --models 08b 27b
```
