# R003.F.4A Activation Observation & Intervention

## 1. Design Goal

FORTHBrain is a programmable neural computation engine, not a closed inference runner. Keeping FFN intermediates GPU-resident inside `gx-ctx` must **never** hide activations from Forth code or silently bypass observation/intervention hooks.

## 2. Mechanism

Inside `mt-ffn-chain`:

- **Fast path (no active hook):** All 6 ops (`quant_q8(post) -> ffn_up, ffn_gate -> silu_mul -> quant_q8(swiglu) -> ffn_down`) encode into a single command buffer with 4 buffer-scope barriers and 1 host wait (`saved_waits += 1`).
- **Selective split path:** If `q35-ffn-act-hook` is non-default (`<> ['] 2drop`), OR `gx-obs-matches? ( ctx blk pos )` is true, OR `gx-int-matches? ( ctx blk pos )` is true:
  1. The command buffer splits immediately after `silu_mul_f32_exact` and performs a **single targeted host synchronization** (`+1` wait for that `(blk, pos)` only; all other layers stay fully fused).
  2. If `gx-obs-matches?` is true, `gx-obs-capture` downloads `GX-SLOT-SWIGLU` into the per-context host observation buffer.
  3. If `gx-int-matches?` is true, `gx-apply-int` modifies the requested element (`MUL`/`ADD`/`SET`), and if legacy `q35-ffn-act-hook` is set, it runs on the host buffer.
  4. The modified activation is uploaded back to `GX-SLOT-SWIGLU`, a fresh command buffer encodes `quant_q8(swiglu) -> ffn_down`, and execution resumes normally.
- **State invalidation:** `gx-int-set` and `gx-int-clear` bump the per-context monotonic `gx-int-gen` counter, which is hashed into `mt-exec-id` so stale KV/recurrent state can never be erroneously reused across interventions.

## 3. Real-Model Verification

Raw evidence: [`evidence/activation-intervention.json`](evidence/activation-intervention.json) and [`evidence/activation-intervention.log`](evidence/activation-intervention.log).

| Metric | Qwen3.5-0.8B (`blk=5, pos=0, ff=3,584`) | Qwen3.8-27B (`blk=10, pos=0, ff=17,408`) |
|---|---:|---:|
| Baseline `graph=1` sync waits | 49 | 177 |
| Targeted `gx-obs` sync waits | **50** (`+1` only) | **178** (`+1` only) |
| Resumed `graph=1` sync waits | 49 | 177 |
| Captured `swiglu` diffs vs CPU/g=0 | **0 / 3,584** | **0 / 17,408** |
| Observation logit diffs vs baseline | **0 / 248,320** | **0 / 248,320** |
| Intervention (`elem 3 SET 1000.0`) logit effect | 248,320 / 248,320 changed | 248,320 / 248,320 changed |
| `gx-int` vs `graph=0` legacy `q35-ffn-act-hook` | **0 / 248,320** diffs | **0 / 248,320** diffs |
| Legacy `q35-ffn-act-hook` under `graph=1` vs `graph=0` | **0 / 248,320** diffs | **0 / 248,320** diffs |
| Cleared & resumed logit diffs vs baseline | **0 / 248,320** | **0 / 248,320** |
| Live Metal buffers / groups after `fb-close` | `0 / 0` | `0 / 0` |

## 4. Conclusion

Both targeted per-context GPU-graph inspection/intervention (`gx-obs-enable`, `gx-int-set`) and the existing production Forth hook (`q35-ffn-act-hook`) preserve bit-exact observation, non-bypassable intervention, exact single-sync targeting, and clean resumption on both 0.8B and 27B.
