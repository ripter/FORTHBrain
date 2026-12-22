# R003.F.4B — Multi-Tap Activation Observation & Intervention

## 1. Design Goal

Extending GPU residency across residual additions, RMSNorm, and inter-block layer boundaries must never obscure internal activations from Forth code or silently bypass observation/intervention hooks or replaced `Defer` operations.

## 2. Mechanism

`gx-ctx` (`forth/metal-exec-graph.fs`) exposes 8 explicit tap boundaries covering every newly GPU-resident residual, normalization, and FFN boundary:

| Tap ID | Constant | Boundary | Arena Slot | Shape |
|---:|---|---|---|---|
| `0` | `GX-TAP-SWIGLU` | FFN SwiGLU activation (`silu(gate) * up`) | `GX-SLOT-SWIGLU` | `[B, d_ff]` |
| `1` | `GX-TAP-PRE-RES1` | `attn_output` / `ssm_out` before `residual_add_1` | `GX-SLOT-OUT` | `[B, d]` |
| `2` | `GX-TAP-POST-RES1` | `res = x + out_proj` after `residual_add_1` | `GX-SLOT-RES` | `[B, d]` |
| `3` | `GX-TAP-POST-NORM` | `post_attention_norm(res)` before FFN | `GX-SLOT-IN-F32` | `[B, d]` |
| `4` | `GX-TAP-PRE-RES2` | `ffn_down` before `residual_add_2` | `GX-SLOT-OUT` | `[B, d]` |
| `5` | `GX-TAP-POST-RES2` | `out = res + ffn_down` after `residual_add_2` | `GX-SLOT-X` | `[B, d]` |
| `6` | `GX-TAP-ATTN-NORM` | `attn_norm(x)` before pre-projections | `GX-SLOT-NORM` | `[B, d]` |
| `7` | `GX-TAP-OUTPUT-NORM` | Final `output_norm(x_last)` before `output.weight` | `GX-SLOT-NORM` | `[1, d]` |

At every tap boundary, `mt-tap-maybe-split` (and the deferred-stream exit of `mt-layer-post` / `mt-final-norm`):

1. **Zero overhead when off:** When no observation, intervention, or legacy hook matches `(tap, blk, pos..pos+B-1)`, zero host waits and zero host transfers are inserted.
2. **Targeted single-sync split:** When a tap matches inside an active GPU command buffer (`GX-OFF-OP-CNT > 0`), the graph syncs **once** (`+1` wait for that exact `(blk, pos)` only), downloads the slot into `ctx`'s host observation buffer, applies `MUL`/`ADD`/`SET` if intervened, uploads the modified tensor back into the arena slot, and opens a fresh command buffer for all dependent GPU operations.
3. **CPU-coherent boundary optimization:** If `GX-OFF-OP-CNT == 0` (e.g., `0.8B` linear `PRE_RES1` immediately after CPU F16 `ssm_out`) or the final block ran on CPU (`0.8B` `blk.23` F16 FFN at `OUTPUT_NORM`), observation and intervention run directly without issuing an empty command buffer or extra host wait (`+0` waits).
4. **Legacy hook & `Defer` non-bypass:** Installing `q35-ffn-act-hook` or `q35m-layer-hook` splits automatically at `SWIGLU` or `POST-RES2` and executes the Forth hook on host memory; replacing `op-vec-add` or `op-rmsnorm` fails `mt-layer-graph-eligible?` cleanly so the custom Forth word always runs.
5. **State invalidation:** `gx-int-set-tap` and `gx-int-clear` increment per-context `gx-int-gen`, which is hashed into `mt-exec-id`, causing `q35m-sig-matches?` to invalidate stale KV/DeltaNet state automatically.

## 3. Real-Model Verification

Raw evidence: [`evidence/activation-intervention.json`](evidence/activation-intervention.json) and [`evidence/activation-intervention.log`](evidence/activation-intervention.log).
Reproduce: `python3 experiments/r003f4b-metal-residual-rmsnorm/tools/run_act_intervention.py`

### Qwen3.8-27B (`blk=9`, `OUTPUT_NORM` at `blk=63`, `d=5,120`, `ff=17,408`, `vocab=248,320`, baseline `65` waits)

| Tap | Op Tested | Waits (`base -> obs -> res`) | Obs Element Diffs | Obs Logit Diffs | Int Effect (`/248,320`) | `gx-int` vs `graph=0` Ref | Resume Diffs |
|---|---|---:|---:|---:|---:|---:|---:|
| `SWIGLU` | `SET 1000.0` (`e=3`) | `65 -> 66 -> 65` (`+1`) | `0 / 17,408` | `0` | `248,320` | **`0`** | **`0`** |
| `PRE_RES1` | `ADD 5.0` (`e=3`) | `65 -> 66 -> 65` (`+1`) | `0 / 5,120` | `0` | `248,318` | **`0`** | **`0`** |
| `POST_RES1` | `SET 12.5` (`e=7`) | `65 -> 66 -> 65` (`+1`) | `0 / 5,120` | `0` | `248,318` | **`0`** | **`0`** |
| `POST_NORM` | `MUL 2.5` (`e=5`) | `65 -> 66 -> 65` (`+1`) | `0 / 5,120` | `0` | `248,318` | **`0`** | **`0`** |
| `PRE_RES2` | `ADD -3.5` (`e=11`) | `65 -> 66 -> 65` (`+1`) | `0 / 5,120` | `0` | `248,316` | **`0`** | **`0`** |
| `POST_RES2` | `SET 9.0` (`e=13`) | `65 -> 66 -> 65` (`+1`) | `0 / 5,120` | `0` | `248,320` | **`0`** | **`0`** |
| `ATTN_NORM` | `MUL 3.0` (`e=9`) | `65 -> 66 -> 65` (`+1`) | `0 / 5,120` | `0` | `248,316` | **`0`** | **`0`** |
| `OUTPUT_NORM` | `ADD 4.0` (`e=2`) | `65 -> 66 -> 65` (`+1`) | `0 / 5,120` | `0` | `248,318` | **`0`** | **`0`** |

### Qwen3.5-0.8B (`blk=5`, `OUTPUT_NORM` at `blk=23`, `d=1,024`, `ff=3,584`, `vocab=248,320`, baseline `27` waits)

| Tap | Op Tested | Waits (`base -> obs -> res`) | Obs Element Diffs | Obs Logit Diffs | Int Effect (`/248,320`) | `gx-int` vs `graph=0` Ref | Resume Diffs |
|---|---|---:|---:|---:|---:|---:|---:|
| `SWIGLU` | `SET 1000.0` (`e=3`) | `27 -> 28 -> 27` (`+1`) | `0 / 3,584` | `0` | `248,320` | **`0`** | **`0`** |
| `PRE_RES1` | `ADD 5.0` (`e=3`) | `27 -> 27 -> 27` (`+0`, CPU F16 `ssm_out`) | `0 / 1,024` | `0` | `248,320` | **`0`** | **`0`** |
| `POST_RES1` | `SET 12.5` (`e=7`) | `27 -> 28 -> 27` (`+1`) | `0 / 1,024` | `0` | `248,320` | **`0`** | **`0`** |
| `POST_NORM` | `MUL 2.5` (`e=5`) | `27 -> 28 -> 27` (`+1`) | `0 / 1,024` | `0` | `248,319` | **`0`** | **`0`** |
| `PRE_RES2` | `ADD -3.5` (`e=11`) | `27 -> 28 -> 27` (`+1`) | `0 / 1,024` | `0` | `248,320` | **`0`** | **`0`** |
| `POST_RES2` | `SET 9.0` (`e=13`) | `27 -> 28 -> 27` (`+1`) | `0 / 1,024` | `0` | `248,320` | **`0`** | **`0`** |
| `ATTN_NORM` | `MUL 3.0` (`e=9`) | `27 -> 28 -> 27` (`+1`) | `0 / 1,024` | `0` | `248,320` | **`0`** | **`0`** |
| `OUTPUT_NORM` | `ADD 4.0` (`e=2`) | `27 -> 27 -> 27` (`+0`, CPU F16 `blk.23`) | `0 / 1,024` | `0` | `248,320` | **`0`** | **`0`** |

### Legacy Hook Non-Bypass, Signature Invalidation & Resource Cleanup

| Verification Check | Qwen3.5-0.8B | Qwen3.8-27B |
|---|---:|---:|
| Baseline `graph=2` vs `graph=0` logit diffs | `0 / 248,320` | `0 / 248,320` |
| Legacy `q35-ffn-act-hook` under `graph=2` vs `graph=0` | `0 / 248,320` | `0 / 248,320` |
| Legacy `q35m-layer-hook` under `graph=2` vs `graph=0` | `0 / 248,320` | `0 / 248,320` |
| `q35m-sig-matches?` (`before -> after set -> after clear`) | `1 -> 0 -> 0` | `1 -> 0 -> 0` |
| Live Metal buffers / groups after `fb-close` | `0 / 0` | `0 / 0` |
| Forth data / FP stack depth at exit | `0 / 0` | `0 / 0` |
