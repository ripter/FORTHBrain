# R003.F.3A Milestone 4 — Qualification Harness and Plan

Harness: [`forth/qualify-bf16.fs`](forth/qualify-bf16.fs) (Forth-controlled modal execution, CPU reference, canaries, repeatability, stack balance).  
Runner/analyzer: [`tools/run_qualification.py`](tools/run_qualification.py), [`tools/analyze_qualification.py`](tools/analyze_qualification.py).  
Raw/structured evidence: [`evidence/qualification-raw.log`](evidence/qualification-raw.log), [`evidence/qualification-summary.json`](evidence/qualification-summary.json), [`evidence/qualification-run-meta.json`](evidence/qualification-run-meta.json).  
Run command: `make -C experiments/r003f3a-metal-bf16-foundations qual` (bounded synthetic execution; no model load).

## 1. Fixed Gates and Distinction Between Exact and Approximate Results

- **Strict numerical qualification gate (`emu64` only):** every output element must be byte-identical to the production CPU boundary (`diff_bytes == 0`, `diff_elems == 0`, `nonfin_mismatch == 0`, and NaN payload/class bits identical). This is the same strict parity standard as the incumbent TIER-FUSED2 contract; no gate was relaxed.
- **Engineering checks (all kernels):** deterministic repeatability (two identical GPU executions produce byte-identical output), device output canaries (64-byte head/tail around every dispatch; input canaries; wrapper host canaries), `ldy > M` gap preservation, data-stack and FP-stack balance, resource lifetime (zero live Metal buffers/groups after close and repeated open/close cycles; negative dimensions/selector throw explicitly; overlay restores original xtas), and no production binding mutation.
- **Approximate research results (`seq`, `tree`):** all numeric metrics are recorded but these kernels are deliberately **not** marked exact-qualified even when individual small fixtures happen to match. They cannot be defaults or reuse-qualified without a new explicit contract tier and whole-model complete-logit gates.

Metrics definitions in the Forth harness/analyzer:
- `exact`: `diff_elems == 0 && diff_bytes == 0 && nonfin_mismatch == 0`.
- `diff_elems`: number of F32 output elements whose 32-bit patterns differ.
- `diff_bytes`: exact count of differing bytes among the 4-byte output elements that differ (bitwise XOR byte count).
- `max_abs`: maximum `|gpu − cpu|` over elements where both CPU and GPU outputs are finite (0 if none).
- `max_scaled_rel`: maximum `|gpu − cpu| / max(|cpu|, 1)` over elements where both outputs are finite.
- `nonfin_cpu` / `nonfin_gpu`: count of Inf/NaN outputs on each side; `nonfin_mismatch`: finite-vs-nonfinite or Inf-vs-NaN class mismatches; `nonfin_bitdiff`: differing elements where either side is nonfinite (captures NaN sign/payload differences even when both are NaN).

CPU reference:
- `B = 1` CPU path delegates to `gemv-bf16-f32-forth-fused2`; `B > 1` calls `gemm-bf16-f32-forth-neon` (production AMD64/ARM64 tiers; both verified byte-identical per row including trailing-odd path in `evidence/cpu-arithmetic-probe.json`).

## 2. Executed Bounded Qualification Results

### 2.1 Case matrix

41 cases × 3 kernels = **123 BF16ROW rows**. Representative real tensor dimensions are covered without loading model weights: `(B,M,K) = (1,16,5120)`, `(3,8,5120)`, `(2,4,5120)`; odd/partial shapes span `(B,M,K)` including `M ∈ {1,2,3,4,5,6,7,8,16}`, `K ∈ {0,1,7,8,15,16,17,24,31,32,33,64,129,264,512,1024,5120}`, `B ∈ {1,2,3,4,5,7}`. Synthetic deterministic patterns:

| Pattern | Content |
|---:|---|
| 0 | LCG-derived finite normal positive/negative BF16 weights and F32 activations (moderate exponents) |
| 1 | Zeros (±0), BF16/F32 subnormal boundaries, min normal, ±1 alternate values |
| 2 | Tree-order/dynamic-range cancellation fixture (`±2^60` products and `±1` products arranged by lane); includes `M=1` single-row, `M=2/3` paired/odd paths and `K=5120` |
| 3 | 009I.5B-style adversarial cancellation (weights `+1`, `−1`, `0.0625`; activations `2^24`, `0.25`; exact middle sums) |
| 4 | Extreme representable finite values (max finite BF16 `0x7f7f`, min normal `0x0080`, scaled powers of two; `K=33`/`5120` trigger F32 overflow behavior) |
| 5 | Exceptional values: ±Inf, signaling/quiet NaNs with distinct payloads, ±0, finite values; Inf*0 and Inf−Inf |

### 2.2 Aggregate results (`evidence/qualification-summary.json`)

| Kernel | Rows | Exact rows | Total differing elements | Total differing bytes | Max abs | Max scaled rel | Nonfinite CPU / GPU | Nonfinite bit diffs | Repeat / canary / stack |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `seq` | 41 | 13 | 386 | 460 | 79.75 | 1.0 | 58 / 58 (0 class mismatch) | 32 | all true |
| `tree` | 41 | 12 | 317 | 362 | 79.75 | 1.0 | 58 / 62 (30 class mismatches) | 62 | all true |
| `emu64` | 41 | **41** | **0** | **0** | **0.0** | **0.0** | 58 / 58 (0 mismatch) | **0** | all true |

Pattern breakdown (same JSON):
- Pattern 0 (normal values, 19 cases): `seq` 288 differing elements / 300 bytes, `max_abs 7.0`, `max_scaled_rel 5.97e-6`; `tree` 211 elements / 212 bytes, `max_abs 0.625`, `max_scaled_rel 6.04e-7`; `emu64` 0 differences.
- Pattern 1 (zeros/subnormals): `seq`/`tree`/`emu64` 0 differences on the executed aggregate fixtures (subnormal sensitivity is still exposed by the isolated Metal capability probe and subnormal unit cases; FTZ remains a real risk for general inputs).
- Pattern 2 (tree-order: 5 cases): `seq` 22 elements / 44 bytes (`M=2/3` paired rows differ by 1.0; `M=1` matches single-row path); `tree` and `emu64` 0 differences on this fixture.
- Pattern 3 (adversarial cancellation: 3 cases): `seq` and `tree` each 44 elements / 84 bytes (`max_abs 79.75`, includes 3.875 exact fixture); `emu64` 0.
- Pattern 4 (extreme finite: 5 cases): `seq` 0; `tree` 30 elements / 34 bytes because **FP32 intermediate tree overflow** produced nonfinite values where CPU binary64 stayed finite (30 nonfinite class mismatches); `emu64` 0 (preserves CPU finite/Inf boundary).
- Pattern 5 (NaN/Inf: 5 cases): `seq`/`tree` 32 elements / 32 bytes of nonfinite bit differences (NaN payload propagation); `emu64` 0 (bit-exact NaN payloads, Inf*0 and Inf−Inf behavior).

### 2.3 Harness/protocol checks (all PASS)

Raw summary line:
```
BF16SUMMARY cases=123 exact_fail=0 engineering_fail=0 canary_fail=0
 repeat_fail=0 stack_fail=0 stride_fail=0 host_canary_fail=0 overlay_fail=0
 lifecycle_fail=0 selector_fail=0 live_bufs=0 live_grps=0 stack_balanced=1
```
Additional rows: `BF16STRIDE ldy=10 B=2 M=7 K=24 emu64_rows_exact=1 gaps_preserved=1 guard=1 stack=1`; `BF16WRAPPER host_canaries=1`; `BF16OVERLAY changed=1 restored=1 num_eq=1`; `BF16LIFECYCLE ok=1 live_bufs=0 live_grps=0`.

## 3. Prepared Larger Qualification Campaign (Deferred, Not Executed Here)

The following is ready for R003.F.3B/later execution without repeating the foundational investigation. Use small bounded slices first, respect owner host/OrbStack constraints, capture raw logs under `experiments/<assignment>/evidence/`, and never weaken fixed gates.

1. **Exhaustive/adversarial arithmetic differential:**
   - Re-run exhaustive 65,536 BF16 weights × representative F32/infinity/subnormal/NaN inputs; expand reduced tree-order fixtures across `M` parity (1, 2, 3, odd trailing), `K mod 16 ∈ {0,1..15}`, `K mod 8 ∈ {0..7}`, and multiple lanes per accumulator.
   - Add targeted binary64 rounding-boundary fixtures (halfway cases for binary64 FMA and final F32 RNE), subnormal product/underflow both signs, max finite sums near ±F32/F64 overflow, and multi-NaN payload-order tables. Gate: exact byte equality for any strict-parity kernel; record class/payload differences even if contract only requires class.
2. **Expanded shape/layout matrix:**
   - Production-scale point shapes: `attn_q [12288,5120]`, `attn_k/v [1024,5120]`, `output.weight [248320,5120]` using bounded row slices and selected full rows; `B = 1..32` with partial final tails, `M` odd slices, `K` partial/odd slices where supported.
   - Non-contiguous host/device `ldy`, offset/guard-page boundaries, zero-copy mmap weights at their actual 27B file offsets (all `% 64 == 0`), and both activation contracts (`bf16-act-preserve`, `bf16-act-reference`) plus batched prep.
   - Canaries around W/X/Y at device and host layers, repeated executions, mixed-selector switching, zero-length dimensions, max-dimension overflow/negative rejection.
3. **Resource/lifecycle and validation:**
   - Run with `MTL_DEBUG_LAYER=1`: repeated open/close, failed open/exception cleanup, group abort/commit/wait fault paths, release ordering before `munmap`, no live buffers/groups, zero Objective-C validation errors, data/FP stack balance on every word (`depth`, `fdepth`).
4. **Model-level complete-logit qualification (when integrating into a model backend; requires owner authorization for bounded 27B runs):**
   - Compare complete `248,320`-float logits byte-for-byte for strict candidates on `Qwen3.8-27B-UD-Q8_K_XL.gguf` across `B=1..32`, partial batch tails, decode steps, incremental reuse transitions, greedy/seeded streams, and state invalidation on selector/backend switches. Keep 0.8B whole-model regression guard.
   - If a distinct approximate fast tier is proposed, its fixed gates must be established before evaluation (cf. R003.B/C `nonfinite==0`, `max_abs<=0.25`, `max_scaled_rel<=0.05` as historical contrast gates) and it must **not** be described as strict parity; match-token-only success is insufficient (R003.F.2 `sgmm_f32_exp` precedent).
   - Record raw per-run inputs/rows/logs and reconcile derived summaries independently; carry host/OrbStack contention disclosure and never present diagnostic timing as clean performance comparison.
5. **Performance campaign (separate assignment/after correctness):** follow the measurement methodology in `INTEGRATION-DESIGN.md` and existing R003.F.2 archive; benchmark projection-only changes separately from scheduling/fusion changes.

## 4. Focused Regression Results During This Assignment

See [`evidence/focused-regressions.json`](evidence/focused-regressions.json): 4/4 PASS (`cpu_batch_ops_contract_009i4d`, `metal_q8_opt_r003f1`, `metal_q8_tiled_r003f2`, `r003f3a_reference_smoke`), all with exit code 0 and expected markers. No whole-model inference or broad regression suite was run due host resource restrictions (OrbStack active; unrelated owner services present). Intermediate rules were archived under `evidence/focused-*.log`.
