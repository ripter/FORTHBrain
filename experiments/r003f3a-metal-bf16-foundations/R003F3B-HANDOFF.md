# R003.F.3B Handoff — BF16 Metal Integration / Optimization

Start from this archive and the committed repository state. R003.F.3A completed only foundational engineering, reference implementation, numerical feasibility, and integration design; **no production BF16 offload is active** and CPU/Q8_0 defaults are unchanged.

## 1. Where Everything Is

| Need | Location |
|---|---|
| Exact 49-projection/27B inventory, 0.8B zero-BF16 fact, zero-copy alignment | [`BF16-INVENTORY.md`](BF16-INVENTORY.md), [`evidence/bf16-inventory.json`](evidence/bf16-inventory.json) |
| CPU exact arithmetic (binary64 fused2 tree + trailing-odd path), Metal capability/FTZ/no-double probes, discrepancy metrics | [`NUMERICAL-FEASIBILITY.md`](NUMERICAL-FEASIBILITY.md), [`evidence/cpu-arithmetic-probe.json`](evidence/cpu-arithmetic-probe.json), [`evidence/metal-capability-probe.json`](evidence/metal-capability-probe.json), [`evidence/cpu-portable-probe.log`](evidence/cpu-portable-probe.log) |
| Three reference Metal kernels + Forth module + build/run instructions | [`REFERENCE-KERNEL.md`](REFERENCE-KERNEL.md), [`metal/bf16-ref-kernels.metal`](metal/bf16-ref-kernels.metal), [`forth/metal-bf16-ref.fs`](forth/metal-bf16-ref.fs) |
| Executed bounded harness raw/structured results and deferred larger campaign | [`QUALIFICATION-PLAN.md`](QUALIFICATION-PLAN.md), [`evidence/qualification-raw.log`](evidence/qualification-raw.log), [`evidence/qualification-summary.json`](evidence/qualification-summary.json) |
| Forth bindings, backend dispatch, grouping, state/reuse, future compatibility, performance projection assumptions | [`INTEGRATION-DESIGN.md`](INTEGRATION-DESIGN.md) |
| Focused regressions and archive integrity | [`evidence/focused-regressions.json`](evidence/focused-regressions.json), [`evidence/archive-integrity.json`](evidence/archive-integrity.json) |

Build/run:
```sh
cd ~/dev/FORTHBrain-public
make -C experiments/r003f3a-metal-bf16-foundations metal-build
make -C experiments/r003f3a-metal-bf16-foundations smoke
make -C experiments/r003f3a-metal-bf16-foundations qual
make -C experiments/r003f3a-metal-bf16-foundations focused
```
Temporary build output is under `build/tmp/r003f3a/`; all evidence is archived under `experiments/r003f3a-metal-bf16-foundations/evidence/`.

## 2. Non-Negotiable Findings / Invariants

1. **Strict parity baseline is byte-identical production CPU FUSED2 (`TIER-FUSED2`), not a tolerance gate.**
   - Paired rows: four two-lane binary64 accumulators, 16-element main loop in two 8-element halves into acc0..acc3, optional 8-tail into same accs, lane-wise `((a0+a1)+(a2+a3))` binary64 adds, horizontal add, ascending scalar tail.
   - Trailing odd row (last row when `M` odd, including `M=1`): same main loop/tree **before** an 8-element tail folded sequentially pair-wise into `v0` lanes, then horizontal add, scalar tail. GEMM/`r002-bf16-f2-pw-ldnp`/`b4_pw` mirror this; `gemv_bf16_f32_forth_fused2` does too.
   - Portable `gemv-bf16-f32` is a *different* sequential binary64 order and differs on crafted fixtures (K=8 fixture portable=1.0 vs paired fused2=0.0); do not model it as the same tree.
   - Exact emulation must match NaN priority (acc NaN > weight NaN > activation NaN), NaN payload quieting, `Inf*0`/`Inf+−Inf` → `0x7fc00000`, signed-zero underflow, and final binary64→F32 RNE including F32 subnormals.
2. **Direct Metal FP32/BF16 arithmetic cannot reproduce CPU parity:** no scalar `double` in MSL; FP32 arithmetic flushes subnormals to zero on M3 Max; MSL `bfloat` rounds to 8-bit/FTZ and is not the precision-preserving contract; FP32 intermediate overflow differs (qualification `tree` produced 30 nonfinite class mismatches). Fast `seq`/`tree` kernels are approximate/unqualified only.
3. **Strict parity is achievable via integer-only software binary64 emulation:** `emu64` matched 41/41 bounded cases with zero differing bytes/elements/nonfinite bits plus exhaustive 65,536-pattern K=1 and subnormal/order fixtures. It is intentionally slow, not a performance candidate. Any optimized strict kernel must re-pass the exact gates; do not relax acceptance criteria.
4. **49 executable BF16 projections on 27B:** 16 full-attention layers × (q 12288×5120, k/v 1024×5120) + `output.weight` (248,320×5120) = `4,891,607,040` B. 0.8B has **0** BF16 tensors (its projections are F16/Q8_0).
5. **Output head runs once per prefill request (last token only), every decode token when logits are sampled.** QKV runs every token (48 projections/token decode; one batched GEMM per matrix per chunk prefill). R003.E profile: decode BF16 QKV 20.91 ms + output 20.88 ms = 41.79 ms/token (16.63% of 251.23 ms cont.); prefill 176t B=16: QKV 10.11 ms/token, output 0.114 ms/token amortized.
6. **Zero-copy eligibility:** all 53 BF16 tensors have file offsets `% 64 == 0`; wrap the existing single gguf mmap once; BF16 descriptor is `(wrapped buffer, file_off)` with bytes `M*K*2`; no persistent weight copies.

## 3. Recommended R003.F.3B Execution Order

1. **Decide target numerical tier with owner/contract discipline.** If strict parity required: optimize the emulation path or keep CPU fallback; do not activate unqualified fast kernels. If an approximate tier is desired, define a new explicit tier/tier-id and fixed whole-model gates before evaluation; never silently replace FUSED2.
2. **Implement explicit BF16 Metal plumbing** in a new experiment/backend copy (do not edit frozen R003.F.2 archive): Forth-owned pipeline creation, BF16 weight resolver (`K*2*M`, 4-byte offset, mmap bounds), generalized group dtype/input-bytes (`B*K*4`) dedup and output offsets, BF16 dispatch geometry, scratch caps, lifecycle drain before `munmap`. Update `mt-exec-id` and contract records; overlay only `op-matvec-bf16`/`op-matmul-bf16` explicitly and remain off by default.
3. **Model QKV grouping hook:** for 27B full-attention layers the existing Q8_0 grouping condition is false for all-BF16 Q/K/V; `q35-block-inner`/`q35-block-batch-inner` need a backend-side predicate/branch to enqueue Q/K/V together in one group before commit (currently V is committed before Q/K). Keep existing mixed Q8_0 overlap branch unchanged for 0.8B/Q8_0 layers. Add 16 QKV group waits/token decode and 1 output-head wait, or fewer only with a broader scheduling change.
4. **Run bounded focused tests then the deferred larger qualification** in `QUALIFICATION-PLAN.md`: expanded differential fixtures, actual 27B row slices/zero-copy offsets, `MTL_DEBUG_LAYER=1` lifecycle/faults, `B=1..32` partial tails; if model integration proceeds, complete 248,320-float byte-identical logits across both models (0.8B is a regression guard) and reuse/invalidation transitions. Preserve raw logs; verify archive checksums.
5. **Measure projection-only contribution separately** from any later GPU-resident RMSNorm/RoPE/attention/SwiGLU/exact-sync work. Use existing benchmark methodology, record host/OrbStack contention; treat estimates in `INTEGRATION-DESIGN.md` §7 as projections only.

## 4. Open Technical Questions / Risks

- Performance of optimized strict-parity software binary64 emulation is unmeasured; likely far below GPU bandwidth without a specialized fixed-point/two-word kernel. Write a small performance feasibility probe only after numerical gates pass.
- Exotic NaN/signaling priorities beyond tested patterns and full real-tensor differential coverage remain to be validated (bounded tests matched all tested cases).
- `q35-block-inner` QKV grouping branch modification must preserve 0.8B/0.8B-like mixed-type overlap semantics, state signatures, and exception rollback; test both models.
- State-reuse and independent-context safety: current Metal backend uses global scratch/group state and assumes one active Brain; if R003.F.3B introduces context reuse/concurrency, make backend state per-context or explicitly serialize and include context identity in signatures.
- Output head batching across prefill positions is not part of the current model contract; if attempted, output scratch at B=32 (31.8 MB) exceeds current 8 MiB cap and would change invocation/cost assumptions.
- Future integration must preserve activation-prep modes (`bf16-act-preserve` vs optional `bf16-act-reference`), intervention hooks, and `q35m-hooks-active?` sequential fallback.

## 5. Host / Process Discipline Reminder

OrbStack and owner services were active throughout R003.F.3A; do not stop/reconfigure them, do not launch concurrent large models, do not run broad regression suites or extended GPU stress sweeps. Keep bounded fixtures under `build/tmp/<assignment-id>/`, record owned PIDs if launching drivers, promote evidence to the experiment archive, verify archive integrity and clean up temporary artifacts at closeout. No push/tag/publish/deploy without explicit owner authorization; no Claude/Anthropic models or subagents (repository policy).
