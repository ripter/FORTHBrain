# R003.F.3A Milestone 5 — Production Integration Design (for R003.F.3B)

Scope: plan only. No production code, defaults, or `experiments/r003f2-metal-tiled-prefill/` archive files were modified in R003.F.3A. This document separates projection offload work from broader GPU-resident scheduling/fusion work so each contribution can be measured independently.

## 1. Appropriate Forth Operation Bindings

- Keep the existing replaceable boundaries unchanged:
  - `op-matvec-bf16 ( W X Y M K -- )`
  - `op-matmul-bf16 ( W X Y B M K -- )`
  - `op-bf16-prepare ( x scratch n -- x' )`
  - `op-bf16-prepare-batch ( X-f32 scratch-f32 B K -- X-prepared )`
- Add BF16 Metal implementations only through explicit backend overlay/selection words, analogous to R003.F.2's `forthbrain-use-metal` / `mt-overlay-q8`. Default CPU/native bindings (and qualified Q8_0 defaults) remain untouched unless a caller explicitly selects the BF16 Metal backend. No model execution code should hardcode kernel names.
- Publish a matching `kernel-contract-bf16` pair (`matvec` + `matmul`) for any BF16 Metal candidate:
  - Use a distinct contract tier/name (do not reuse `TIER-METAL-FUSED2-EXP`, which names the Q8_0 binary32 tier). The integer exact-emulation reference is a candidate for a distinct strict-parity experimental tier; FP32 `seq`/`tree`-style kernels require a separate approximate research tier.
  - Set contract fields consistently (`tier`, `min_align`, `batch_capable`, `worker_invariant`, `m_parity`, `min_k`, `max_b`, `pool_safe`, layout fields, raw/inline tokens/names) and republish records whenever the selector changes, matching `backends/apple-arm64/backend.fs` conventions.
  - `q35m-ops-batch-compatible?` calls `q35m-bf16-paired?` → `contract-pair-eligible?`; if only one of GEMV/GEMM is overlaid, the batch gate must fail closed (sequential/custom-op fallback rather than silently mixing tiers). Bind both operations (or provide an explicit paired hybrid with identical arithmetic contract).
- Update state/signature hooks (mostly already present):
  - `q35m-sig` already snapshots `action-of op-matvec-bf16`, `op-matmul-bf16`, `op-bf16-prepare`, `op-bf16-prepare-batch`, pool kernel slots, contract family fields, and `op-backend-exec-id`. Any new BF16 Metal selector/overlay must be included in `mt-exec-id` (pipeline handles, selector enum, weight mode, BF16 mode) and in the contract record so backend/selector switches invalidate cached neural state (`state-invalidated`).
  - Reuse qualification: `mt-reuse-qualified?` must continue to accept only exact-qualified configurations (same strict parity as existing R003.F.1/F.2 tiers) after whole-model validation. Approximate BF16 kernels must report unqualified (`backend-unqualified`) and be excluded from incremental state reuse.

## 2. Backend Dispatch Changes (Forth-owned)

The minimal Objective-C bridge (`metal/bridge.m`) stays unchanged: it creates objects, compiles MSL, encodes/dispatches buffers/offsets, and manages group lifecycle. All kernel selection, geometry, dtype layout, grouping, and policy remain in Forth.

1. **Pipeline ownership:** In the new experiment/backend Forth layer (do not mutate the frozen R003.F.2 archive), compile and own the BF16 pipelines alongside Q8 pipelines; include all pipeline handles in `mt-exec-id` and release them in backend close before `brain-before-unmap`/`munmap`. Compile with fast-math disabled (`compile_flags = 0`).
2. **Generalize projection descriptors:** R003.F.2's `mt-project` / `mt-project-sync` / `mt-project-grouped` assume Q8_0:
   - weight storage bytes currently `K/32*34*M`; BF16 must use `K*2*M` with overflow-safe 64-bit arithmetic;
   - input bytes currently `K/32*34*B` (quantized activation); BF16 consumes prepared `F32` activations: `K*4*B` (`K*2` axis is weight only);
   - output bytes `M*4*B` unchanged;
   - remove the Q8_0-specific `K % 32 == 0` gate for BF16 (support `K >= 0`, including odd `K`; K=0 writes +0.0; reject negative/overflow shapes);
   - add a BF16 weight resolver (`mt-resolve-weight-bf16`) that verifies zero-copy bounds against `mt-mapped-size` and 4-byte offset alignment, returning `(buffer, offset)` or the copy fallback buffer; no persistent copies in `nocopy` mode;
   - `mt-select-dispatch-bf16` chooses kernel/grid/threadgroup geometry from Forth, separate from Q8 geometry (`mt-select-dispatch`).
3. **Grouping engine generalization:**
   - Existing `op-proj-group-begin/commit/wait/abort` hooks are ideal for projection grouping, but `mt-group`/`mt-project-grouped` currently write Q8 input stride/format and validate Q8 contract/bounds. Extend the group op descriptor with dtype and per-op input/output byte sizes, shared-input dedup key `(X, B, K)` (same pointer and shape shares one upload), per-op output offsets aligned to 256 B, and max group op count/scratch capacity checks (existing `MT-GROUP-MAX-OPS = 8` covers QKV=3 plus headroom).
   - Mixed Q8_0 + BF16 groups become straightforward once each op descriptor has its dtype; this is useful for future fused schedules but is not required to get a single-BF16-projection result first.
4. **Scratch sizing (projected worst cases for 27B, B<=32):**
   - BF16 QKV input shared `X` for `B=32, K=5120`: `32*5120*4 = 655,360` B < existing `MT-DEFAULT-INPUT-CAP = 1,048,576` B.
   - BF16 QKV grouped outputs at `B=32`: `(12288 + 1024 + 1024) * 32 * 4 = 1,835,008` B < existing `MT-DEFAULT-OUTPUT-CAP = 8,388,608` B.
   - BF16 output head currently runs only for one last token (`B=1`): `248,320 * 4 = 993,280` B < output cap. Do **not** batch the output head across all prefill positions without raising/streaming scratch: `B=32` would need `31,784,960` B, exceeding the 8 MiB cap; the current model contract intentionally evaluates the head once per prefill.
   - Group input/output offsets use 256-byte alignment; all BF16 tensor offsets are 64-byte aligned (see `BF16-INVENTORY.md`).

## 3. GPU Buffer Ownership and Lifetime

- **Weights:** continue wrapping the single read-only GGUF `mmap` once via `fbm_buffer_wrap_nocopy` (zero-copy). All 49 executable and 4 unused MTP BF16 tensors have 64-byte-aligned file offsets and lie within the mapping; a BF16 descriptor is `(mt-mapped-buf, file_off)` only. No per-weight buffer allocation or weight cache is needed in `nocopy` mode; the existing `copy` fallback can retain its bounded cache if explicitly selected for diagnostics (`MT-MAX-WEIGHTS` 1024 > 49).
- **Activations/outputs:** backend-owned persistent scratch buffers grown to max observed size, reused across calls/groups; input uploads copy from CPU F32 `X` (or future GPU-resident buffers), output buffers copied back to CPU `Y` until broader GPU-resident scheduling moves consumers on-GPU. Scratch ownership is per backend/context; release on close/rebind.
- **Lifetime ordering:** `brain-before-unmap` hook must drain/abort any BF16 open/committed group, release wrapped mapping buffer and copy-cache buffers strictly before `munmap`. `mt-release-runtime` releases all BF16 pipelines/library/entry strings/scratch/queue/device. Group handles must be released on wait/abort; fault paths abort cleanly and do not leave committed groups writing into freed/reused buffers.
- **State reuse/invalidation:** weight generation (`mt-weight-gen` vs `brain-gen-id`), mapped base/size identity, group quiescence, pipeline handles, selector IDs, and weight-mode bits feed `mt-exec-id` / `op-backend-state-ok?`; any change invalidates model state. BF16 scratch resize must not invalidate numerical state by itself, but any weight map change must.

## 4. Execution Signature and Model-Layer Changes

- The numerical operation signatures do not change; model call sites remain `q35-gemv`, `q35-gemv-shared`, `q35-gemm`, `q35-gemm-shared`. Activation preparation remains an explicit separate `op-bf16-prepare` / `op-bf16-prepare-batch` step before the projection, preserving `bf16-act-preserve` vs `bf16-act-reference` selection.
- **Full-attention QKV grouping branch needs a backend predicate (projection-only scheduling touch):** current `src/qwen35-block.fs` `q35-block-inner`/`q35-block-batch-inner` only take the grouped QKV branch when `attn_q.type == 8 || attn_k.type == 8`. For 27B full-attention BF16 layers they take the `else` branch:
  - sequential: `group-begin` → V → `group-commit` → Q → K → CPU split/norm/RoPE → `group-wait`;
  - batched: `group-begin` → V → `group-commit` → Q → K → `group-wait`.
  With all three BF16 projections moved to GPU, committing after V and then enqueuing Q/K into the still-committed group is invalid. R003.F.3B needs either a Forth-level predicate (e.g., a backend/question hook `op-proj-group-qkv-together?` default false/CPU; true only for a GPU backend that can encode Q/K/V into one group) or a clean model branch that queues all three BF16 projections into one open group, commits once, and waits once before CPU split/norm/RoPE. The existing mixed Q8_0+CPU overlap branch must be preserved for other models/layers (0.8B, Q8_0 projections).
  - Expected command-buffer impact: QKV becomes **1 command buffer + 1 wait per full-attention layer** (16/token decode, 16/chunk prefill) instead of 48 separate projections (and instead of no GPU work currently). Prefill Q/K/V share one input upload (`X=B*K*4` with same pointer/shape) via existing group dedup.
- **Output head:** `q35m-logits` calls `q35-gemv` on BF16 `output.weight`; offload adds one command buffer/wait per decode token when logits are requested, and one per prefill request (once per prompt, last token). No model call-site signature change.
- **CPU fallback:** keep incumbent CPU FUSED2 bindings as the default/fallback. When BF16 Metal is explicitly selected, decide and document failure policy: unsupported config/shape/device failure should abort any open group and throw (fail closed) or fall back to the exact CPU operation before touching outputs; never silently switch an exact-qualified path to an approximate kernel. On model-level exception, existing `catch`/`q35m-txn-rollback`/`q35m-invalidate` semantics apply; group abort must release resources. Switching backend/selector or falling back must change `op-backend-exec-id`/action xts and invalidate cached state. Reuse qualification only for exact-parity configuration validated end-to-end.

## 5. Opportunities to Combine Ideas / Eliminate Synchronization (Separated from Projection Offload)

**R003.F.3B projection-only scope (measurable independently):**
1. Offload the 49 BF16 projections through `op-matvec-bf16`/`op-matmul-bf16`.
2. Group the three full-attention BF16 QKV projections into one command buffer (shared input upload, one wait) and use the existing batched GEMM op for prefill chunks; keep the output head as one GEMV.
3. Generalize the Metal group/dtype plumbing so a future schedule can mix Q8_0 and BF16 ops in one command buffer without rewriting the bridge.
4. Reuse existing scratch/input dedup; no weight copies; preserve zero-copy offsets.

**Out of scope for projection-only measurement (broader scheduling/fusion, later assignment):**
- Current 27B full-attention layer sequence has QKV → CPU split/Q-K norm/RoPE/attention/gate → Q8_0 `attn_output` (sync/one group) → CPU residual/norm → grouped Q8_0 FFN up/gate → CPU SwiGLU → Q8_0 FFN down → CPU residual/norm. There are no adjacent same-input Q8_0 + BF16 projections to fuse in the current dependency graph; mixed-dtype grouping mainly benefits future layouts where dependencies permit.
- Eliminating the remaining ~240 CPU↔GPU waits per token requires moving RMSNorm, residual add, Q/K norm/RoPE, SwiGLU, and attention/SSM boundaries onto the GPU (or a persistent GPU command stream). That is a separate contribution and must be benchmarked against the projection-only baseline (keeping BF16 selector fixed) so its effect is not conflated with BF16 offload.
- Within projection-only scope, synchronization opportunities are limited to: one group/wait for QKV instead of per-op waits; shared input dedup; avoiding CPU/GPU round-trips for activation preparation when `bf16-act-preserve`/`reference` can be integrated as GPU prep only if contract and state signature stay exact (defer unless measured separately). Output head cannot overlap its own sampling dependency unless sampling is moved; QKV can only overlap CPU work if downstream norm/RoPE moves GPU, out of scope.

## 6. Future Compatibility Requirements

- **Replaceable operations:** keep `Defer` boundaries; any optimized BF16 kernel binds through them; model code never calls a kernel by name; toggling bindings changes `q35m-sig`.
- **Activation interventions:** `q35-attn-gate-hook`, `q35-ffn-act-hook`, `q35r-conv-hook`, `q35m-layer-hook` stay in the model/CPU path unless a later assignment explicitly moves them GPU-side. `q35m-hooks-active?` forces sequential fallback for active hooks; BF16 Metal integration must preserve that behavior and never cache state across hook changes.
- **Brainware / observation and neural-state contexts:** projections remain pure functions `(W, X) -> F32`; no hidden state in Objective-C or GPU kernels. Backend scratch/group state must become per-context (or explicitly serialized with ownership checks) before independent neural-state contexts share a process; current R003.F.2 global `mt-input`/`mt-output`/group fields assume one active Brain context. Preserve `op-backend-state-ok?`, `q35m-valid?`, transactional rollback, and layer observation hooks. If future Brainware/activation interventions run between projections, group boundaries must still flush/wait before reads of outputs and invalidate state on any intervention/binding change.

## 7. Performance Estimates (Projections, Not Measurements)

No timing in this assignment is a clean performance comparison (host was contended by OrbStack/llama-server and no production BF16 GPU kernel was performance-tuned). Existing documented profiles used as inputs:
- R003.E profile (`experiments/r003e-metal-qwen27b/PROFILE-ANALYSIS.md`, raw `evidence/profile-27b.log`): 27B decode 16 steps `251.23 ms/tok` (3.98 tok/s) with CPU BF16 QKV `20.91 ms/tok` + output `20.88 ms/tok` = `41.79 ms/tok` (16.63%); prefill 176t `B=16` `97.90 ms/tok` with CPU BF16 QKV `10.11 ms/tok` + output `0.114 ms/tok` amortized.
- R003.F.2 (`PROFILE-ANALYSIS.md`): 27B prefill `B=32` GPU exec `19.45 ms/tok`, sync bubble `5.11 ms/tok`; declared remaining CPU BF16 uncontended `~41.4 ms/tok` decode and `~10.1 ms/tok` prefill; uncontended snapshot decode `4.97 tok/s`, prefill target `~24–26 tok/s` (38–42 ms/tok).

**Assumptions for bandwidth-additive projection (clearly hypothetical; applies only to a future qualified fast BF16 kernel, not the integer reference):**
- Effective GPU streaming bandwidth for BF16 weights 250–300 GB/s (assumed in line with R003.F.2's measured Q8_0 decode `306.3 GB/s`; not measured for a BF16 kernel here).
- Weight bytes per decode token: QKV `2.349 GB` + output `2.543 GB` = `4.892 GB`; at 250–300 GB/s → `16.3–19.6 ms/tok` GPU kernel time.
- 17 extra waits/token (16 QKV groups + 1 output head) at the existing R003.F.2 decode `sync_bubble` average (~`52.2 ms/tok` / 240 commands ≈ `0.217 ms/command`) → ~`3.7 ms/tok` assumed overhead (actual overlap/marginal cost unmeasured).
- Decode baseline 4.97 tok/s (`201.2 ms/tok`) with `41.4 ms/tok` CPU BF16:
  - Zero-cost GPU (Amdahl upper bound): `201.2 − 41.4 = 159.8 ms/tok` → **`6.26 tok/s`** (+26%).
  - Bandwidth-additive projection: `201.2 − 41.4 + (16.3..19.6) + 3.7 = 179.8..183.1 ms/tok` → **`5.46–5.56 tok/s`** (+10–12%). Break-even vs CPU requires GPU kernel + added wait overhead ≤ `41.4 ms/tok` (~130 GB/s average combined). Using R003.E's contended 251.2 ms baseline gives a smaller ~+10% bandwidth-additive gain; exact emu64 is far slower than break-even and is not a performance candidate.
- Prefill `B=32`: QKV BF16 compute/weight traffic is amortized across 32 tokens (~`73.4 MB/tok` QKV weights + output head once per prompt), estimated ~`0.3–1 ms/tok` GPU kernel time plus ~16 extra waits/chunk (~`0.3–1 ms/tok` assumed) vs `10.1 ms/tok` CPU; zero-cost removal from a 38–42 ms/tok target gives `~28–32 ms/tok` (`31–36 tok/s`), and with ~1–2 ms/tok GPU/sync overhead gives **`~29–35 tok/s`** (+25–35% vs 24–26 tok/s), consistent with R003.F.2's `31–35 tok/s` bound. Larger B/QKV weight sharing favors prefill; output head is largely a decode win.

All numbers above are **projections** from documented profiles and stated assumptions, not measurements of this assignment's reference implementation. The integrated projection-only campaign (R003.F.3B) must measure decoupled selector-off/on baselines before any broader GPU-resident scheduling change is combined.
