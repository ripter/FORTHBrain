# R003.F.3A — BF16 Metal Integration Foundations

Assignment: R003.F.3A  
Repository: `~/dev/FORTHBrain-public`  
Branch: `feature/metal-bf16-foundations`  
Starting commit (`main`): `91ea5f2838c75f113f7ce31f9a162fd05fb695c1`  
Models (read-only, headers/directories/small probes only): `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`31,457,991,680` B), `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`1,186,443,520` B)  
Hardware: Apple M3 Max (12P+4E, 128 GiB unified memory, Gforth 1.0.2 ARM64)  
Host conditions: OrbStack Helper active, owner `llama-server` resident; no owner service touched, no 27B inference run, no broad regression suite, no extended GPU stress tests.  
Status: **COMPLETE — isolated research feature branch; no production behavior activated**

## 1. Milestone Summary

| Milestone | Result | Deliverables |
|---|---|---|
| 1 — BF16 operation inventory | Complete exact inventory for both models | [`BF16-INVENTORY.md`](BF16-INVENTORY.md), [`evidence/bf16-inventory.json`](evidence/bf16-inventory.json), [`tools/inventory_bf16.py`](tools/inventory_bf16.py) |
| 2 — Numerical feasibility | Complete CPU exact arithmetic characterization + Metal capability probes + discrepancy metrics | [`NUMERICAL-FEASIBILITY.md`](NUMERICAL-FEASIBILITY.md), [`evidence/cpu-arithmetic-probe.json`](evidence/cpu-arithmetic-probe.json), [`evidence/metal-capability-probe.json`](evidence/metal-capability-probe.json), [`evidence/cpu-portable-probe.log`](evidence/cpu-portable-probe.log) |
| 3 — Reference Metal implementation | Three explicit reference kernels (FP32 seq, FP32 tree-order, integer exact binary64 emulation) + Forth module; no production activation | [`REFERENCE-KERNEL.md`](REFERENCE-KERNEL.md), [`metal/bf16-ref-kernels.metal`](metal/bf16-ref-kernels.metal), [`forth/metal-bf16-ref.fs`](forth/metal-bf16-ref.fs), [`forth/smoke.fs`](forth/smoke.fs) |
| 4 — Qualification harness | Bounded CPU-vs-GPU suite with canaries, repeatability, stack balance, lifetime, exact-vs-approximate separation; larger campaign prepared | [`QUALIFICATION-PLAN.md`](QUALIFICATION-PLAN.md), [`forth/qualify-bf16.fs`](forth/qualify-bf16.fs), [`evidence/qualification-raw.log`](evidence/qualification-raw.log), [`evidence/qualification-summary.json`](evidence/qualification-summary.json), [`evidence/focused-regressions.json`](evidence/focused-regressions.json) |
| 5 — Production integration design | Forth bindings, backend dispatch/grouping, ownership, invalidation, fallback, future compatibility, clearly labeled projections | [`INTEGRATION-DESIGN.md`](INTEGRATION-DESIGN.md), [`R003F3B-HANDOFF.md`](R003F3B-HANDOFF.md) |

## 2. Key Findings

### 2.1 BF16 inventory (Milestone 1)

- **Qwen3.8-27B** has **49 executable BF16 projections** totaling `4,891,607,040` B (`4.556 GiB`): 16 full-attention layers × (`attn_q` 12,288×5,120 `125,829,120` B, `attn_k` 1,024×5,120 `10,485,760` B, `attn_v` same) plus untied `output.weight` `248,320×5,120` = `2,542,796,800` B. Four unused MTP BF16 tensors (`blk.64.*`, `251,658,240` B) are not executed.
- **Qwen3.5-0.8B** has **zero BF16 tensors** (94 F16, 93 Q8_0, 133 F32); BF16 offload changes only 27B execution.
- **Output head frequency:** evaluated **once per prefill request** (last token after final RMSNorm) and **once per decode step when logits are requested**. It is **not** evaluated at every prefill position (176-token/B=16 profile: `bf16_out_n=1`, `20,125 µs` = `0.114 ms/token` amortized). QKV is evaluated for every token (decode `48` GEMV calls/token = `20.91 ms/token`; prefill `48` batched GEMM calls per chunk = `10.11 ms/token` in the R003.E 176-token/B=16 profile).
- **Critical path:** all 49 are on the ordinary critical path. Decode BF16 total is `41.79 ms/token` (`16.63%` of R003.E's `251.23 ms/token` wall: output `20.88` + QKV `20.91`); prefill BF16 is `~10.1 ms/token` dominated by QKV. All 53 BF16 file offsets are `% 64 == 0` and in bounds, so all are zero-copy mmap-backed Metal eligible; BF16 descriptor is `(wrapped mmap buffer, file_off)` with size `M*K*2`, no persistent copy.

### 2.2 Numerical feasibility (Milestone 2)

- CPU exact behavior: BF16 decode `u16 << 16` exact (all 65,536 patterns verified); BF16×F32 product has ≤32 significant bits and is exact in binary64; accumulation is IEEE **binary64** (`fmla.2d`/`fadd.2d`, or portable sequential binary64); final output is one binary64→binary32 RNE rounding. Exhaustive K=1 (65,536 weights × 3 x values = 196,608 outputs) matched exact product+final RNE with 0 differences; subnormal/overflow/signed-zero behavior verified.
- Exact accumulation tree: four two-lane binary64 accumulators, 16-element main loop in two 8-element halves, optional 8-tail, lane-wise `((a0+a1)+(a2+a3))`, horizontal add, scalar tail; **trailing odd row (including `M=1`) uses a distinct single-row path** that reduces the tree before folding an 8-tail sequentially into `v0` lanes. Crafted K=8 fixture: portable sequential = `1.0` vs paired fused2 = `0.0`; M=1 gives `1.0`, M=3 gives `[0,0,1]`; GEMM/R002 candidates match per-row paths.
- Exceptional values: NaN quiet-payload preservation, weight-NaN priority over x-NaN, existing-accumulator-NaN priority, `Inf*0`/`Inf−Inf` → `0x7fc00000`, zero results `+0` except tiny negative F32 underflow preserving `−0`.
- Metal on M3 Max: **no scalar `double`** (`'double' is not supported in Metal`); FP32 arithmetic **flushes subnormals to zero** (6/6 probe cases); MSL `bfloat` rounds RNE at BF16 width and flushes subnormals; `ulong` 64-bit integer arithmetic works exactly. Direct Metal FP32/BF16 arithmetic therefore **cannot** reproduce the CPU contract.
- Bounded CPU-vs-Metal metrics (41 cases per kernel; exact bytes/diffs and approximate metrics separated):

| Kernel | Exact rows | Differing elements/bytes | Max abs | Max scaled rel | Nonfinite CPU/GPU | Nonfinite bit diffs |
|---|---:|---:|---:|---:|---:|---:|
| `seq` FP32 sequential | 13/41 | 386 / 460 | 79.75 | 1.0 | 58 / 58 (0 class mismatch) | 32 |
| `tree` FP32 CPU-order | 12/41 | 317 / 362 | 79.75 | 1.0 | 58 / 62 (30 class mismatch) | 62 |
| `emu64` integer binary64 tree | **41/41** | **0 / 0** | **0.0** | **0.0** | 58 / 58 (0 mismatch) | **0** |

- **Strict parity appears achievable on M3 Max Metal, but only via software emulation.** The integer-only `emu64` reference matched CPU bit-for-bit across all 41 bounded cases (including exhaustive-style subnormal, signed-zero, NaN/Inf payload, overflow, cancellation, odd/partial shape fixtures). Direct FP32/BF16 hardware kernels are approximate only; `tree` still showed intermediate FP32 overflow (30 nonfinite class mismatches) and NaN/overflow differences, and both `seq`/`tree` differ on ~25–30% of elements on normal-data fixtures.

### 2.3 Reference implementation (Milestone 3)

- Implemented `bf16_projection_f32_seq_ref`, `bf16_projection_f32_tree_ref`, and `bf16_projection_binary64_emu_ref` in one modular MSL file with shared GEMV/GEMM entry, odd/partial `M/K/B`, `K=0`, `ldy >= M`, and 64-byte offset/guard support.
- Integer `emu64` implementation: `Sd` 53-bit significand/exponent/sign/class; exact BF16×F32 product decode; binary64 FMA/add emulation with alignment, sticky and RNE; exact paired/trailing-odd tree; integer binary64→binary32 RNE including F32 subnormals/±0/Inf/NaN payloads; no GPU floating-point arithmetic (immune to FTZ).
- Forth module `forth/metal-bf16-ref.fs` provides explicit selection (`bf16ref-select-seq/tree/emu64` or `bf16ref-select n`), host wrapper `bf16ref-gemv`/`bf16ref-gemm`, caller-buffer zero-copy capable `bf16ref-dispatch`, explicit experimental `bf16ref-activate`/`bf16ref-restore` overlay of the replaceable `op-matvec-bf16`/`op-matmul-bf16` boundaries, and complete resource cleanup. No production binding is changed by default.
- Provenance: `metal/bridge.m` is byte-identical to R003.F.2 bridge (`sha256 fb299c17...7c0d298`) with no numerical kernels/scheduling; all new code is isolated under this experiment directory.

### 2.4 Qualification harness (Milestone 4)

- `forth/qualify-bf16.fs` executed **41 cases × 3 kernels = 123 rows**, covering representative 27B dimensions (`K=5120`, `M=4/8/16`), `M=1..16`, `K=0..5120`, `B=1..7`, odd/partial tails, six deterministic patterns (normal ± values, zeros/subnormals, tree-order cancellation K=8, 009I.5B 3.875 cancellation, extreme finite values, NaN/Inf payloads).
- All engineering checks pass: **0** exact failures (`emu64` 41/41 exact), **0** canary failures (device output/input + host wrapper guards), **0** repeatability failures, **0** stack-balance failures (data and FP stacks; final balanced), **0** stride/gap/canary failures (`ldy=10` > M=7 gaps preserved), **0** overlay failures (bindings changed and restored, numerical match), **0** lifecycle failures (repeat open/close, exception rejection, zero live buffers/groups), **0** selector failures. Summary: `BF16SUMMARY ... live_bufs=0 live_grps=0 stack_balanced=1`.
- Focused regressions: 4/4 PASS (`batch-ops-contract-009i4d`, `metal-q8-opt-r003f1`, `metal-q8-tiled-r003f2`, R003.F.3A smoke). All historical archives verified unchanged: **3,770/3,770** historical experiment files vs `91ea5f2`, **0** production tracked changes.
- Larger qualification campaign is prepared in `QUALIFICATION-PLAN.md` (expanded differential fixtures, real tensor rows/zero-copy offsets, B=1..32, `MTL_DEBUG_LAYER=1` fault/lifetime, complete-logit gates) for later execution without repeating this investigation.

### 2.5 Integration design and projections (Milestone 5)

- Forth bindings stay at `op-matvec-bf16`/`op-matmul-bf16`; new backend overlays must publish matched contract pairs with a distinct tier, update execution-id/state signature, remain off by default, and reject reuse for approximate kernels. Generalize Metal descriptors/group bytes from Q8_0 to dtype-aware BF16 (`K*2*M` weights, `B*K*4` F32 input, `B*M*4` output), extend zero-copy resolver and group input/output offsets. Gate: existing 27B QKV grouping branch is false for all-BF16 full-attention layers and commits V before Q/K; R003.F.3B needs a backend predicate/model branch to enqueue Q/K/V together in one group (one wait/layer), preserving existing mixed Q8_0 overlap behavior.
- Recommended R003.F.3B sequence: decide strict-emulation optimization vs explicit new approximate tier; implement plumbing; validate exact parity; measure projection-only contribution separately from later GPU-resident RMSNorm/RoPE/attention/SwiGLU/sync elimination. Do not conflate contributions.
- **Performance projections (not measurements; assumptions documented in `INTEGRATION-DESIGN.md` §7):** with a hypothetical 250–300 GB/s effective BF16 kernel and existing R003.F.2 uncontended decode baseline `4.97 tok/s` (`201.2 ms/tok`, `41.4 ms/tok` CPU BF16), zero-cost Amdahl bound is `6.26 tok/s` (+26%); bandwidth-additive projection plus ~17 added waits (~3.7 ms estimated) gives **`5.46–5.56 tok/s`** (+10–12%). For prefill `B=32`, removing/replacing ~`10.1 ms/tok` CPU BF16 projects **`~29–35 tok/s`** vs `24–26 tok/s` target (+25–35%). The integer `emu64` reference is not a performance candidate; these projections apply only to a future qualified fast kernel.

## 3. Remaining Technical Uncertainties

- Performance of any parity-preserving software binary64 kernel is unmeasured; likely far below GPU streaming bandwidth without substantial specialized fixed-point/two-word restructuring.
- Exotic NaN/signaling priority combinations beyond the bounded exhaustive K=1 and multi-NaN fixtures remain a carried differential-testing item.
- Whole-model 27B complete-logit (`248,320` floats) validation of any BF16 Metal candidate was deliberately not run in this preparatory assignment due host/resource restrictions (OrbStack/owner inference active); it is required in R003.F.3B before activation/reuse qualification.
- Whether to create a distinct approximate fast tier (and its fixed acceptance gates) is a contract/owner decision; this assignment did not weaken or redefine existing gates.
- Independent neural-state context support requires replacing current single-context global Metal scratch/group state or serializing contexts; out of scope for R003.F.3A implementation.

## 4. Repository State, Cleanup, and Model Identity

- Starting commit: `91ea5f2838c75f113f7ce31f9a162fd05fb695c1` (verified clean `main`, one worktree). Branch `feature/metal-bf16-foundations` created from it.
- Milestone commits on feature branch:
  - `2966e20` — milestone 1: BF16 projection inventory
  - `5978daa` — milestone 2: BF16 numerical feasibility and Metal capability probes
  - `6d24698` — milestone 3: BF16 Metal reference kernels and explicit Forth module
  - `079a797` — milestone 4: BF16 qualification harness, bounded evidence, focused regressions
  - final archival commit — milestone 5 integration design/handoff, archive-integrity tool/evidence, and this report (hash in `git log` / closeout; local `main` merge follows ordinary workflow only if branch remains isolated and clean).
- Branch disposition: R003.F.3A changes are confined to the new experiment directory; no production files or historical archives were modified; branch is isolated and tested, suitable for ordinary local `main` merge (no push/tag/publish/deploy). Final closeout hashes are reported by the agent closeout message.
- Artifact/process cleanup: temporary build outputs live under ignored `build/tmp/r003f3a/`; no background benchmark/model processes were launched; all owned process records are empty; historical archives verified byte-for-byte via `evidence/archive-integrity.json`; previous experiment worktree/clones not created.
- Agent model identity: **DeepSeek Flash Latest** (OpenAI-compatible provider ID `openrouter`, model ID `~deepseek/deepseek-flash-latest`) as reported by the session environment. No Claude/Anthropic models, subagents, or local model advisors were used.
- Duration: approximately **22 minutes** wall-clock from branch creation (`2026-12-20 22:46:09 EST` per reflog) to closeout (`~23:08 EST`; actual completion time may be slightly later with final commits/merge). Expenditure/token cost is not reliably available in the session environment.
