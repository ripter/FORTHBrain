# R003.F.4A — Buffer and State Ownership Architecture

## 1. Problem Statement

The incumbent Metal backend (`experiments/r003f3b-metal-bf16-projections/forth/metal-backend.fs`) stores mutable execution state in global Forth variables (`mt-input`, `mt-output`, `mt-grp-handle`, `mt-grp-state`, `mt-grp-dst/off/bytes`, `mt-queue`). While safe for a single controller, extending global scratch buffers to hold more GPU-resident intermediates, KV caches, or DeltaNet states would make future **multi-context / multi-mind** inference impossible without a rewrite.

R003.F.4A introduces a clean two-tier ownership split without breaking the existing single-controller API or copying model weights.

---

## 2. Two-Tier Resource Taxonomy

### Tier 1 — Immutable Shared Resources (Safe Across Independent Contexts)

| Resource | Owner | Backing / Lifetime | Mutable? |
|---|---|---|---|
| `MTLDevice` (`mt-device`) | Backend singleton | Process-lifetime while Metal active; released on `mt-release-runtime` | No |
| `MTLLibrary` (`mt-library`) | Backend singleton | Compiled once with `compile_flags = 0` (fast math OFF) | No |
| `MTLComputePipelineState` handles | Backend singleton | Q8_0 (`b1/b4/opt/simd/sgmm`), BF16 (`a6/a6b4/a5/dd/f32`), exec ops (`silu_exact`, `quant_q8_exact`) | No |
| Zero-copy GGUF mapping (`mt-mapped-buf`) | Backend singleton tied to `brain-gen-id` | `newBufferWithBytesNoCopy:` over read-only `mmap` (`copied_bytes = 0`). Released strictly before `munmap()` via `brain-before-unmap`. | **No (read-only)** |
| Non-mmap fallback weight cache (`mt-weight-*`) | Backend singleton tied to `brain-gen-id` | Only populated for non-mmap test tensors (`copy_hits`). Never modified after upload. | No |

### Tier 2 — Mutable Per-Context Execution Resources (`gx-ctx`)

| Resource | R003.F.4A Owner | Future Multi-Context Owner | Lifetime / Release Rule |
|---|---|---|---|
| `MTLCommandQueue` | `gx-ctx.queue` (new dedicated queue per context) | Same | Created in `gx-ctx-create`; released in `gx-ctx-destroy` after draining |
| Command-group recording handle | `gx-ctx.group` | Same | Always ended/drained via `fbm_group_release` on sync, abort, error, or destroy |
| Intermediate GPU arena slots (`IN-F32`, `IN-Q8`, `UP`, `GATE`, `SWIGLU`, `SWIGLU-Q8`, `OUT`) | `gx-ctx.arena[0..6]` (lazily grown shared `MTLBuffer`s) | Same | Owned solely by `gx-ctx`; zero aliasing across contexts; freed in `gx-ctx-destroy` |
| Slot hazard bitmasks & op descriptor table | `gx-ctx.hazards`, `gx-ctx.ops` | Same | Cleared on `gx-begin`, `gx-sync`, `gx-abort` |
| Per-context counters & telemetry | `gx-ctx.stats` | Same | Resettable per context without affecting sibling contexts |
| Targeted observation/intervention state | `gx-ctx.obs`, `gx-ctx.int` | Same | Per-context; mutations bump `gx-ctx.int_gen` (in `mt-exec-id`) |
| Legacy scratch (`mt-input`, `mt-output`, `mt-grp-*`) | Retained for incumbent/non-FFN projections (`graph=0` & fallback) | Migrates into `gx-ctx` in R003.F.4B/C | Drained before release; zero leaks |
| KV cache (`q35-k-base`, `q35-v-base`, `q35-pos-base`) | Host RAM (unchanged in R003.F.4A) | Per-context `gx-ctx` GPU-resident buffers (R003.F.4C) | Validated by `q35-sig` + `brain-gen-id` |
| DeltaNet recurrent & conv state | Host RAM (unchanged in R003.F.4A) | Per-context `gx-ctx` GPU-resident buffers (R003.F.4C) | Validated by `q35r-sig` + `brain-gen-id` |
| Execution signature & context op bindings | Global `q35m-sig` (single-controller today) | Per-context struct alongside `gx-ctx` | Updated to include `op-ffn-chain` and `gx-int-gen` |

---

## 3. Ownership & Lifetime Invariants

1. **Zero-copy weights strictly preserved:** `mt-mapped-buf` wraps the read-only GGUF `mmap` (`copied_bytes == 0`). `gx-ctx` borrows `(mt-mapped-buf, offset)` slices read-only and never releases or mutates Tier 1 resources.
2. **Drain-before-free:** `gx-ctx-destroy` and `mt-before-brain-unmap` always call `gx-abort` (which calls `fbm_group_release`, guaranteed to `waitUntilCompleted` if `state == FBM_GROUP_COMMITTED`) strictly before releasing any `MTLBuffer` or allowing `munmap()`.
3. **No global mutable state added for execution graphs:** All new arena buffers, command queues, hazard trackers, op sequences, and intervention tables live inside the `gx-ctx` heap struct (`GX-CTX-BYTES`). `metal-backend.fs` keeps only one pointer `gx-default-ctx` pointing to the default model context created at `mt-open`.
4. **Isolation verification:** Milestone 6's `forth/exec-graph-foundation-test.fs` creates **two simultaneous `gx-ctx` instances** sharing the same `MTLDevice` and read-only weights, runs distinct input payloads through both concurrently/interleaved, and verifies bit-exact non-interfering outputs and `live_bufs == 0`, `live_grps == 0` after destroying both.
5. **In-place host aliasing safety:** In batched prefill (`q35-block-batch-inner` / `q35r-block-batch-inner`), the caller passes `q35b-norm` as *both* `post` input and `down` output. Because `mt-ffn-chain` uploads `post` into `GX-SLOT-IN-F32` before writing back `GX-SLOT-OUT` into `down`, aliasing `post == down` is 100% safe by construction.
6. **Memory growth & reuse:** Arena slots grow monotonically to the high-water mark (`max(4096, needed)` bytes, rounded to 256-byte alignment) across `B = 1..32` transitions. Switching `B = 32 → B = 1 → B = 32` performs zero reallocations after warmup; downsizing frees cleanly on `gx-ctx-destroy` / `fb-close`.

### R003.F.4A Arena Footprint (Worst-Case `B = 32`, `d_model = 5,120`, `d_ff = 17,408`)

| Arena Slot | Bytes at `B = 1` | Bytes at `B = 32` (high-water mark) |
|---|---:|---:|
| `GX-SLOT-IN-F32` (`post`) | 20,480 B | 655,360 B |
| `GX-SLOT-IN-Q8` (`post_q8`) | 5,632 B | 174,336 B |
| `GX-SLOT-UP` (`up`) | 69,632 B | 2,228,224 B |
| `GX-SLOT-GATE` (`gate`) | 69,632 B | 2,228,224 B |
| `GX-SLOT-SWIGLU` (`swiglu`) | 69,632 B | 2,228,224 B |
| `GX-SLOT-SWIGLU-Q8` (`swiglu_q8`) | 18,688 B | 591,872 B |
| `GX-SLOT-OUT` (`down`) | 20,480 B | 655,360 B |
| **Total per `gx-ctx` (27B)** | **~0.27 MiB** | **~8.36 MiB** |

At **8.36 MiB** per `B=32` context (and **0.27 MiB** at `B=1`), arena memory is negligible compared to the 29.3 GiB model weights (`<0.03%`).
