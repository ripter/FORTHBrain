# R003.F.4A — Forth-Controlled GPU Execution Architecture Design

> **Design principle:** Forth owns *what* computation occurs and *how* it is scheduled.
> Objective-C (`metal/bridge.m`) remains a thin platform interoperability layer.
> Metal shaders (`metal/kernels.metal`) execute numerical kernels with `compile_flags = 0` (fast math OFF).

---

## 1. Design Evaluation: Lightweight Command Sequence vs. General DAG Framework

| Criterion | Option A: Lightweight Forth-Controlled Execution Sequence (`gx-ctx` + Hazard Tracker) | Option B: General Compiled DAG / Graph Framework |
|---|---|---|
| Complexity & auditability | Low (~300 LOC Forth, zero new C graph code) | High (node pools, topological sort, fusion passes, allocator planner) |
| Forth programmability (`Defer`, hooks, Brainware) | **Direct & immediate** — Forth emits ops and reads/mutates slots explicitly | Indirect — graph compiler must be invalidated or lowered around hooks |
| Selective research synchronization | **Trivial** — Forth inserts a readback barrier only when `(blk, pos)` matches | Requires graph splitting / recompilation |
| Dynamic fallback to CPU ops | **Per-chain** — returns `false` cleanly if any `Defer` op is customized | Complex partial-graph partitioning |
| Multi-context readiness | **Built-in** — each `gx-ctx` owns its queue, arena, sequence, and hazards | Requires per-context compiled graph caches |
| Handles our actual dependency patterns? | **Yes** — transformer blocks are structured linear chains with local parallel branches (`Q/K/V`, `up/gate`) | Overkill for current hybrid model |

**Decision:** Adopt **Option A — Lightweight Forth-Controlled Execution Sequence with Buffer-Slot RAW/WAR/WAW Hazard Tracking**. We should never introduce a generic graph compiler framework before measurements justify one.

---

## 2. Core Abstractions (`forth/metal-exec-graph.fs`)

### 2.1 Execution Context (`gx-ctx`)

Each `gx-ctx` is a heap-allocated Forth descriptor representing **one independent mutable neural-execution stream** (no global mutable arena or recording state inside `metal-exec-graph.fs`):

- **Tier 1 borrowed immutable handles:** `MTLDevice`, `MTLComputePipelineState` references (`q8_mv`, `q8_mm2`, `q8_mm4`, `bf16_a6`, `bf16_a6b4`, `silu_exact`, `quant_q8_exact`).
- **Tier 2 context-owned mutable resources:**
  - `ctx-queue` — dedicated `MTLCommandQueue` per context
  - `ctx-group` — currently open/committed `fbm_group_t` handle (or `0`)
  - `ctx-state` — `GX-IDLE (0) | GX-OPEN (1) | GX-COMMITTED (2)`
  - `ctx-arena[0..GX-MAX-SLOTS-1]` — lazily grown shared `MTLBuffer` arena slots:
    - `GX-SLOT-IN-F32` (0) — uploaded FP32 input activation (`[B, K]`)
    - `GX-SLOT-IN-Q8` (1) — GPU-quantized Q8_0 input (`[B, K/32 * 34 B]`)
    - `GX-SLOT-UP` (2) — FFN `up` projection output (`[B, d_ff]`)
    - `GX-SLOT-GATE` (3) — FFN `gate` projection output (`[B, d_ff]`)
    - `GX-SLOT-SWIGLU` (4) — `silu_mul_exact(gate, up)` (`[B, d_ff]`)
    - `GX-SLOT-SWIGLU-Q8` (5) — GPU-quantized Q8_0 `swiglu` (`[B, d_ff/32 * 34 B]`)
    - `GX-SLOT-OUT` (6) — chain output (`[B, d_model]`)
  - `ctx-slot-dirty[0..GX-MAX-SLOTS-1]` — per-slot hazard bitmask (`GX-HAZ-READ=1`, `GX-HAZ-WRITE=2`)
  - `ctx-seq-ops` — bounded recorded op descriptor table (`op-kind`, `src-mask`, `dst-mask`, `contract-tier`)
  - `ctx-stats` — per-context `chains`, `dispatches`, `barriers`, `saved_waits`, `sync_splits`, `uploads`, `downloads`
  - `ctx-obs` / `ctx-int` — per-context targeted activation observation and intervention specs (position/block keyed)

### 2.2 Explicit Dependency & Barrier Rules

Before encoding each operation with `(read-mask, write-mask)`:
1. Compute `conflict = (read-mask & dirty-writes) | (write-mask & (dirty-reads | dirty-writes))`.
2. If `conflict != 0`:
   - Emit `fbm_group_memory_barrier(grp)` (`[encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]`).
   - Increment `ctx-barriers`.
   - Clear `dirty-reads` and `dirty-writes` (all prior writes are now globally visible across the encoder's buffer scope).
3. Record the operation's `read-mask` into `dirty-reads` and `write-mask` into `dirty-writes`.

**Result on the 6-op FFN chain:**
1. `quant_q8_exact(IN-F32 -> IN-Q8)` — no barrier needed (`dirty=0`).
2. `ffn_up(W_up, IN-Q8 -> UP)` — RAW on `IN-Q8` → **Barrier B1**.
3. `ffn_gate(W_gate, IN-Q8 -> GATE)` — reads `IN-Q8` (clean since B1), writes disjoint `GATE` → **0 redundant barriers!** (GPU may overlap `up` and `gate`!)
4. `silu_mul_exact(GATE, UP -> SWIGLU)` — RAW on `UP | GATE` → **Barrier B2**.
5. *(Optional split ONLY when `q35-ffn-act-hook` or `gx-obs`/`gx-int` targets `(blk, pos)`)*: commit & wait, download `SWIGLU`, run Forth hook / `gx-obs` / `gx-int`, upload modified `SWIGLU` if intervened, open fresh group.
6. `quant_q8_exact(SWIGLU -> SWIGLU-Q8)` — RAW on `SWIGLU` → **Barrier B3**.
7. `ffn_down(W_down, SWIGLU-Q8 -> OUT)` — RAW on `SWIGLU-Q8` → **Barrier B4**.
8. Commit & wait **once**, read back `OUT`.

Total: **6 dispatches, 4 minimal buffer barriers, 1 command buffer, 1 blocking wait** (vs. **2 command buffers, 2 blocking waits, `up+gate` downloads, `swiglu_q8` upload, and 2 CPU kernels** in R003.F.3B).

### 2.3 Exact Operation Descriptor Layout

Each recorded descriptor (`8 cells` = 64 bytes) inside `ctx-seq-ops`:
- `0`: `op-kind` (`GX-OP-QUANT-Q8`, `GX-OP-Q8-PROJ`, `GX-OP-BF16-PROJ`, `GX-OP-SILU-MUL`, `GX-OP-BARRIER`)
- `1`: `read-mask` (slot bitmask)
- `2`: `write-mask` (slot bitmask)
- `3`: `contract-tier` (`TIER-FUSED2`, `TIER-METAL-FUSED2-EXP`, `TIER-SCALAR`)
- `4`: `shape-b` (batch size `B`)
- `5`: `shape-m` (output rows / element count)
- `6`: `shape-k` (inner dim)
- `7`: `weight-off` (zero-copy mmap offset, or `0`)

---

## 3. Replaceable Operation Safety & Execution Signatures

The execution graph **never silently bypasses** user-replaced Forth operations or custom numerical contracts:

1. **Pre-dispatch compatibility check (`mt-ffn-chain-eligible?`):**
   - `mt-graph-enabled @` is nonzero and `mt-ready @` is nonzero.
   - `ffn_up`, `ffn_gate`, `ffn_down` are all `Q8_0` (`type == 8`).
   - `1 <= B <= 32`, `d % 32 == 0`, `ff % 32 == 0`.
   - No legacy projection group is currently open (`mt-grp-state @ == 0`).
   - Active `Defer` bindings equal the exact qualified defaults:
     - `op-matvec-q8_0 == (metal-gemv)` and `op-matmul-q8_0 == (metal-gemm)`
     - `op-silu-mul` is `silu-mul-f32` or `silu-mul-f32-forth-neon`
     - `op-quant-q8_0` is `quantize-f32>q8_0-scalar` or `quantize-f32>q8_0-forth-neon`
     - `op-quant-q8_0-batch == quantize-f32>q8_0-batch-default`
   - If **any** check fails, `op-ffn-chain` returns `false` and the model runs the unchanged incumbent CPU/grouped path.
2. **Execution signature integration:**
   - `q35m-write-sig` includes `action-of op-ffn-chain` (`/q35m-sig` updated `42` → `43` xt pairs).
   - `mt-exec-id` hashes `mt-graph-enabled`, `mt-pipe-silu-exact`, `mt-pipe-quant-q8`, and `gx-int-gen` (incremented whenever an intervention changes or clears).
   - Switching `graph=1 ↔ graph=0`, changing kernels, or mutating interventions **automatically invalidates** cached KV/DeltaNet incremental state.
3. **Numerical contract preservation:**
   - `silu_mul_f32_exact`: Certified-EFT double-single + exact software binary64 (`Sd`) fallback → **bit-exact** parity with CPU binary64 `silu-mul-f32` / `silu-mul-f32-forth-neon`.
   - `quantize_f32_q8_0_exact`: pure-integer IEEE-754 `f32_to_f16_rne` + subnormal-safe exact fallback → **byte-exact** parity with CPU `quantize-f32>q8_0-scalar` / `quantize-f32>q8_0-forth-neon`.
   - `ffn_up`, `ffn_gate`, `ffn_down`: unchanged qualified R003.F.2 Q8_0 kernels (`TIER-METAL-FUSED2-EXP`).

---

## 4. Activation Research, Intervention & Future Brainware Compatibility

Because scheduling lives in Forth:
- **Zero-cost observation when off:** Ordinary inference never inserts a mid-chain sync wait.
- **Selective inspection (`gx-obs-enable`):** Targets a specific `(blk, pos)` (or `-1` wildcard). Only matching invocations split the chain at `GX-SLOT-SWIGLU`, insert 1 host sync, copy out `SWIGLU` for Forth inspection (`gx-obs@`), and resume cleanly with **bit-identical** logits.
- **Selective intervention (`gx-int-set`):** Targets `(blk, pos, elem, op, val)`. Splits at `GX-SLOT-SWIGLU`, applies `MUL`/`ADD`/`SET` in Forth, writes the modified activation back into `GX-SLOT-SWIGLU`, and resumes on GPU — never ignored or bypassed by deferred execution.
- **Legacy hook bridging:** If `q35-ffn-act-hook` is non-default (`<> 2drop`), the chain automatically splits at `GX-SLOT-SWIGLU`, downloads `SWIGLU` into host `q35-b-swiglu`, executes the Forth hook, re-uploads `q35-b-swiglu`, and finishes `quant_q8 + ffn_down` on GPU.
- **Brainware readiness:** Future shareable packages can define custom Forth execution sequences over `gx-ctx` slots, attach custom numerical kernels or contracts, and run multiple isolated neural-state contexts sharing a single zero-copy mapped GGUF weight library.
