# R003.A — first Forth-controlled Metal computation

**Result:** working research prototype on Apple M3 Max. Forth discovers the GPU, compiles MSL, owns Metal buffers/pipelines, chooses dispatch geometry, submits commands, waits, validates output, and releases resources. Production FORTHBrain files and numerical defaults are unchanged.

## Run it

From the worktree/repository root:

```bash
make -C experiments/r003a-first-metal-computation metal-demo
make -C experiments/r003a-first-metal-computation test
```

Change the dense operation, dimensions, batch, and repetitions:

```bash
make -C experiments/r003a-first-metal-computation metal-demo \
  OP=gemm M=128 K=512 N=64 B=4 REPEATS=10
# OP=all, vector_add, dot_product, gemv, or gemm
```

Run the Q8_0 neural projection (autodetects the owner's small GGUF; `MODEL=/path/file.gguf` overrides):

```bash
make -C experiments/r003a-first-metal-computation neural-demo
```

Generate/open the dependency-free measured visualization:

```bash
make -C experiments/r003a-first-metal-computation html
open experiments/r003a-first-metal-computation/evidence/results.html
```

Observe genuine sustained GPU work in **Activity Monitor → Window → GPU History** (or another ordinary macOS GPU monitor):

```bash
make -C experiments/r003a-first-metal-computation neural-stress
# Default: large synthetic Q8_0 shapes, 2000 repetitions per case, no model load.
# STRESS_REPEATS=5000 lengthens the run.
```

## What runs where

| Layer | Source | Responsibility |
|---|---|---|
| Forth | `forth/demo.fs`, `forth/neural.fs` | Dimensions, deterministic inputs, quantization, buffer/pipeline selection, grids, timing, repetition, correctness, cleanup |
| Portable Forth CPU | `forth/cpu-reference.fs`; existing `src/quantize.fs`, `src/batch-ops.fs` | Binary64-accumulating references; identical input bytes |
| Existing native CPU | Forth-authored ARM64 generators under `src/arm64/` | Single-thread Q8_0 fused2 GEMV / batched GEMM comparison |
| Metal shaders | `metal/kernels.metal` | Binary32 vector add, 256-thread dot reduction, dense GEMV/GEMM, Q8_0 block projection |
| Objective-C ABI only | `metal/bridge.m` | MTL objects, shared storage, runtime compilation, generic encoding/commit/wait, errors/timestamps; **no numerical kernel or scheduling policy** |
| Python orchestration | `tools/` | PID ownership, raw-log parsing, median recomputation, HTML, archive hashes |

The ABI takes explicit device/queue/library/pipeline/buffer handles and a Forth-supplied buffer array. It does not impose global brain, mind, KV, sampling, or intervention state. This keeps shared immutable weights and independent per-mind buffers possible later without designing those systems now. No llama.cpp, PyTorch, MLX, or inference-engine dependency was added.

## Measured results

Values below are **medians independently recalculated by `tools/render_results.py` from raw repetitions**, not a mixture of per-phase extrema. CPU and GPU inputs are byte-identical. “GPU command” is bridge CPU total (encode + commit + blocking wait); “GPU execution” is the overlapping `MTLCommandBuffer` timestamp interval. “E2E” adds Forth shared-memory output retrieval. CPU paths are single-threaded.

### Synthetic dense operations, M=64 K=256 N=32 B=2, seven repetitions

| Operation | Forth CPU ms | GPU execution ms | GPU command ms | CPU/GPU command | CPU/GPU E2E | Max abs difference |
|---|---:|---:|---:|---:|---:|---:|
| Vector add (16,384 elements) | 0.188000 | 0.010375 | 0.573541 | 0.328× | 0.322× | 0 |
| Dot product | 0.238000 | 0.052750 | 0.293042 | 0.812× | 0.799× | 1.43e-6 |
| Dense GEMV | 0.295000 | 0.081833 | 0.271958 | 1.085× | 1.077× | 8.34e-7 |
| Dense batched GEMM | 15.620000 | 0.207875 | 0.830416 | 18.810× | 18.662× | 6.26e-7 |

For that GEMM, median encode/commit/wait were 14.708/8.500/807.000 µs, GPU execution was 207.875 µs, and retrieval was 1 µs. Wait and GPU execution overlap and must not be added.

### Q8_0 neural projection

Real tensor: Qwen3.5-0.8B `blk.0.ffn_gate.weight`, Q8_0, M=3584 K=1024, 3,899,392 bytes, copied from the GGUF before it was unmapped. Activations are deterministic and quantized once per case; all paths receive identical Q8_0 bytes. The larger shape is synthetic, not a loaded 27B model. Three repetitions per case.

| Weight / batch | Native ARM64 CPU ms | GPU execution ms | GPU command ms | Native/GPU command | Native/GPU E2E |
|---|---:|---:|---:|---:|---:|
| Real 0.8B / B=1 | 0.143000 | 0.216750 | 0.441083 | 0.324× | 0.321× |
| Real 0.8B / B=2 | 0.173000 | 0.340083 | 0.560375 | 0.309× | 0.302× |
| Real 0.8B / B=4 | 0.285000 | 0.174667 | 0.740000 | 0.385× | 0.381× |
| Real 0.8B / B=8 | 0.565000 | 0.209125 | 0.387333 | 1.459× | 1.385× |
| Synthetic M=6144 K=5120 / B=1 | 1.478000 | 0.587458 | 0.750917 | 1.968× | 1.955× |
| Synthetic M=6144 K=5120 / B=4 | 2.831000 | 1.056250 | 1.466083 | 1.931× | 1.917× |

Across all neural cases, maximum observed GPU-versus-binary64-reference absolute difference was **1.56e-7**. The small real batches lose to the optimized CPU; batch 8 and the larger shape win. Raw rows retain substantial short-run timing variability; no production speedup is claimed.

## Numerical and memory contracts

- MSL kernels use experimental **binary32** arithmetic. Portable references multiply/accumulate in **binary64**, then round outputs to binary32. The native Q8_0 comparison is the existing binary32 ARM64 implementation.
- The runtime compiler rejected a controlled MSL `double` shader: `'double' is not supported in Metal`. No strict binary64 Metal implementation or production numerical equivalence is claimed.
- Fixed experimental gates were not relaxed after failures: max relative ≤1e-4 plus an absolute bound, finite outputs, exact repeatability, and untouched 16-byte output canaries. Vector addition additionally requires binary32 equality.
- Shared buffers expose `MTLBuffer.contents`; there is no hidden Metal staging copy in the bridge. Explicit Forth host→shared input copies are measured separately. Warm command/E2E timings exclude initialization and quantization; output retrieval is included in E2E.
- Completion synchronization is real. The archived Milestone 1 first command waited 4.494 ms; warmed commands are generally sub-millisecond. The M2 process-start MSL library/four-pipeline measurements were 553/641 µs with the OS shader cache potentially warm, not universal cold-cache numbers.
- `MTLDevice.currentAllocatedSize` can retain allocator pages after buffer release. Cleanup therefore checks explicit live buffer ownership (zero), while allocated-byte observations remain in raw logs. Unified memory does not make allocation, staging, coherence, or synchronization free.

## Validation and limitations

`make test` passes nine odd-size/boundary synthetic cases, error probes, and model-free Q8_0 batch checks. `evidence/archive-integrity.json` verifies **2,888/2,888** pre-R003 archived files against alpha.2 SHA-256 with no changes. Host snapshots record 66–67% system-wide memory free, no thermal warnings, and the pre-existing approximately 6.7 GiB-RSS idle `llama-server`; no large model was loaded.

Limitations: naive one-thread-per-row GEMV/Q8 projection, one 256-thread dot workgroup, blocking single-queue submission, short microbenchmark runs, one real tensor, synthetic larger-shape weights, K must be a multiple of 32 for Q8_0, and no complete inference/multi-mind runtime. These are isolated research words, not production backend registration.

## Recommended next experiment (not started)

**R003.B: SIMD/workgroup-per-row Q8_0 projection and command-overhead reduction.** Tune a threadgroup reduction for K/32 blocks and persistent buffer/command reuse, specifically targeting the measured real B=1/2/4 losses. Preserve the current implementation as a control, compare identical Q8_0 bytes against both CPU paths, and retain separate encode/commit/wait/GPU-timestamp/E2E measurements. Do not integrate into production unless the same numerical and repeatability gates pass across models and batch sizes.

## Evidence map

- `evidence/measurements-m2.log`, `measurements-neural.log`: authoritative raw rows.
- `evidence/results.json`, `results.html`: independently recalculated derived results and source hashes.
- `evidence/final-tests.log`, `error-probe.log`: correctness and capability probes.
- `evidence/host-resources-*.txt`, `archive-integrity.json`: host and preservation evidence.
- `CHECKPOINT.md`: milestone commits, resume commands, and preserved failed-attempt conclusions.
