# R003.B/C — Metal projection optimization and first hybrid inference

**Result:** working real Qwen3.5-0.8B text generation through FORTHBrain's actual engine, CLI, and OpenAI-compatible server. Metal performs the Q8_0 projections; all other computation remains on CPU. The prototype is slower than optimized native CPU and is explicitly experimental.

## HOW TO TRY IT

```bash
cd ~/dev/.worktrees/FORTHBrain/r003
make metal-chat
```

The target builds the Forth-authored ARM64 libraries and Metal bridge, finds `~/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf`, loads the brain, and starts greedy chat with measured stats. Try `/max-tokens 32`, `/temperature 0.8`, `/new`, and `/quit`. For another model location, first run `make metal-build MODEL=/absolute/path/to/model.gguf`.

Start the server (the chat target or `make metal-build` prepares the model alias):

```bash
./tools/server/run-server.sh \
  --model qwen35-0.8b \
  --backend metal \
  --workers 8 \
  --batch 8 \
  --context 4096 \
  --port 18632 \
  --log-stats
```

For SillyTavern, use an OpenAI-compatible/custom endpoint at `http://127.0.0.1:18632/v1`, model `qwen35-0.8b` (no real API key). Activity Monitor → Window → GPU History shows real work during generation.

## What executes on GPU

- Device: **Apple M3 Max**.
- Model: **`Qwen3.5-0.8B-UD-Q8_K_XL.gguf`**.
- GPU operations: fused2-order **Q8_0 projections**, one dispatch per projection. There are **93 Q8_0 tensors / 374,341,632 weight bytes** in persistent shared `MTLBuffer`s. A forward pass makes 93 GPU submissions; the archived short 5-token prompt plus one committed decode made 558, and the 17-token prompt plus one decode made 1,674.
- Actual model decode uses Metal GEMV. The batched Metal matmul operation was measured at B=1/2/4/8 but is not admitted by the current experimental model batch gate, so Metal prefill is sequential.
- CPU performs activation quantization, F16/F32 projections, attention, recurrent/convolution/SSM operations, normalization/RoPE/elementwise work, KV/state management, embeddings, tokenization, sampling, and all operation scheduling.
- Forth owns model architecture and operation selection. Objective-C is only an MTL object/ABI bridge; MSL implements the experimental projection. No llama.cpp, MLX, PyTorch, external server, or Apple numerical-library inference substitution is used.

Weights are immutable per brain generation and separate from conversation/KV state. Pipelines and weight/scratch buffers are reused rather than recreated per projection. Model close releases all GPU resources before GGUF unmapping.

## Milestones

- `0a7e809` — M1: R003.A/SIMD/fused2 projection kernels and raw B=1/2/4/8 measurements against single- and eight-worker CPU.
- `6548bf8` — M2: opt-in `--backend metal` hybrid execution, resource lifecycle and state-reuse protections.
- `99fda09` — M3: real generation, complete-logit capture, and numerical comparison.
- `85416a7` — M4: `make metal-chat`, OpenAI server, streaming/cancellation, and focused regressions.
- `112a0dc` — M5: bounded whole-model performance and memory comparison.

## Numerical results

The integrated Metal kernel reproduces native ARM64's four SDOT integer lanes, even/odd binary32 FMA accumulators, and pairwise reduction for the supported even-M matrices. Fast math is off. This is not a general strict-parity registration; odd-M rowloop-tail equivalence is not claimed.

For the archived real-model greedy comparison (`The capital of France is`, four generated tokens):

- **248,320 / 248,320 logits bitwise identical** to fresh single-worker native ARM64 CPU.
- Max absolute and scaled-relative difference: **0 / 0**; nonfinite values: **0 / 0**.
- Native and Metal token IDs both `11751,13,198,760` (argmax `760`). Text equality was not used as the correctness criterion.

The faster SIMD-tree candidate was **rejected**, not accommodated: max absolute logit difference **0.143022** passed the 0.25 gate, but max scaled-relative difference **0.134925** failed the fixed 0.05 gate. Its logits and raw comparison are preserved. Projection tests use independent binary64 references, finite/repeatability/canary checks, real and larger synthetic tensors, and adversarial Q8 bytes (zero/subnormal/negative small scales and int8 extrema). The adversarial cases passed with max absolute/scaled-relative difference **1.1921e-7**. See `NUMERICAL-CONTRACT.md` and `evidence/logit-comparison*.json`.

Metal disables incremental state reuse and forces full replay. Backend switches also invalidate state through the existing operation signature; CPU numerical contracts were not weakened.

## Whole-model performance

Identical model bytes, raw prompts (5 and 17 tokens), context 512, two generated tokens, greedy sampling, eight workers, configured batch 8. Native-R002 uses R002 GEMM + native elementwise; Metal uses incumbent CPU GEMM + native elementwise. Warm rows exclude run 0. Cold load is engine-internal backend selection + model load, not first-token weight upload. RSS is macOS `/usr/bin/time -l` **whole-process peak RSS**, including every run and mapping.

| Prompt | Backend | Cold load s | Warm prompt tok/s | Warm TTFT ms | Committed decode tok/s | Warm total ms | Peak RSS MiB |
|---|---|---:|---:|---:|---:|---:|---:|
| short | portable | 0.048 | 0.37 | 13,355.9 | 0.21 | 18,140.2 | 1,184.3 |
| short | native-R002 | 0.072 | 218.77 | 23.7 | 74.60 | 36.3 | 1,187.3 |
| short | Metal hybrid | 0.104 | 28.79 | 176.2 | 23.97 | 217.6 | 1,558.3 |
| long | portable | 0.050 | 0.43 | 39,234.4 | 0.21 | 44,060.7 | 1,184.8 |
| long | native-R002 | 0.071 | 264.57 | 65.2 | 74.00 | 77.8 | 1,187.9 |
| long | Metal hybrid | 0.106 | 32.67 | 521.3 | 26.19 | 558.6 | 1,557.7 |

Metal is **8.1× slower in warm long-prompt throughput** and **2.8× slower in committed decode** than best measured native. Stock native+elementwise long-prompt results were 256.95 prompt tok/s and 74.83 decode tok/s. The small sample sizes and raw timing variability prohibit a general performance-leadership claim.

For the warm long Metal request: **1,674 GPU calls**, **99.6 ms GPU execution**, **454.4 ms command total**, **9.9 ms encode+commit**, and **444.6 ms wait**. Execution overlaps wait and must not be added to it. The gap between command time and GPU execution, plus 93 blocking submissions per forward, is the largest Metal-specific overhead. Sequential prefill prevents the native batch-8 benefit. The fused2 kernel itself also loses to eight-worker CPU on the real B=1 projection (116.6 µs GPU execution versus 54.0 µs CPU; 339.1 µs complete GPU command). Weight copies are persistent, not repeated per projection.

Raw per-kernel B=1/2/4/8 rows for the real 3584×1024 tensor and synthetic 6144×5120 shape are in `evidence/projection-*.log`; medians are independently recomputed in `projection-summary.json`. Some short-run GPU timings are visibly variable; no best-row cherry-picking is used.

## Validation

**15/15 focused tests pass.** The focused driver covers model-free ABI errors and 32 buffer lifecycle iterations, adversarial projections, invalid K with untouched output canary, backend switching/state invalidation, deterministic device/queue/library/pipeline/buffer/dispatch failures, CPU-only native and portable startup with the Metal dylib absent, repeated greedy/seeded generation, reload/unload, stack balance, zero live buffers, and the existing contract-signature regression. The server test covers health, repeated greedy and seeded responses, SSE streaming, client cancellation recovery, actual GPU counters, and clean SIGTERM shutdown. Exact test totals and raw logs are under `evidence/`.

Reproduce:

```bash
make -C experiments/r003bc-first-hybrid-inference test
make -C experiments/r003bc-first-hybrid-inference server-test
make -C experiments/r003bc-first-hybrid-inference projection-measure
make -C experiments/r003bc-first-hybrid-inference model-measure
make -C experiments/r003bc-first-hybrid-inference verify-archives
make -C experiments/r003bc-first-hybrid-inference verify-processes
```

## Limitations

- Apple ARM64/Darwin, Gforth 1.0.2, Qwen3.5-0.8B only; Q8_0 K must be a positive multiple of 32. Other models are rejected clearly.
- Only Q8_0 projections are accelerated. Metal prefill is sequential, incremental state reuse is disabled, and GPU stats are cumulative process totals.
- Synchronous one-projection command submission dominates much of GPU overhead. No asynchronous/multi-mind scheduling or GPU-only inference is implemented.
- Measured bitwise equality applies to the recorded even-M model/workload, not a blanket strict-parity guarantee.
- The prototype remains slower than native CPU. Memory includes a persistent second copy of Q8_0 weights.

## Integrity and next step

`verify_archives.py` confirms **2,915/2,915** pre-R003.B/C experiment files unchanged byte-for-byte from `fecb0cc`, including **27/27 R003.A files**. Published main/release refs and the original private repository were not modified; there were no pushes, merges, tags, or publications. The owner's existing `llama-server` was left running and untouched.

**Recommended next milestone:** reduce synchronization by grouping independent projections (for example Q/K/V and gate/up) into Forth-scheduled command batches, and admit fused2-order batched prefill through a narrowly scoped experimental batch contract. Preserve the unchanged numerical gates; do not simply relabel the kernel strict-parity. Then optimize the fused2 GPU execution kernel and remaining CPU hotspots using fresh profiles.

Actual metered expenditure is not exposed by this harness. The worktree should remain active for owner experimentation.
