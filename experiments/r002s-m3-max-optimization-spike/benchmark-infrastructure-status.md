# Benchmark Infrastructure Status — R002.S

## 1. Existing reusable infrastructure (no new framework created)

| Tool | Location | Purpose | Status |
|---|---|---|---|
| Stability probe | build/r002s-stability-probe.fs → archived `tools/` | wide-config identity across worker counts | NEW (small, reusable) |
| Instruction capability probe | build/r002s/insn_probe.c → archived `tools/` | user-space SDOT/SMMLA/BF16/FP16/FP64 execution check | NEW (small, reusable) |
| Instruction throughput bench | build/r002s/insn_bench.c → archived `tools/` | single-thread instruction medians | NEW (small, reusable) |
| Small-model kernel bench | build/r002s/bench-kernels-small.fs → archived `tools/` | real 0.8B tensor GEMV GB/s + elementwise ns | NEW (small, reusable) |
| 27B decode bench | build/r002s/bench-27b-decode.fs → archived `tools/` | 27B prefill/decode tok/s, 10 workers, B=8 | NEW (small, reusable) |
| 0.8B decode bench | build/r002s/bench-08b-decode.fs → archived `tools/` | 0.8B prefill/decode tok/s, 8 workers, B=8 | NEW (small, reusable) |
| DRAM bandwidth probe | experiments/009i4a-performance-characterization/tools/dram-bw-ref.c | 2 GiB NEON streaming, 1..16 threads | reuse |
| Complete-model workloads | experiments/009i4a-performance-characterization/tools/bench-workloads.fs | W1..W5 baseline/scaling | reuse (needs checkout root) |
| Kernel sweep | experiments/009i4d-batched-prefill/tools/bench-kernels-009i4d.fs | batched GEMM vs sequential GEMV B=1..16 | reuse |
| Byte-identity regressions | tests/test_performance_009i4a.py::test_04, tests/test_batched_prefill_009i4d.py | worker-count/batch byte identity | reuse |
| Pool safety regressions | tests/test_pool_safety_009i4r3.py | pool stability gates | reuse |
| Disassembly inspection | `clang -S -march=armv8.4a+...`, `otool -tvV build/*.dylib`, `sed` of generated .s | kernel instruction inspection | reuse |

## 2. Missing infrastructure identified for the overnight assignment

1. **Kernel-vs-kernel byte-identity harness for NEW BF16/F16 variants** —
   the existing tests validate the incumbent; a parametric driver comparing an
   arbitrary new kernel against the incumbent fused2 across (B, M, K) with
   real 27B/0.8B tensors is needed. Scope: small (reuse bench-kernels-009i4d
   structure); model: cheaper implementation model.
2. **SMMLA packing microbenchmark** — measure packing+layout cost vs SDOT to
   decide the fallback target's SMMLA question. Small C or Forth tool.
3. **Core-affinity / partition observation tool** — record which cores the
   pool workers land on (needed for Rank 5; read-only; no scheduler change).
4. **Long-context attention cost driver** (candidate F, deferred) — a small
   op-attn-cached latency sweep at n_valid 1..4096 exists in 009I.4A W4; only
   needs a rerun at current HEAD when the dedicated experiment starts.

## 3. Gap assessment for launching the Neon assignment

The **primary target (BF16/FP16)** can launch with existing infrastructure:
baseline benches, byte-identity gates, stability gates, and kernel sources
are all in place. Item 2.1 (parametric new-vs-incumbent harness) is the only
recommended small preparation before or at milestone 2 of the Neon session;
it does not block milestone 1 (baseline + hypotheses).

The **fallback target (Q8_0 GEMV/SMMLA)** also has everything needed; item 2.2
is optional pre-work.

## 4. Production engine unchanged

All new tools live in `build/` (ignored) or the archived `tools/` directory of
this spike. **No production source file was modified during R002.S.** The
engine, kernels, pool, and CLI are byte-identical to the starting commit.

## 5. Remaining preparation before launching research

- (Recommended) parametric kernel-vs-incumbent byte-identity harness (2.1).
- (Optional) SMMLA packing probe (2.2).
- Verify Antigravity quota expectation: the assignment is structured with 6
  committed milestones so quota pauses are safe; the primary target's
  milestone-1 (baseline) can be completed in a short window, and each later
  milestone is independently committable.
