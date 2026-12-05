# Hardware Reference Notes — Apple M3 Max (R002.S)

## 1. Documented / observed hardware (see hardware-capabilities.json)

- **CPU:** Apple M3 Max (`machdep.cpu.brand_string`), 16 cores total:
  - **12 Performance cores** in two 6-core clusters; 16 MiB L2 per cluster
    (`hw.perflevel0.l2cachesize` 16777216, `cpusperl2` 6), 128 KiB L1D,
    196 KiB L1I per core.
  - **4 Efficiency cores** in one cluster; 4 MiB L2, 64 KiB L1D, 128 KiB L1I.
  - 128-byte cache line; 16 KiB pages; 2 MiB large pages available.
- **Memory:** 128 GiB unified memory (137,438,953,472 B), ~136.2 GiB usable.
  Apple advertises 400 GB/s unified-memory bandwidth for M3 Max (GPU+CPU
  aggregate); **measured CPU-only DRAM streaming read ceiling: 127.15 GB/s
  at 10 threads** (009I.4A; ~90.9 GB/s single-threaded). Do not confuse the
  aggregate advertising figure with the CPU-accessible ceiling.
- **OS/toolchain:** macOS 27.2.1 (build 26B131), Darwin 27.2.0, arm64.
  Apple clang 21.0.0, ld-27106.1, Gforth 1.0.2 arm64.

## 2. ISA feature availability (sysctl `hw.optional.arm.FEAT_*`)

Present (1): FEAT_DotProd (SDOT), **FEAT_I8MM (SMMLA)**, **FEAT_BF16**
(BF16 convert + BFMMLA-less FMA), FEAT_FP16, FEAT_FHM (FP16 FMA), FEAT_AFP,
FEAT_DPB2, FEAT_FRINTTS, FEAT_LSE/LSE2, FEAT_RDM, FEAT_FCMA, FEAT_SSBS,
FEAT_FlagM/2, FEAT_PAuth/2, FEAT_PACIMP, FEAT_ECV, FEAT_RPRES, SHA/AES/PMULL.

Absent (0): **FEAT_SME / SME2 (all variants)**, **FEAT_SVE**, FEAT_EBF16,
FEAT_FP8, FEAT_CSSC, FEAT_LUT, FEAT_FAMINMAX, FEAT_FPMR, FEAT_MTE*, FEAT_CPA*.

Key implications:
- **No ARM SME and no SVE**: the only publicly documented matrix-multiply path
  is the 128-bit NEON pipe (SDOT / SMMLA). Apple's undocumented AMX coprocessor
  is a separate, non-ISA path (see candidate G).
- **FEAT_I8MM present**: SMMLA is available in user space (execution probe OK).
- **FEAT_BF16 present but no EBF16 and no BFMMLA**: BF16 FMA (vbfmlalbq/tblbq)
  is supported; BF16 matrix-multiply (BFMMLA) is not.

## 3. User-space verification performed (R002.S)

`build/r002s/insn_probe.c` executed SDOT, SMMLA, BF16 FMA, FP16 FMA and FP64
FMA and returned OK — documented capabilities confirmed by execution, not
merely assembler acceptance (task requirement).

## 4. Instruction throughput evidence (instruction-benchmarks.json)

Single-threaded medians (7 reps, register-held operands):
- SDOT: 0.41 ns dependent chain → 0.20 ns with 4 independent accumulators
  (~1.2/cycle). Current Q8_0 kernels already use the independent-accumulator
  pattern.
- SMMLA: 0.81 ns chain → 0.41 ns independent (~2.4 instr/ns at best; 4× the
  MAC density of SDOT per instruction, but slower per instruction; packing and
  layout costs decide net benefit).
- FP64 FMA (2 lanes): 0.54 ns chain → 0.27 ns independent (~1 per 2 lanes/cyc).
- FP32 FMA (4 lanes): 0.27 ns. BF16 FMA (2 FP32 FMAs): 0.27 ns.
  FP16 FMA (4 FP32 FMAs): 0.26 ns.

## 5. Documented microarchitecture (Apple CPU Optimization Guide, public)

- P-cores have wide out-of-order NEON/FP pipelines; the guide emphasizes
  maximising independent instruction-level parallelism, avoiding false
  dependencies, 128-byte-line-friendly access, 16 KiB page considerations,
  and preferring large aligned vector loads/stores.
- L2 is partitioned per 6-core cluster (16 MiB); the model's 29.5 GB of decode
  weights far exceed all caches, so decode is DRAM-bound (memory, not L2).
- E-cores share one 4 MiB L2; worker scheduling should keep heavy kernels on
  P-cores (existing FORTHBrain pool spawns nw workers without explicit core
  affinity; see benchmark-methodology notes on 12-worker variance).

## 6. Distinctness of AMX vs SME (candidate G)

- **SME/SVE:** architecturally documented by ARM; **absent** on this SoC.
- **AMX:** Apple's undocumented matrix coprocessor. No public architectural
  reference; interface known only from independent reverse-engineering
  (e.g., the public `amx`/`matrix` research: `x4/x8/x16/x32` register files,
  `amx_ld/st/...` via an Apple-private `AMX` instruction group, load/store to
  accelerator registers, per-thread context). Capabilities vary by generation
  (M1/M2/M3/M4 differ). M3 AMX provides FP32/FP16 (and later BF16) matrix
  multiply-accumulate with configurable element sizes. Not covered by
  `hw.optional.arm.FEAT_*`.
- **Feasibility posture for R002.S:** documentation-level only; no instruction
  execution, no backend implementation. Any future AMX path would be an
  isolated optional backend with its own packing, thread-context, and
  precision-contract validation, and would carry portability/maintenance risk.

## 7. Sources and confidence

- **Documented/measured:** all `hardware-capabilities.json` values (sysctl),
  execution probes, instruction throughputs, memory ceilings (009I.4A).
- **Documented, vendor-published:** cache geometry via sysctl; Apple CPU
  Optimization Guide general guidance (public).
- **Inferred:** per-core NEON pipe width and issue rates (from throughput
  medians), AMX register/capability details (independent public reverse
  engineering; not executed here).
- **Unsupported assumptions:** none intentionally included; where an inference
  is used it is labelled (see instruction-benchmarks.json interpretation).
