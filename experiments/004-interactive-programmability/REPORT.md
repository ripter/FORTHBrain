# Experiment 004 — Interactive Numerical Programmability

**Result:** Standard Forth 2012 deferred words (`DEFER`, `IS`, `ACTION-OF`, `EXECUTE`, `>name`) in installed Gforth 1.0.2 are sufficient to make FORTHBrain's quantized matrix-vector operation (`matvec-q4-q8`) interactively inspectable, replaceable, composable, instrumentable, and recoverable — **without restarting Gforth, recompiling existing callers, building a plugin framework, or modifying any numerical kernel**.

- **Zero steady-state performance penalty when instrumentation is disabled**: Isolated empty-operation dispatch (`1,000,000` calls × `15` samples) measures **`+0.51 ns`** (`2.624 ns` `DEFER` vs `2.117 ns` direct) — statistically indistinguishable from direct invocation across all medium and large GEMV workloads (`4096×4096`: `313.2 µs` vs `313.3 µs`, `0.9997×`; `131072×4096`: `10.62 ms` vs `10.66 ms`, `0.9966×`; parallel `8T` `14336×4096`: `229.7 µs` vs `231.5 µs`, `0.992×`).
- **Composable runtime user operations & instrumentation**: In one continuous Gforth session ([`repl-transcript.txt`](repl-transcript.txt)), a pre-compiled caller (`run-layer`) dynamically executed `gemv-q4-q8-forth-fused4`, portable `gemv-q4-q8-scalar`, ordinary Forth orchestration `gemv-q4-q8-forth-orch`, 4-worker parallel `pool-gemv` (`rowloop`), a **brand-new user operation defined at runtime** (`user-scaled-biased-gemv`), stacked instrumentation wrappers (`wrap-stats` + `wrap-check-finite`), automatic exception recovery (`with-matvec`), and clean restoration (`matvec-reset`).
- **Independent verification**: All **966** output row checks across `tests/test_interactive_gemv.py` (covering 14 sequential replacement/composition steps on `65×256` with `64`-byte sentinels, SHA256 input immutability, NaN detection, quiescent-boundary rejection, and verbatim verification of `examples/repl-demo.fs`) plus oracle validation of every benchmarked shape passed with **`0` failures**. Archived dataset: **705 raw timing samples** (`15` samples/config across `47` configurations). All **`71`** files from Experiments 001, 001A, 002, 003, and 003A are checksum-verified unchanged (`previous_archives_unchanged = true`, baseline commit `ad79099`).

Artifacts: [`operation-contract.md`](operation-contract.md), [`concurrency-safety.md`](concurrency-safety.md), [`environment.json`](environment.json), [`correctness-results.json`](correctness-results.json), [`raw-results.csv`](raw-results.csv), [`summary-results.csv`](summary-results.csv), [`investigation-log.md`](investigation-log.md), [`repl-transcript.txt`](repl-transcript.txt), [`next-experiment.md`](next-experiment.md).

---

## 1. Implementation Overview (Minimal Pure Forth)

No C code, custom compiler, plugin registry, or kernel rewrite was introduced:

- **[`src/interactive-gemv.fs`](../../src/interactive-gemv.fs)** (`92` lines):
  - Declares `Defer matvec-q4-q8 ( W x y M K -- )` bound by default to `' gemv-q4-q8-forth-fused4`.
  - Provides `matvec-use`, `matvec-current`, `matvec-info`, `matvec-restore` (16-deep undo stack), `matvec-reset`, exception-safe scoped override `with-matvec`, and parallel helpers `matvec-parallel-on`, `matvec-parallel-kernel`, `matvec-parallel-off`.
  - Enforces quiescent-boundary replacement (`?matvec-quiescent` rejects any binding change if `pool-busy @ 0<>`) and rejects null execution tokens (`0`).
- **[`src/interactive-wrappers.fs`](../../src/interactive-wrappers.fs)** (`98` lines):
  - Four small illustrative wrappers: `wrap-count` (invocation counter), `wrap-stats` (count + total/min/max µs), `wrap-check-finite` (portable IEEE `NaN`/`±Inf` output scanner), and `wrap-inspect` (read-only scale & output snapshot).
  - Avoids self-recursion hazards by capturing the underlying XT into each wrapper's private `Value` *before* calling `matvec-use`, invoking `*-next execute` rather than `matvec-q4-q8` directly.
- **[`examples/repl-demo.fs`](../../examples/repl-demo.fs)** (`108` lines):
  - Runnable developer-facing walkthrough whose verbatim execution output is archived in [`repl-transcript.txt`](repl-transcript.txt).

---

## 2. Demonstrated Capabilities (Verified in One Continuous Session)

Verified by both `examples/repl-demo.fs` ([`repl-transcript.txt`](repl-transcript.txt)) and `tests/test_interactive_gemv.py` ([`correctness-results.json`](correctness-results.json)):

1. **Late-bound vs. early-bound semantics**: Verified on Gforth 1.0.2 that redefining an ordinary colon word does *not* alter previously compiled callers (early binding), whereas `Defer` / `is` / `defer!` updates all compiled callers immediately (late binding).
2. **Switching all built-in implementations without restart or recompilation**: A single pre-compiled caller (`precompiled-caller`) executed `gemv-q4-q8-forth-fused4`, `gemv-q4-q8-scalar`, `gemv-q4-q8-opt`, `gemv-q4-q8-forth-orch`, `gemv-q4-q8-forth-rowloop`, `gemv-q4-q8-forth-fused2`, and parallel `pool-gemv` (`T = 4` and live `T = 8` kernel switches `rowloop → fused2 → fused4`) on identical `65×256` buffers, all passing the independent Python/NumPy oracle with intact `64`-byte sentinels and immutable inputs.
3. **Runtime user-defined numerical intervention**: Defined `user-transform` *after* `precompiled-caller` was already compiled, invoking the captured optimized GEMV, scaling `y[0]` by `2.0`, adding `+1.5` bias, and clamping `y[0..M-1]` to `[-20, +20]`. Invoking `precompiled-caller` produced outputs matching independently computed Python expectations on every row.
4. **Composable instrumentation & NaN detection**: Stacked four wrappers (`wrap-count → wrap-stats → wrap-check-finite → wrap-inspect → gemv-q4-q8-forth-fused4`), confirmed bit-identical FP32 output against un-instrumented `fused4`, accurate call counts (`1`), zero false positives on finite outputs, and positive detection (`nonfinite_detected = 1`) on a synthetic `NaN`-scale `1×32` input.
5. **Fault recovery & quiescent-boundary safety**: Verified `with-matvec` automatically restores the previous binding when a failing wrapper throws an exception, verified `matvec-restore` / `matvec-reset` leave no stale XTs and restore bit-identical default output, and verified `?matvec-quiescent` rejects `matvec-use`, `matvec-restore`, `matvec-reset`, and `matvec-parallel-kernel` whenever `pool-busy @ <> 0` (plus null-XT rejection).

---

## 3. Measured Performance Impact (`15` Samples/Config, `gforth-fast`)

Median latency (`ns/op`), IQR, and ratio vs. direct invocation (`summary-results.csv`, `705` raw samples):

### Isolated Empty-Operation Dispatch (`1,000,000` calls/sample)

| Candidate | Median (ns) | Min / Max (ns) | IQR (ns) | Delta vs Direct |
|---|---:|---|---:|---:|
| `direct-noop` | `2.117` | `2.113 / 2.243` | `0.030` | `0.000 ns` |
| `defer-noop` (`matvec-q4-q8`) | **`2.624`** | `2.586 / 2.848` | `0.060` | **`+0.507 ns`** |
| `defer-wrap-count-noop` | **`3.055`** | `2.975 / 3.132` | `0.077` | **`+0.938 ns`** |

### Single-Threaded GEMV (`direct-fused4` vs `defer-fused4` vs Enabled Wrappers)

| Shape (`M×K`) | `direct-fused4` | `defer-fused4` (no wrap) | `defer / direct` | `defer-wrap-count` | `defer-wrap-stats-finite` | `stats+finite / direct` |
|---|---:|---:|---:|---:|---:|---:|
| `1×32` | `3.47 ns` | `3.99 ns` | `1.149×` (`+0.52 ns`) | `4.80 ns` | `30.18 ns` | `8.70×` |
| `64×512` | `599.7 ns` | `605.0 ns` | `1.009×` | `606.0 ns` | `775.5 ns` | `1.293×` |
| `256×256` | `1,198.6 ns` | `1,203.1 ns` | `1.004×` | `1,204.5 ns` | `1,854.5 ns` | `1.547×` |
| `1024×1024` | `19.21 µs` | `19.24 µs` | `1.002×` | `19.30 µs` | `22.01 µs` | `1.146×` |
| `4096×4096` | `313.25 µs` | `313.16 µs` | **`1.000×`** | `312.95 µs` | `326.20 µs` | `1.041×` |
| `14336×4096` | `1,102.8 µs` | `1,100.8 µs` | **`0.998×`** | `1,099.3 µs` | `1,136.9 µs` | `1.031×` |
| `131072×4096` | `10,658.5 µs` | `10,622.0 µs` | **`0.997×`** | `10,632.5 µs` | `11,019.5 µs` | `1.034×` |

### Parallel GEMV (`direct-pool-gemv` vs `defer-pool-gemv`, `fused4`)

| Shape (`M×K`) | Workers (`T`) | `direct-pool-gemv` | `defer-pool-gemv` | `defer / direct` | IQR (`direct` / `defer`) |
|---|---:|---:|---:|---:|---|
| `1024×4096` | 4 | `21.09 µs` | `20.90 µs` | `0.991×` | `0.78 / 0.57 µs` |
| `1024×4096` | 8 | `14.10 µs` | `14.82 µs` | `1.051×` | `3.56 / 3.28 µs` |
| `4096×4096` | 4 | `84.36 µs` | `83.70 µs` | `0.992×` | `2.13 / 1.18 µs` |
| `4096×4096` | 8 | `48.37 µs` | `48.88 µs` | `1.010×` | `3.97 / 5.99 µs` |
| `14336×4096` | 4 | `307.3 µs` | `307.6 µs` | `1.001×` | `8.72 / 11.15 µs` |
| `14336×4096` | 8 | `231.5 µs` | `229.7 µs` | `0.992×` | `4.45 / 1.15 µs` |
| `131072×4096` | 4 | `3,151.5 µs` | `3,116.5 µs` | `0.989×` | `55.3 / 51.8 µs` |
| `131072×4096` | 8 | `2,528.3 µs` | `2,553.7 µs` | `1.010×` | `28.0 / 78.8 µs` |

Interpretation: Late-bound `Defer` dispatch adds `~0.5 ns` per matrix-vector call — measurable only on tiny `1×32` (`3.5 ns`) calls, and completely indistinguishable from measurement noise (`0.989×–1.010×`, well within IQR) on all realistic single-thread and parallel matrix shapes. When enabled, `wrap-stats` + `wrap-check-finite` adds `~2.7 ns` per output row `M` (scanning all `M` FP32 elements in ordinary Forth: `+3.1%–4.1%` on `4096×4096` through `131072×4096`), and drops immediately back to `+0.5 ns` when disabled.

---

## 4. Answers to the Ten Experiment Questions

1. **Can an existing caller use multiple numerical implementations without recompilation?**
   Yes (demonstrated). `precompiled-caller` and `run-layer`, compiled once against `Defer matvec-q4-q8`, executed seven distinct implementations (`scalar`, `opt`, `forth-orch`, `rowloop`, `fused2`, `fused4`, and multi-core `pool-gemv`) in one continuous session without recompilation or restart.

2. **Can a new operation be defined and installed interactively?**
   Yes (demonstrated). Both `user-scaled-biased-gemv` (in `examples/repl-demo.fs`) and `user-transform` (in `tests/test_interactive_gemv.py`) were defined at runtime after the caller was compiled, installed via `matvec-use`, and invoked immediately by the pre-compiled caller.

3. **Can users introduce behavior not anticipated by the original implementation?**
   Yes (demonstrated). Output scaling, bias injection, clamping, non-finite detection, and timing/inspection hooks were all composed around the existing kernels using ordinary Forth colon definitions without adding any engine-specific plugin hook. (These are illustrative numerical interventions, not validated LLM steering.)

4. **Can numerical operations be instrumented and restored?**
   Yes (demonstrated). Four wrappers (`wrap-count`, `wrap-stats`, `wrap-check-finite`, `wrap-inspect`) composed cleanly, preserved bit-identical FP32 outputs, detected synthetic `NaN` outputs, unwound cleanly via `matvec-restore` / `matvec-reset`, and recovered automatically from an exception via `with-matvec`.

5. **What overhead does late-bound execution introduce?**
   **`+0.51 ns`** per call (`2.624 ns` vs `2.117 ns` on isolated empty calls; `3.99 ns` vs `3.47 ns` at `1×32`), which is statistically indistinguishable from `0%` on every realistic single-threaded and parallel GEMV workload (`>= 64×512`).

6. **Does parallel execution remain compatible with interactive replacement?**
   Yes (demonstrated, at quiescent boundaries). Switching between single-thread and `4T`/`8T` parallel execution (`matvec-parallel-on` / `matvec-parallel-off`) and switching parallel worker kernels (`rowloop → fused2 → fused4`) on a live 8-worker pool passed all independent oracle checks, while replacement during active parallel execution (`pool-busy @ <> 0`) is explicitly rejected by `?matvec-quiescent`.

7. **Which Gforth language mechanisms were sufficient?**
   Standard Forth 2012 `Defer`, `is`, `action-of` (`defer@`/`defer!`), `execute`, `catch`/`throw`, `Value`, `>name name>string`, and ordinary colon definitions (`: ... ;`).

8. **What additional infrastructure was necessary?**
   Only `92` lines of pure Forth (`src/interactive-gemv.fs`) providing a 16-deep undo stack, quiescent-boundary / null-XT guards, `with-matvec` exception recovery, and thin parallel helpers — zero C code, zero plugin registry, zero Gforth changes.

9. **What concurrency and dictionary-lifetime restrictions remain?**
   Replacement and Forth compilation must occur only on the main thread at a quiescent boundary (`pool-busy = 0`); words referenced by `matvec-q4-q8`, `mv-stack`, wrappers, or `job-kernel-xt` must not be forgotten (`marker`/`forget`); newly bound `libcc` worker kernels must be prewarmed on the main thread (`matvec-parallel-kernel` handles this automatically); and replacing native ARM64 assembly kernels remains ahead-of-time rebuild/reload rather than interactive JIT patching (`concurrency-safety.md`).

10. **Are we ready to start loading real neural network tensors?**
    **Yes, for a scoped read-only tensor-loading and single-layer verification experiment (Experiment 005 — proposal, not yet implemented).** Verified block formats, competitive native/parallel `Q4_0 × Q8_0` GEMV, and zero-overhead interactive Forth programmability are all demonstrated. Remaining prerequisites before full model execution are a minimal GGUF header/tensor-slice loader, Forth-authored `FP32 → Q8_0` online activation quantization, and basic normalization/activation primitives (`RMSNorm`, `SiLU`/`SwiGLU`) — proposed in [`next-experiment.md`](next-experiment.md), without claiming full transformer inference.
