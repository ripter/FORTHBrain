# Experiment 004 — Concurrency Safety Policy for Interactive Replacement

Experiment 003A established a pure-Forth persistent worker pool (`src/parallel-gemv-q4_0-q8_0.fs`) backed by Gforth 1.0.2 POSIX pthreads (`unix/pthread.fs`) and built-in hardware atomics (`atomic+!@`, `atomic!@`, `atomic?!@`, `barrier`), with single-outstanding-operation enforcement via `pool-busy`.

Experiment 004 adopts an explicit **quiescent-boundary replacement policy** rather than attempting lock-free hot patching or concurrent dictionary mutation.

## 1. Enforced Safety Rules

1. **Quiescent-boundary enforcement (`?matvec-quiescent`)**:
   - `matvec-use`, `matvec-restore`, `matvec-reset`, `matvec-parallel-on`, `matvec-parallel-kernel`, `matvec-parallel-off`, and wrapper `enable-*` helpers all check `pool-busy @ 0<>` and throw an exception if a parallel matrix operation is active.
   - Verified in `tests/test_interactive_gemv.py` (`test_02_quiescent_boundary_and_invalid_xt_rejection`): setting `pool-busy = 1` causes every mutation word to fail cleanly without altering `matvec-q4-q8` or `job-kernel-xt`.
2. **Null execution-token rejection**:
   - `matvec-use` and `matvec-parallel-kernel` reject `0` (`null`) execution tokens before updating `Defer` or `job-kernel-xt`.
   - Callers remain responsible for passing valid Forth execution tokens with matching `( W x y M K -- )` stack effect; Forth cannot type-check arbitrary pointers at runtime.
3. **Main-thread `libcc` pre-resolution**:
   - Experiment 003A demonstrated that Gforth `libcc` lazily resolves `c-function` symbols on first call (racing if invoked concurrently by multiple workers).
   - All native kernels are pre-resolved on the main thread at load time (`prewarm-gemv-xt`), and `matvec-parallel-kernel` delegates to `pool-set-kernel`, which pre-resolves any newly installed worker kernel on the main thread via a safe `M = 0` no-op before workers ever see it.
4. **Safe parallel replacement between operations**:
   - Switching worker kernels (`rowloop`, `fused2`, `fused4`) or outer wrappers on a live persistent pool between `pool-gemv` calls is safe because `pool-gemv` finishes its completion barrier and releases `pool-busy` before returning, and the next `pool-gemv` executes a full `barrier` before waking workers.
   - Verified in `tests/test_interactive_gemv.py` (`test_01`): switching `rowloop -> fused2 -> fused4` on a live 8-worker pool between consecutive dispatches passed all independent oracle, sentinel, and immutability checks.

## 2. Explicit Concurrency and Dictionary-Lifetime Restrictions

The following actions are **unsupported** and must not be performed while worker threads are active or holding references:

- **No concurrent compilation / dictionary mutation**: Gforth's shared dictionary (`here`, `allot`, `: ... ;`) is not thread-safe. All new user definitions must be compiled on the main thread at a quiescent boundary (between parallel operations).
- **No forgetting/invalidating active definitions**: Do not execute `marker` rollbacks or `forget` on any word currently referenced by `matvec-q4-q8`, `mv-stack`, a wrapper's `*-next` `Value`, or `job-kernel-xt`.
- **Single-threaded control plane**: Interactive replacement, pool lifecycle (`pool-init` / `pool-destroy`), and `pool-gemv` submission are owned exclusively by the main Forth thread.
- **No foreign-thread entry into Gforth**: External C threads must never invoke Forth words; all threads executing Forth code are created by Gforth's `unix/pthread.fs`.
- **No interactive native machine-code patching**: Replacing ARM64 assembly kernels still requires ahead-of-time assembly, linking, and reloading the `.dylib` (not runtime JIT patching).
