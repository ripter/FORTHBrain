# Experiment 003A — Gforth Concurrency Investigation & Execution Model

## 1. Locally Verified Gforth 1.0.2 Concurrency Capabilities

Verified directly on the installed Gforth 1.0.2 (`arm64`) runtime on Apple M3 Max via [`probes/probe-gforth-concurrency.fs`](../../probes/probe-gforth-concurrency.fs) and inspection of installed `/Users/<user>/local/gforth-1.0.2/share/gforth/1.0.2/{tasker.fs,unix/pthread.fs}` (GPL-licensed runtime inspected, not copied or modified):

| Mechanism | Locally Verified Behavior |
|---|---|
| `tasker.fs` | Cooperative single-OS-thread multitasker (`pause` switches stacks inside one thread). **Does not provide parallel CPU execution.** Not used. |
| `unix/pthread.fs` | True OS POSIX threads (`pthread_create` via `gforth_thread`). Each task allocates independent data, return, floating-point, and locals stacks plus a thread-local `User` area (`gforth_UP = t`) via `gforth_create_thread` (`gforth_stacks`), while sharing the Forth dictionary and `allocate` heap. |
| Simultaneous multi-core execution | Verified in Probe 2: running `40,000,000` independent Forth loop iterations per thread in `gforth-fast` took `72.3 ms` (`1T`), `74.7 ms` (`2T`), `80.6 ms` (`4T`), and `81.0 ms` (`8T`) wall time — proving genuine simultaneous multi-core execution (`~7.14×` wall-clock work speedup at `8T`). |
| Hardware atomics & barriers | Built-in Gforth core words `atomic!@ ( new addr -- old )`, `atomic+!@ ( delta addr -- old )`, `atomic?!@ ( new expected addr -- old )`, and `barrier ( -- )`. Verified in Probe 1: 8 concurrent threads × `100,000` `atomic+!@` = exact `800,000`. |
| Blocking synchronization | `unix/pthread.fs` exposes `pthread_mutex_init/lock/unlock/destroy` (`mutex`, `lock`, `unlock`), `pthread_cond_init/signal/broadcast/wait/timedwait/destroy` (`cond`), and `sched_yield`. |
| Concurrent `libcc` native calls | Verified in Probe 3 and stress tests: once a `libcc` `c-function` word is resolved on the main thread, concurrent calls from up to `16` Gforth pthreads into `libforth_gemv_q4q8.dylib` execute lock-free on disjoint memory slices with exact numerical outputs. |
| macOS scheduling / QoS | `unix/pthread.fs`'s `stick-to-core` is a no-op on macOS (`EINVAL`, no `pthread_setaffinity_np`). Independent C probe comparing default QoS vs `pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0)` on 256 MiB reads showed `<1%` difference (`125.3` vs `124.4 GB/s`). QoS is a scheduling hint, **not** guaranteed core affinity. |

### Two Real Gforth 1.0.2 Concurrency Hazards Discovered and Mitigated

1. **`unix/pthread.fs` `join` use-after-free**: In `gforth_thread(t)`, `pthread_cleanup_pop(1)` calls `gforth_free_stacks(t)` (freeing the `user_area` containing `pthread-id`) before `pthread_exit`. Calling Gforth's `join ( task -- )` after a worker has exited dereferences freed memory (`Invalid memory address`). **Mitigation in pure Forth**: each worker sets `1 pthread-joinwait !` and copies its `pthread-id @` into a main-memory table (`w-pthreads`) before signaling ready; `pool-destroy` calls `pthread_join` directly on `w-pthreads[tid]` without touching the `task` struct.
2. **`libcc` lazy first-call resolution race**: Gforth lazily resolves `libcc` `c-function` symbols on first invocation, mutating shared word state. Concurrent first invocation across worker threads caused hangs in our 200-dispatch stress test. **Mitigation in pure Forth**: `prewarm-gemv-xt` invokes every kernel once on the main thread with safe no-op `M = 0` at load time and inside `pool-set-kernel`.

## 2. FORTHBrain Parallel Execution Model (`src/parallel-gemv-q4_0-q8_0.fs`)

- **Zero C worker-pool code**: Worker creation, persistent loop, synchronization protocol, row partitioning, kernel selection, and shutdown are implemented entirely in Forth using Gforth's built-in `unix/pthread.fs` and atomic primitives.
- **Worker topology & lifetime**:
  - `T pool-init` spawns `T - 1` persistent Gforth pthreads (worker IDs `1 .. T-1`); the calling main thread acts as worker `0`.
  - When `T = 1`, zero worker threads are created and `pool-gemv` calls the selected kernel directly on the main thread.
  - Workers persist across repeated `pool-gemv` calls (with varying `M`, `K`, buffers, kernels, and partitioners) until `pool-destroy` sets `pool-stop = 1`, broadcasts `pool-go`, and `pthread_join`s all `T - 1` workers.
- **Data ownership & memory layout**:
  - Conventional row-major `Q4_0` weight matrix `W` (`M × (K/32) × 18 B`, read-only) and shared `Q8_0` activation `x` (`(K/32) × 34 B`, read-only) are shared by pointer with zero copying.
  - Output vector `y` (`M × 4 B`, FP32) is partitioned into disjoint contiguous row slices `[r0, r0 + cnt)` per worker. Caller retains ownership of all buffers; `y` must not alias `W` or `x`.
- **Static row partitioning (pluggable via `Defer pool-partitioner`)**:
  - `partition-align4` (default): aligns internal worker boundaries to multiples of `4` rows when `M >= 4 * T` (avoiding 1-row tails on interior chunks for `fused4`), with the final worker absorbing `M mod 4`. Falls back to `partition-uniform` when `M < 4 * T`.
  - `partition-uniform`: distributes `ceil(M/T)` rows to the first `M mod T` workers and `floor(M/T)` rows to the rest. When `M < T`, workers `M .. T-1` receive `cnt = 0` (empty assignment).
- **Synchronization protocol (blocking vs. bounded hybrid spin-then-block)**:
  - **Blocking (`0 pool-set-spin`)**: main thread locks `pool-mtx`, increments `pool-epoch`, broadcasts `pool-go`, unlocks, executes slice `0`, then waits on `pool-fin` until `pool-done == T - 1`. Zero busy-waiting CPU usage when idle; ~`4.2–48.1 µs` empty-task latency (`T = 2..16`).
  - **Bounded hybrid (`5000 pool-set-spin`)**: workers spin for at most `5000` Forth loop iterations (~`20–30 µs`) checking `pool-epoch` / `pool-stop`, then fall back to `pthread_cond_wait` using a Dekker protocol (`pool-sleeping` + `barrier`) guaranteeing zero lost wakeups and 0% idle CPU after the bounded window. Completion uses the symmetric Dekker protocol (`pool-main-sleep` + `pool-done`). Avoids indefinite busy waiting while achieving `164 ns` (`2T`) to `1.99 µs` (`12T`) steady-state dispatch latency.
- **Thread safety, reentrancy, and limitations**:
  - **Single outstanding operation per pool**: enforced explicitly via atomic CAS (`1 0 pool-busy atomic?!@`), throwing an exception on concurrent reentrant submission.
  - **Dictionary / heap discipline**: workers must never compile words, touch `here`/`pad`, allocate dictionary memory, or invoke un-prewarmed `libcc` words during parallel execution.
  - **Foreign threads**: no foreign C threads enter the Gforth engine; all threads running Forth words are created by Gforth's own `execute-task`.
  - **Static imbalance**: if OS scheduling preempts one worker (or places a thread on an E-core at `T = 12..16`), static row partitioning waits for the straggler rather than work-stealing.
