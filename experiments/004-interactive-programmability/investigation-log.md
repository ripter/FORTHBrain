# Experiment 004 — Investigation Log

Chronological record of probes, implementation details, minor catches, and measurements during Experiment 004.

## 1. Gforth 1.0.2 Late-Bound vs. Early-Bound Semantics Verification
- Executed standalone probe on `gforth-fast 1.0.2`:
  - Confirmed ordinary colon redefinition (`: early-word ... ;`) is **early-bound** — previously compiled callers continue invoking the old definition (`early-caller(5) = 6`, not `1004`).
  - Confirmed Standard Forth 2012 `Defer`, `is`, `action-of`, `defer@`, `defer!`, `execute`, and `>name name>string` work natively and allow a pre-compiled caller to dispatch dynamically to definitions compiled afterward (`compiled-caller(5) = 15 -> 105 -> 1005`).

## 2. Avoiding Spurious `M = 0` Wrapper Invocations During `matvec-use`
- **Design observation**: In Experiment 003A, `pool-set-kernel` calls `prewarm-gemv-xt` (`0 0 0 0 32 xt execute`) to resolve lazy `libcc` symbols on the main thread. Calling `prewarm-gemv-xt` inside `matvec-use` would trigger a spurious `M = 0` execution on user-defined instrumentation wrappers (incrementing `count-calls` or `stat-calls` by 1 during installation!).
- **Resolution**: Keep `prewarm-gemv-xt` at load time for all built-in `libcc` bindings and inside `pool-set-kernel` / `matvec-parallel-kernel` (which bind worker-thread kernels), while `matvec-use` binds outer/serial/wrapper XTs without invoking them prematurely.

## 3. Minor Syntax Catches Caught Immediately on First Run
- `examples/repl-demo.fs` initially used `include src/...` instead of `require ../src/...` (relative to `examples/`). Fixed immediately.
- `src/interactive-wrappers.fs` initially wrote `1e308e` (extra trailing `e`) instead of `1e308` in `fnonfinite?`. Fixed immediately.
- Initial `bench/run-interactive-gemv.py` placed `{samples} 0 do ... loop` at top-level outside a colon definition (compile-only in Gforth, yielding 1 sample/config instead of 15). Caught immediately from the printed row count (`rows=4` vs expected `60`), wrapped inside `: do-bench ... ; do-bench`, and re-ran cleanly for all `705` samples (`15` samples/config across all `47` configurations).

## 4. Measured Overhead of Late-Bound Dispatch & Wrappers
- **Isolated empty-op dispatch (`1,000,000` calls/sample × `15` samples)**:
  - `direct-noop`: `2.117 ns` (IQR `0.030 ns`)
  - `defer-noop` (`matvec-q4-q8`): `2.624 ns` (IQR `0.060 ns`, **`+0.51 ns`** over direct)
  - `defer-wrap-count-noop`: `3.055 ns` (IQR `0.077 ns`, **`+0.94 ns`** over direct)
- **Steady-state GEMV impact (instrumentation disabled)**:
  - `1×32`: `3.99 ns` vs `3.47 ns` (`+0.52 ns`, matching the isolated empty-op delta!)
  - `64×512`: `605.0 ns` vs `599.7 ns` (`+0.9%`, within IQR `17.7 ns`)
  - `4096×4096` (`1T`): `313.2 µs` vs `313.3 µs` (`0.9997×`, statistically indistinguishable)
  - `131072×4096` (`1T`): `10.62 ms` vs `10.66 ms` (`0.9966×`, statistically indistinguishable)
  - Parallel `4096×4096` (`8T`): `48.9 µs` vs `48.4 µs` (`1.010×`, within IQR `4–6 µs`)
  - Parallel `131072×4096` (`8T`): `2.554 ms` vs `2.528 ms` (`1.010×`, within IQR `28–79 µs`)
- **Enabled composed wrapper (`wrap-stats` + `wrap-check-finite`)**:
  - Adds `~2.7 ns` per output row `M` (scanning `M` FP32 outputs for `NaN`/`±Inf` in ordinary Forth + two `utime` calls): `+4.1%` at `4096×4096`, `+3.1%` at `14336×4096`, `+3.4%` at `131072×4096`. Disabling via `matvec-restore` immediately eliminates the scan cost (`+0.5 ns` residual).
