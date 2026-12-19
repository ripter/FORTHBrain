# R003.A resumable checkpoint

- Starting commit / verified `v0.1.0-alpha.2`: `c6605c794962a5511eb15900fdac25a21bc7bc16`.
- Branch / worktree: `research/metal-r003`, `~/dev/.worktrees/FORTHBrain/r003/`.
- Actual implementation model: Kimi Pro Latest (`openrouter`, model ID supplied by harness as `~moonshotai/kimi-pro-latest`). No subagents or advisors.
- Milestone 1 commit: `8c01d4c` (device discovery through first vector addition).
- Completed: minimal Objective-C Metal ABI, explicit Forth handles, runtime MSL compilation/pipelines, shared buffers, Forth-selected dispatch/wait/readback; four operations (vector add, parallel-reduction dot, dense GEMV, dense batched GEMM); independent binary64-accumulating Forth CPU references; nine focused tests; deterministic repetitions, canaries, explicit live-buffer cleanup checks; raw CPU/GPU phase measurements.
- Current demo: `make -C experiments/r003a-first-metal-computation metal-demo`.
- Current focused test: `make -C experiments/r003a-first-metal-computation test`.
- Current measurement command: `make -C experiments/r003a-first-metal-computation measure REPEATS=7`.
- Remaining: neural projection with real tensors, larger-model dimensions/batch sweep, measured HTML, concise final report.
- Numerical boundary: current MSL kernels are experimental binary32 and are not connected to production operations. MSL has no binary64 scalar type; strict production CPU contracts are unchanged.

## Preserved failed attempts

1. `xcrun metal --version` reported that the optional Metal Toolchain is not installed. Runtime `newLibraryWithSource` works, so no toolchain installation is needed.
2. The first Objective-C build rejected a `void *` to `CFTypeRef` `__bridge` cast and the Apple clang frontend then crashed. Releasing via `__bridge_transfer id` fixed the ownership operation.
3. An `@rpath` install name prevented Gforth's generated libcc wrapper from locating the experiment dylib. The isolated build now uses its absolute worktree-local install path and `XDG_CACHE_HOME=build/tmp/r003/cache`.
4. Interpretation-mode `[']`/locals and an exception-looping probe caused a failed run; the owned PID was verified and terminated. The controlled device-only probe succeeded, and moving the catch/local logic into a definition fixed the full probe.
5. The first full suite rejected dense GEMV (two NaNs and large differences at M=3,K=33). The portable CPU reference had reversed row/inner indices; correcting the reference produced nine passes without relaxing the numerical gates.
6. Treating `MTLDevice.currentAllocatedSize` as a live-buffer count falsely failed large cases because Metal retains allocator pages. Explicit bridge live-buffer ownership counts now gate cleanup; allocated-byte growth remains recorded as allocator-pool behavior, not called a leak or zero-cost storage.
