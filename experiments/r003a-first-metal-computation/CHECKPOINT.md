# R003.A resumable checkpoint

- Starting commit / verified `v0.1.0-alpha.2`: `c6605c794962a5511eb15900fdac25a21bc7bc16`.
- Branch / worktree: `research/metal-r003`, `~/dev/.worktrees/FORTHBrain/r003/`.
- Actual implementation model: Kimi Pro Latest (`openrouter`, model ID supplied by harness as `~moonshotai/kimi-pro-latest`). No subagents or advisors.
- Completed: minimal Objective-C Metal ABI, Forth bindings, actual MTLDevice capability query, shared buffer allocation/release, runtime MSL compilation, pipeline creation, Forth-selected dispatch, wait and result retrieval; 8-element vector addition runs correctly.
- Current demo: `make -C experiments/r003a-first-metal-computation metal-demo`.
- Remaining: full CPU/GPU correctness suite, dot/GEMV/batched GEMM, warm timing archive, neural projection with real tensors, configurable owner demo, optional measured HTML, concise final report.
- Numerical boundary: current MSL kernels are experimental binary32 and are not connected to production operations. MSL has no binary64 scalar type; strict production CPU contracts are unchanged.

## Preserved failed attempts

1. `xcrun metal --version` reported that the optional Metal Toolchain is not installed. Runtime `newLibraryWithSource` works, so no toolchain installation is needed.
2. The first Objective-C build rejected a `void *` to `CFTypeRef` `__bridge` cast and the Apple clang frontend then crashed. Releasing via `__bridge_transfer id` fixed the ownership operation.
3. An `@rpath` install name prevented Gforth's generated libcc wrapper from locating the experiment dylib. The isolated build now uses its absolute worktree-local install path and `XDG_CACHE_HOME=build/tmp/r003/cache`.
4. Interpretation-mode `[']`/locals and an exception-looping probe caused a failed run; the owned PID was verified and terminated. The controlled device-only probe succeeded, and moving the catch/local logic into a definition fixed the full probe.
