# R003.A resumable checkpoint

- Starting commit / verified `v0.1.0-alpha.2`: `c6605c794962a5511eb15900fdac25a21bc7bc16`.
- Branch / worktree: `research/metal-r003`, `~/dev/.worktrees/FORTHBrain/r003/`.
- Actual implementation model: Kimi Pro Latest (`openrouter`, model ID supplied by harness as `~moonshotai/kimi-pro-latest`). No subagents or advisors.
- Milestone 1 commit: `8c01d4c` (device discovery through first vector addition).
- Milestone 2 commit: `a899896` (four operations, focused tests, phase measurements).
- Milestone 3 commit: `1563e56` (real/synthetic Q8_0 projection and CPU comparisons).
- Completed: minimal Objective-C Metal ABI, explicit Forth handles, runtime MSL compilation/pipelines, shared buffers, Forth-selected dispatch/wait/readback; four operations (vector add, parallel-reduction dot, dense GEMV, dense batched GEMM); independent binary64-accumulating Forth CPU references; nine focused tests; deterministic repetitions, canaries, explicit live-buffer cleanup checks; raw CPU/GPU phase measurements.
- Current demo: `make -C experiments/r003a-first-metal-computation metal-demo`.
- Current focused test: `make -C experiments/r003a-first-metal-computation test`.
- Current measurement command: `make -C experiments/r003a-first-metal-computation measure REPEATS=7`.
- Milestone 3 completed: direct Q8_0 GPU projection; real 0.8B `blk.0.ffn_gate.weight` at B=1/2/4/8; synthetic 27B `6144x5120` shape at B=1/4; portable binary64 and existing single-thread native CPU comparisons; runtime binary64-rejection and error-contract probes; tracked benchmark PIDs and raw evidence.
- Neural demo: `make -C experiments/r003a-first-metal-computation neural-demo` (optional `MODEL=/path/to.gguf NEURAL_REPEATS=3`).
- Neural measurement: `make -C experiments/r003a-first-metal-computation neural-measure NEURAL_REPEATS=3`.
- Milestone 4 completed in the final working tree: dependency-free measured HTML/JSON, concise `REPORT.md`, `neural-stress` for real GPU observation, consolidated tests, and 2,888-file historical archive verification. Final M4 commit hash is reported by `git rev-parse HEAD` and in the assignment completion report.
- Remaining: none for R003.A. Recommended R003.B is documented but not started.
- Final verification: `make -C experiments/r003a-first-metal-computation test`; `make -C experiments/r003a-first-metal-computation verify-archives`.
- Numerical boundary: current MSL kernels are experimental binary32 and are not connected to production operations. MSL has no binary64 scalar type; strict production CPU contracts are unchanged.

## Preserved failed attempts

1. `xcrun metal --version` reported that the optional Metal Toolchain is not installed. Runtime `newLibraryWithSource` works, so no toolchain installation is needed.
2. The first Objective-C build rejected a `void *` to `CFTypeRef` `__bridge` cast and the Apple clang frontend then crashed. Releasing via `__bridge_transfer id` fixed the ownership operation.
3. An `@rpath` install name prevented Gforth's generated libcc wrapper from locating the experiment dylib. The isolated build now uses its absolute worktree-local install path and `XDG_CACHE_HOME=build/tmp/r003/cache`.
4. Interpretation-mode `[']`/locals and an exception-looping probe caused a failed run; the owned PID was verified and terminated. The controlled device-only probe succeeded, and moving the catch/local logic into a definition fixed the full probe.
5. The first full suite rejected dense GEMV (two NaNs and large differences at M=3,K=33). The portable CPU reference had reversed row/inner indices; correcting the reference produced nine passes without relaxing the numerical gates.
6. Treating `MTLDevice.currentAllocatedSize` as a live-buffer count falsely failed large cases because Metal retains allocator pages. Explicit bridge live-buffer ownership counts now gate cleanup; allocated-byte growth remains recorded as allocator-pool behavior, not called a leak or zero-cost storage.
7. The first tracked neural launch failed before Gforth because `bench-pids.py` needs `runpy`/importlib loading; fixed without starting a model. The next launch used the repository fallback and could not find `build/models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf`; owner-local `~/dev/localGGUF` autodetection plus `MODEL=` override fixed it.
