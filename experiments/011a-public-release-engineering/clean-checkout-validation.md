# FORTHBrain 011A — Isolated Clean-Checkout Validation (§20)

**Isolated worktree tested:** `/Users/<user>/dev/.worktrees/FORTHBrain/011a-clean` (created with `git worktree add --detach`, tested at `df1b68f80e9a6547e1b242983fbea6d2a10b250a`, and retired cleanly via `git worktree remove`).  
**Isolated Gforth runtime:** `build/tmp/011a/gforth-iso/bin/gforth-fast` (`gforth 1.0.2 arm64`, built from upstream `gforth-1.0.2.tar.xz` with GCC 16) configured via `FORTHBRAIN_GFORTH`.  
**Configured external resources:** `FORTHBRAIN_SMOLLM2` pointing at the existing validated local `SmolLM2-135M-Instruct-Q4_0.gguf` (`91,893,088` B) to avoid redundant weight downloads, `FORTHBRAIN_MODELS_DIR=/tmp/fb-nonexistent-models`, and worktree-local `XDG_CACHE_HOME` inside the isolated checkout (`prebuilt_dylibs=0` at start).

## Workflow Matrix (`logs/clean-checkout-validation.log`)

| Step | Workflow | Command / Env Summary | Outcome |
|---:|---|---|---|
| 0 | Pre-check | Verified `build/` had `0` `.dylib` libraries (`prebuilt_dylibs=0`) | PASS |
| 1 | Gforth 1.0.2 verification | `$FORTHBRAIN_GFORTH --version` -> `gforth 1.0.2 arm64` | PASS (`rc=0`) |
| 2 | Portable CLI startup & inference without native build | `gforth-fast cli.fs` (`/load smollm2`, `/temperature 0`, `/max-tokens 8`, `Hello`, `/quit`) | PASS (`backend: PORTABLE / CPU`, `"Hello."`, `rc=0`) |
| 3 | Portable standalone server without native build | `./tools/server/run-server.sh --model smollm2 --backend portable --port 18634 --context 256 --max-tokens 8` -> `/health` `"ready":true`, `SIGTERM` | PASS (`backend: portable`, `rc=0`) |
| 4 | Engine-only native build (no GGML/llama.cpp) | `sh bench/build-engine.sh` | PASS (`built_dylibs=16`, `rc=0`) |
| 5 | Native interactive CLI inference | `FORTHBRAIN_LIBDIR="$WT/build" gforth-fast cli.fs` | PASS (`backend: NATIVE / NEON`, `rc=0`) |
| 6 | Native standalone server, SSE streaming & prefix reuse | `./tools/server/run-server.sh --model smollm2 --port 18634 ...` -> Turn 1 SSE (`"Hello."`) -> Turn 2 JSON (`reused_tokens: 48`, `replayed: false`, `"The sky is blue."`) | PASS (`rc=0`) |
| 7 | Activation research demonstration | `$FORTHBRAIN_GFORTH examples/activation-research-demo.fs` | PASS (`ACT_DEMO_PASS`, `rc=0`) |
| 8 | Portable & config smoke tests | `python3 -m unittest -v tests.test_portable_startup_011a tests.test_config_portability_011a` | PASS (`Ran 9 tests in 54.502s`, `OK`) |
| 9 | Worktree retirement | `git worktree remove /Users/<user>/dev/.worktrees/FORTHBrain/011a-clean` | Cleanly retired |

## Important Documentation Defect Caught by Clean Checkout

During initial clean-checkout testing, `docs/demonstrations.md`, `docs/models.md`, and `README.md` referenced a non-existent `./cli.sh` wrapper script and CLI flags (`--load`, `--gemm`, `--elem`) that belong to `tools/server/run-server.sh` rather than interactive `cli.fs`. All three documents were corrected to document `gforth-fast cli.fs` and interactive `/load` / `/gemm r002` / `/elem native` commands before re-running and passing all clean-checkout steps.
