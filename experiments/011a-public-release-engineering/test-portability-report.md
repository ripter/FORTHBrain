# FORTHBrain 011A — Test & Repository Path Portability Report (RB-3, RB-4)

**Starting commit:** `d9cd09ced3673a169201a8690c039670cc334ba2`  
**Milestone 1 commit:** `040351445cda3c6f7bb1b66601b0a10531b45a2e`  
**Status:** **RESOLVED** (both RB-3 path portability and RB-4 activation research demo repair)

## 1. Summary of Changes

Replaced all developer-specific `/Users/<user>/` paths outside historical `experiments/` archives across 71 modified files and 3 newly added test/helper files:

- **Python test configuration (`tests/fb_config.py`):**
  - Resolves `FORTHBRAIN_GFORTH`, `GFORTH_FAST`, `GFORTH`, `FORTHBRAIN_MODELS_DIR`, `FORTHBRAIN_SMOLLM2`, `FORTHBRAIN_QWEN35_08B`, `FORTHBRAIN_QWEN38_27B`, `FORTHBRAIN_LIBDIR`, `FORTHBRAIN_LLAMA_BIN`, and `XDG_CACHE_HOME`.
  - Reads optional untracked local developer overrides from `.forthbrain.local.json` (added to `.gitignore`).
  - Checks `FORTHBRAIN_MODELS_DIR/<file>` first, then falls back to `build/models/<file>` when present, so setting `FORTHBRAIN_MODELS_DIR` to an external Qwen download directory preserves repo-local `build/models/SmolLM2-135M-Instruct-Q4_0.gguf`.
  - Raises `unittest.SkipTest` with explicit diagnostic messages (`configure via FORTHBRAIN_* or FORTHBRAIN_MODELS_DIR; see docs/models.md`) when optional large models or optional reference `llama.cpp` libraries are absent.
  - Provides `apply_model_env(env)` so Python test harnesses launching CLI/server/Forth subprocesses forward configured model locations.

- **Forth test path resolution (`tests/test-paths.fs`):**
  - Exposes `fb-test-smollm2$`, `fb-test-qwen08b$`, and `fb-test-qwen27b$` with separate 512-byte static buffers and matching `FORTHBRAIN_*` -> `FORTHBRAIN_MODELS_DIR` (if file exists) -> `build/models/` fallback resolution.
  - Updated 30 `tests/*.fs` programs and 33 `tests/test_*.py` / `tests/qwen35_generation_ref.py` files to use `fb_config` and `test-paths.fs`.

- **Runtime tools, examples, and active docs:**
  - Updated `tools/cli/cli.fs` (`cli-resolve-dir-model`) and `tools/server/api.fs` (`api-resolve-dir-model`) so named model shortcuts (`/load smollm2`, `--model qwen35-0.8b`, `--model qwen38-27b`, etc.) resolve via `FORTHBRAIN_*`, `FORTHBRAIN_MODELS_DIR` (when present), and `build/models/`.
  - Updated `examples/embed-qwen-009g3.fs`, `chat/templates/README.md`, and `docs/development-workspace.md`.
  - Repaired `examples/activation-research-demo.fs` (RB-4): eliminated the double-inclusion of `src/act-probe.fs` / `src/model-forward.fs` prior to `fb-open` (which had bound demo words to a stale `m-ready` variable), parameterized model discovery cleanly, updated prompt/pass structure, and preserved the Experiment 008B/008D errata qualification (unconditional output-label bias across prompts, not a validated semantic sentiment neuron).

## 2. Verification Results

### 2.1 Zero Developer Paths Outside `experiments/`

`git grep -n "/Users/<user>" -- ':!experiments/'` returned **0 matches** (`tests.test_config_portability_011a.test_01_no_developer_paths_outside_experiments`: `OK`).

### 2.2 Explicit Skip Behavior With Missing Optional Models

Command:
```sh
FORTHBRAIN_MODELS_DIR=/tmp/fb-nonexistent-models python3 -m unittest -v tests.test_config_portability_011a tests.test_009i5c_batched_gemm
```
Observed output (`logs/test-portability-skip.log`):
- `Ran 7 tests in 0.165s` — `OK (skipped=3)`
- 4 model-free / contract tests passed (`test_01..test_03` of `test_config_portability_011a`, `test_01_contract_numerical_and_worker_partitions` of `test_009i5c_batched_gemm`).
- 3 Qwen3.5-0.8B tests skipped cleanly with `optional resource not found: /tmp/fb-nonexistent-models/Qwen3.5-0.8B-UD-Q8_K_XL.gguf (configure via FORTHBRAIN_QWEN35_08B or FORTHBRAIN_MODELS_DIR; see docs/models.md)`.

### 2.3 Configured Portability & Model-Loading Verification

Command:
```sh
FORTHBRAIN_MODELS_DIR=/Users/<user>/dev/localGGUF python3 -m unittest -v tests.test_config_portability_011a tests.test_009i5c_batched_gemm tests.test_009i6_native_elementwise tests.test_cli_loading_010a tests.test_model_load_010a
```
Observed output (`logs/test-portability-configured.log`):
- `Ran 22 tests in 38.592s` — `OK` (0 failed, 0 errored, 0 skipped).

### 2.4 Repaired Activation Research Demo Verification (RB-4)

Command:
```sh
python3 -m unittest -v tests.test_activation_demo_011a
```
Observed output (`logs/activation-demo-011a.log`):
- `test_01_activation_demo_portable` (`FORTHBRAIN_CONFIG=portable`): `OK`
- `test_02_activation_demo_native_when_built` (native ARM64 build): `OK`
- `Ran 2 tests in 93.552s` — `OK`.
