# 011D — Clean-Checkout Validation

**Purpose:** Independently verify that the **actual sanitized candidate** runs from a clean,
isolated checkout with no inherited native libraries or build artifacts.

**Method:** `git clone --no-hardlinks` of `~/dev/FORTHBrain-public` into
`build/tmp/011d/clean-checkout` (independent object store, verified no alternates), at the exact
reviewed commit `b1125bee8b68767a780e06926e232ba93b22080f`. Pre-check confirmed `0` `.dylib` files,
no `build/` directory, and no `.forthbrain.local.json`.

**Scope control:** SmolLM2-135M only (91,893,088 bytes; SHA-256 recomputed as
`bcc3af28…0c04b03`, matching the documented digest). The 27B model was **not** loaded. An
owner-operated local inference service was running throughout and was never touched.

**Environment:** Gforth 1.0.2 (`arm64`), `FORTHBRAIN_MODELS_DIR` pointed at a deliberately
non-existent directory (to prove path portability), checkout-local `XDG_CACHE_HOME`,
`OPENBLAS_NUM_THREADS=1`.

---

## 1. Results

| # | Step | Command summary | Result |
|---:|---|---|---|
| 1 | Gforth runtime | `gforth-fast --version` | PASS (`gforth 1.0.2 arm64`) |
| 2 | Portable CLI startup + inference | `/load smollm2`, `/temperature 0`, `/max-tokens 8`, `Hello` | PASS (`backend: PORTABLE / CPU`, `rc=0`) |
| 3 | Portable standalone server | `run-server.sh --model smollm2 --backend portable --port … --context 256` | PASS (`/health` → `"execution":"portable"`, `ready:true`; clean `SIGTERM` shutdown) |
| 4 | Native engine-only build | `sh bench/build-engine.sh` | PASS (`built_dylibs=16`, `rc=0`) |
| 5 | Native CLI inference | `FORTHBRAIN_LIBDIR=<checkout>/build` | PASS (`backend: NATIVE / NEON`, `rc=0`) |
| 6a | Native server SSE streaming | `POST /v1/chat/completions` with `stream:true` | PASS (token deltas + `[DONE]`) |
| 6b | Native server exact-prefix state reuse | second turn replaying the first turn's assistant reply | PASS (`replayed:false`, `reused_tokens:38`, `exec:"native"`) |
| 7 | Repaired activation demonstration | `gforth-fast examples/activation-research-demo.fs` | PASS (`ACT_DEMO_PASS`, `restored_bytes_differ=0`) |
| 8 | Config portability tests | `python3 -m unittest tests.test_config_portability_011a` | PASS (3/3) |
| 9 | Portable-startup durability tests | `python3 -m unittest tests.test_portable_startup_011a` | PASS (6/6) |
| 10 | Activation-demo tests (portable + native) | `python3 -m unittest tests.test_activation_demo_011a` | PASS (2/2) |
| 11 | Documentation/presentation validation | `validate-release-011c.py --repo .` | PASS (272 relative links, 41 SVGs, 9 Bluesky posts, 7 HTML pages) |

All server processes started by this review were stopped by the review; `0` assignment-owned
processes remained.

---

## 2. Observations

- The portable path works with **zero** compiled libraries and **zero** GGML/`llama.cpp`
  dependency, exactly as claimed.
- The native build produces the documented 16 Forth-authored ARM64 engine libraries using only
  system `clang` and macOS system libraries.
- Path portability holds: with `FORTHBRAIN_MODELS_DIR` pointing at a non-existent directory and an
  explicit model path, startup and inference still succeed.
- **Finding P-2 (advisory, non-blocking):** `tests/test_config_portability_011a.py` now asserts the
  absence of the anonymized placeholder string rather than a real developer home path, because the
  sanitization replaced the literal inside the test. The test still passes and still guards against
  the placeholder appearing outside `experiments/`, but it no longer detects a newly introduced
  real developer path. The same applies to the equivalent assertion in the Pages workflow.
  A follow-up could replace the needle with a regex such as `/Users/[A-Za-z0-9._-]+` excluding the
  placeholder. This does not affect the release candidate's behaviour.

---

## 3. Not Performed (By Design)

- The full broad regression (`375/375` in 011A) was **not** re-run: no material finding warranted
  it, and the sanitization changed no production source file at the tip.
- No 27B model was loaded; no large-model benchmark was repeated.
- No GPU/Metal, Qwen4, or MoE work was attempted.
