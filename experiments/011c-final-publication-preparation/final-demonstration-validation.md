# FORTHBrain 011C — Final Technical & Demonstration Validation (In `FORTHBrain-public`)

**Repository Tested:** `~/dev/FORTHBrain-public` (clean checkout post-sanitization; temporary `build/` removed after validation)  
**Host Snapshot Prior to Tests:** Apple M3 Max (`16` cores), `vm.swapusage: total = 1024.00M, used = 18.38M, free = 1005.62M`; pre-existing owner `llama-server` left untouched; `0` 27B runs executed.  
**Model Used for Bounded Tests:** `SmolLM2-135M-Instruct-Q4_0.gguf` (via `FORTHBRAIN_MODELS_DIR` without duplicating weights into `~/dev/FORTHBrain-public`)  
**Regression Baseline Reference:** `011A` broad regression suite passed `375/375` (`9216312e3473c6376f7e85d7cde9bd4141e1b5fa`); no production neural kernel code changed in `011B` or `011C`.

---

## 1. Executed Bounded Verification Results

| Check | Command / Scope | Observed Result |
|---|---|---|
| **Portability & config unit tests** | `python3 -m unittest tests.test_config_portability_011a` | **PASS** (`0` non-anonymized developer paths outside `experiments/`, env overrides verified) |
| **Portable SmolLM2 CLI (Demo A)** | `FORTHBRAIN_CONFIG=portable gforth-fast cli.fs` (`/load smollm2`, `temp=0`, `max-tokens=12`) | **PASS** — `backend: PORTABLE / CPU`, `Hello. I'm a helpful AI assistant named SmolLM`, `prefill_rate=4.22/s`, `decode_rate=3.49/s`, `/quit unloaded` |
| **Native ARM64 build** | `sh bench/build-engine.sh` | **PASS** — compiled `16` standalone `libforth*.dylib` libraries via system `clang` (`0` `llama.cpp`/GGML dependencies) |
| **Native SmolLM2 CLI (Demo A)** | `gforth-fast cli.fs` (`/load smollm2`, `temp=0`, `max-tokens=16`) | **PASS** — `backend: NATIVE / NEON`, `Hello. I'm a helpful AI assistant named SmolLM. I'm here`, `prefill_rate=291.66/s`, `decode_rate=240.97/s`, `/quit unloaded` |
| **Standalone HTTP/SSE server (Demo B)** | `./tools/server/run-server.sh --model smollm2 --port 18634 --context 512 --max-tokens 24 --temperature 0 --log-stats` | **PASS** — `/health` `status=ok`, `/v1/models` (`1` model), Turn 1 SSE streamed `data: [DONE]`, Turn 2 `"The sky is blue."` with `x_fb.reused_tokens=48`, `cached_tokens=48`, `x_fb.replayed=false`; clean `SIGINT` shutdown |
| **Live activation intervention (Demo C)** | `gforth-fast examples/activation-research-demo.fs` | **PASS** — `obs_preserves_logits_bytes_differ=0`, `restored_bytes_differ=0`, `ACT_DEMO_PASS` |
| **Subprocess PID cleanup** | `tools/bench-pids.py` (`build/tmp/011c/pids/`) | **PASS** — `live_owned_pids = 0` |
| **Working tree cleanup** | Removed temporary `build/` from `~/dev/FORTHBrain-public` | **PASS** — clean working tree |
