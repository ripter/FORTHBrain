# Experiment 005 — Investigation Log

Chronological record of local model discovery, parser catches, malformed-input hardening, and real-tensor findings.

## 1. Local Model Audit & Real `Q4_0` Model Acquisition
- Inspected all `24` pre-existing local `.gguf` files in `~/dev/localGGUF/`, `<local-model-dir>/`, and `~/dev/llama.cpp/` (read-only header inspection, never modifying or loading into an inference server).
- Finding: every local model (`18 GiB`–`71.5 GiB`, including Qwen3.6/3.8, local-sample-q6k-model, local-sample-model-d, local-sample-model-a, local-sample-model-b, local-sample-model-c) used `q6_K`, `q8_0`, `bf16`, `f16`, `f32`, `q5_K`, or `q4_K` — **zero** contained `q4_0` (`type = 2`) tensors.
- Per Section 6, asked the user before downloading a model. With user approval, downloaded Apache-2.0 `SmolLM2-135M-Instruct-Q4_0.gguf` (`91,893,088` bytes, `272` tensors including `207` 2D `q4_0` matrices) into ignored `build/models/` (SHA256 `bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03`).

## 2. Pure-Forth `mmap` via Installed Gforth `unix/mmap.fs`
- Verified Gforth 1.0.2 already ships `unix/mmap.fs` (`mmap`, `munmap`, `PROT_READ`, `MAP_PRIVATE`, `MAP_FAILED`) and `unix/libc.fs` (`fileno`), and verified ARM64 Gforth supports unaligned `w@`, `l@`, `@`, `sf@`, and `df@` cleanly.
- Result: **zero custom C interoperability code** was required for GGUF loading or memory mapping.

## 3. Real Exception-Propagation Bug Caught by Malformed-Input Suite
- **Failure**: On the first run of `test_02_malformed_fixtures_isolated_processes`, `truncated_header_12B` printed `UNEXPECTED_ACCEPT`.
- **Root cause**: `gguf-parse-mapped` in `src/gguf.fs` wrote `['] gguf-parse-header catch if gguf-free-tables throw then`. Because `if` consumed the non-zero exception code from `catch`, `throw` consumed `0` from beneath it (a no-op!), swallowing the parse failure!
- **Fix**: Changed to `catch ?dup if gguf-free-tables throw then`. Re-ran all `25` malformed fixtures in isolated processes; every single malformed case failed cleanly with a Forth exception, `brain-open? = 0`, and zero signal crashes (`SIGSEGV`/`SIGBUS`).

## 4. Test Fixture Padding Observation (`tensor_extends_beyond_eof`)
- Initial `tensor_extends_beyond_eof` sliced only `4` bytes off a `32`-byte-padded `18`-byte `Q4_0` tensor, leaving `28 >= 18` bytes (so the tensor still fit inside the file). Slicing `16` bytes (`16 < 18`) properly triggered the EOF bounds check.

## 5. Minor Cleanup (`real_tensor_report` class attribute & `trec` local warning)
- Fixed `self.real_tensor_report` -> `self.__class__.real_tensor_report` in `tests/test_gguf_loader.py` so `tearDownClass` writes `real-tensor-results.json`.
- Renamed local `{ rec }` / `{ trec }` to `{ te }` in `src/gguf.fs` to eliminate a Gforth redefinition warning.

## 6. Real-Model Mapped vs. Copied Weight Performance
- Measured `blk.0.ffn_gate.weight` (`1536×576`, `497.7 KiB`, `file_off = 32,422,240`) and `blk.0.attn_q.weight` (`576×576`, `186.6 KiB`, `file_off = 33,668,704`) directly from `mmap` vs a 64-byte-aligned heap copy:
  - `1T`: `16.39 µs` mapped vs `16.34 µs` copied (`0.3%` difference — no mapped-alignment penalty).
  - `4T`: `4.67 µs` mapped vs `4.60 µs` copied (`3.51×` speedup).
  - Against pinned GGML persistent threadpool on the exact same real weights: Forth `fused4` ran **`1.45×–1.54×` faster at `1T`** (`16.39 vs 23.75 µs`; `6.15 vs 9.49 µs`) and **`1.60×–1.73×` faster at `4T`** (`4.67 vs 7.49 µs`; `1.92 vs 3.32 µs`).
