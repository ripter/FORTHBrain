# FORTHBrain 010C.2 — Dynamic Context Capacity and Long-Conversation Support

**Starting Commit:** `da08d1fd6f5b9497caf06670e0d7bc3d8779b4d4`  
**Milestone 1 Commit:** `0c790c074c409a018b8514886f96c8b8a7a5a870`  
**Model Track:** Gemini 4 (authorized under `AGENTS.md`)  
**Target Models Verified:** `SmolLM2-135M`, `Qwen3.5-0.8B`, and `Qwen3.8-27B`

---

## 1. Executive Summary

This assignment eliminated the legacy `4096`-token context cap and hidden `16 KiB` text/formatting buffer limits across the FORTHBrain engine, tokenizer, HTTP server, and CLI, replacing them with a per-architecture context-capacity contract, dynamic heap buffers, and dirty-slot-only `q35-kv-reset`.

Both 8K (`> 5,095` tokens) and 16K (`> 8,269` tokens) actual long-position execution, multi-turn prefix reuse, edited-history continuation, overflow recovery, and `32768`-token stretch allocation/execution are verified on `Qwen3.5-0.8B`, alongside complete-logit bitwise equivalence (`max_abs_diff = 0.0`) across `512`–`32768`. On `Qwen3.8-27B`, the exact owner target command (`./tools/server/run-server.sh --model qwen38-27b --workers 10 --batch 8 --context 16384 --thinking off --preserve on --max-tokens 512 --log-stats`) boots `/health` cleanly (`allocated_capacity = 16384`, `2.15 GiB` engine allocation), executes bounded multi-turn reuse and streaming Continue-after-edit workflows, and matches complete `512`/`4096`/`16384` logits bit-for-bit (`max_abs_diff = 0.0`). Full broad regression passes **354/354** (`0` failed, `0` errored, `0` skipped).

---

## 2. Context Restrictions Identified & Removed

See [`context-restriction-inventory.md`](context-restriction-inventory.md) and [`dynamic-buffer-design.md`](dynamic-buffer-design.md):

1. Raised `CGEN-MAX-CONTEXT` (`src/generate-cached.fs`), server validation (`tools/server/api.fs`), and CLI validation (`tools/cli/cli.fs`) from `4096` to per-architecture `arch-max-context` bounded by `32768`.
2. Added `Defer arch-max-context` (`src/architectures.fs`): `SmolLM2-135M` remains bounded at `4096` (`SMOLLM2-MAX-CONTEXT`, preserving 007C/010A safety contracts), `Qwen3.5-0.8B` / `Qwen3.8-27B` support up to `32768` (`Q35-MAX-CONTEXT`), and the test fixture retains `16`.
3. Replaced static `16384`-byte tokenizer pre-tokenization arrays (`src/tokenizer.fs`, `src/tokenizer-qwen35.fs`) with dynamically doubling buffers (`TOK-PT-INIT-CAP = 4096`, `TOK-MAX-INPUT = 1048576` [`1 MiB`]), converted server array-content `qc-content` (`tools/server/api.fs`) to dynamic `sbuf`, removed fixed `GEN-FMT-CAP` allocation from `cgen-alloc` (`src/generate-cached.fs`), sized `fb-generate-text` (`forthbrain.fs`) to `tu + 16` cells, and made CLI ID/prompt arrays (`tools/cli/cli.fs`) dynamic (`max(cli-context-cap, 4096)`).
4. Added checked size arithmetic and metadata bounds (`cap <= q35m-context-v`) in `src/qwen35-block.fs` and `src/qwen35-model.fs`.

---

## 3. Supported Context Matrix (Allocation vs. Inference Qualification)

See [`context-capacity-contract.md`](context-capacity-contract.md), [`supported-context-matrix.md`](supported-context-matrix.md), and [`architecture-allocation-validation.json`](architecture-allocation-validation.json):

- **`SmolLM2-135M` (`llama`, GGUF metadata `8192`):** Qualified `1`–`4096` (`2048` & `4096` allocated & stepped; `4097` rejected cleanly with `"cgen: max-seq must be in [1, 4096]"` and recovery to `512`).
- **`Qwen3.5-0.8B` (`qwen35`, GGUF metadata `262144`):** Qualified `1`–`16384` (actual `5,095`–`5,147` and `8,269`–`8,291` token execution, decode, reuse, edit-Continue, overflow recovery, and short-after-long isolation) + `32768` stretch allocation, server multi-turn reuse, and capacity-independent logits (`32769` rejected & recovered).
- **`Qwen3.8-27B` (`qwen35`, GGUF metadata `262144`):** `1`–`16384` allocation, server boot, `/health`, bounded multi-turn reuse, edited-assistant streaming Continue, `--log-stats`, and `512`/`4096`/`16384` complete-logit parity verified; `32768` allocation-only + 1-step RSS probe verified; `32769` rejected & recovered. *(>4096 prompt prefill on 27B remains bounded by CPU prefill throughput ~13.3 tok/s prior to forthcoming GEMM tiling.)*

---

## 4. Long-Position Execution, Complete-Logit Equivalence & Reset Performance

- **Long Execution ([`long-context-execution-results.json`](long-context-execution-results.json)):**
  - `Qwen3.5-0.8B` @ `--context 8192`: Turn 1 (`>18 KiB` JSON-array character card, `5,095` tokens -> `"OK."`), Turn 2 streaming reuse (`reused_tokens = 5097` -> `"ZIRCON"`), Turn 3 edit+Continue streaming (`5,124` tokens, `prefix-mismatch` -> `"1, 2"`), Turn 4 rejected `>8192` overflow (`400 context_length_exceeded`) followed by preserved reuse (`reused_tokens = 5128`, `ctx = 5147/8192`), Turn 5 unrelated short query (`ctx = 25/8192` -> `"7"`), plus 5 clean `[stats]` lines.
  - `Qwen3.5-0.8B` @ `--context 16384`: Turn 1 (`8,269` prompt tokens -> `ctx = 8271/16384`) and Turn 2 incremental reuse (`reused_tokens = 8271` -> `ctx = 8291/16384`).
- **Complete-Logit Equivalence ([`numerical-equivalence-results.json`](numerical-equivalence-results.json)):**
  - **Capacity independence (`max_abs_diff = 0.0`):** `SmolLM2` (`512` vs `4096`, SHA-256 `60ebfd24...`), `Qwen3.5-0.8B` (`512`, `4096`, `8192`, `16384`, `32768`, SHA-256 `ed41254d...`), and `Qwen3.8-27B` (`512`, `4096`, `16384`, `993,280` B FP32 logits, SHA-256 `bd12aee8...`).
  - **Long-position parity (`>4096` tokens on `0.8B` @ 8K vs fresh direct engine):** `long_reuse` (`reused = 4151`), `long_edit` (`4168`, `prefix-mismatch`), `post_cancel` (`state-invalidated`), and `short_after_long` (`24` tokens after `4170` dirty slots) all match fresh FP32 logits bitwise (`max_abs_diff = 0.0`).
- **Efficient `q35-kv-reset` ([`state-reset-validation.json`](state-reset-validation.json)):**
  - Zero-dirty reset eliminates full-buffer zeroing: on `Qwen3.8-27B`, `16384` drops from `2,147,614,720 B` (`16,546 us`) to `0 B` (`656 us`, `25.2x` faster) and `32768` drops from `4,295,229,440 B` (`39,248 us`) to `0 B` (`655 us`, `59.9x` faster).
  - With `8` populated slots on 27B (`1,048,640 B`) and `64` populated slots on 0.8B (`1,573,376 B`), reset traffic and latency (`715–749 us` on 27B, `98–111 us` on 0.8B) stay constant across `4096`–`32768`.
- **Memory & RSS ([`memory-measurements.json`](memory-measurements.json)):**
  - `Qwen3.8-27B` allocated `fb_model_bytes`: `661.7 MiB` (`4096`), `1.15 GiB` (`8192`), `2.15 GiB` (`16384`), `4.15 GiB` (`32768`) alongside `29.30 GiB` mmap GGUF; initial `rss_after_alloc` stays flat at `195.9 MiB` across 4K–32K because `q35-kv-dirty = 0` avoids touching unpopulated KV pages, rising to `~27.69 GiB` after the first inference step touches weights.

---

## 5. Regression & Archive Integrity

- **Focused regression ([`focused-regression-results.json`](focused-regression-results.json)):** **39/39 passed** (`5/5` in `test_dynamic_context_010c2`, `34/34` across the 7 focused modules).
- **Broad regression ([`broad-regression-results.json`](broad-regression-results.json)):**
  - Initial `TERM=dumb` run: `354` discovered/executed, `338` passed, `16` failed (`15` PTY/VT100 tests caused by outer `TERM=dumb` overriding `setdefault('TERM','xterm-256color')`, plus `1` CLI format regression where `cli-context` placed `max_supported`/`model_metadata` before `turns=`, fixed in `tools/cli/cli.fs`).
  - Final clean `TERM=xterm-256color` run after stabilization: **354/354 passed (`0` failed, `0` errored, `0` skipped, `2481.606 s`)**.
- **Archive integrity ([`archive-integrity.json`](archive-integrity.json)):** `2,241` historical files under `experiments/` match `da08d1fd6f5b9497caf06670e0d7bc3d8779b4d4` byte-for-byte; `r002` worktree remains clean at `0fc033800f7dcf74cbbf6a8e943dd3211779e384`; protected recovery drafts `tests/qwen27b-exec-009i2b.fs` and `tests/qwen27b-generate-009i2b.fs` remain untracked and unchanged; `owned_pids_remaining = 0`.
