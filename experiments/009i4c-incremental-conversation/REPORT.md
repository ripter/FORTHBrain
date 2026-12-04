# Experiment 009I.4C — Incremental Conversation State Reuse

- **Starting commit:** `ca0b0d0fbf93b9a06a2ca1e8235fc86be918841a` (`009I.4A: record completed 246/246 broad regression result`)
- **Milestone commits:**
  - Milestone A (lifecycle inspection, reuse contract, invalidation matrix, baseline test): `ddc7174a5e22565f7ad62c10a225e817bbd3f530`
  - Milestone B (shared-engine reuse, invalidation, small-model correctness): `fe462ecab1e4d7b2ade4185f81926c48ddefc5a4`
  - Milestone C (CLI integration, `/reuse`, progress & 5-turn benchmark validation): `b962e22ebd2852d8f90e1a03b01f1423e35a4310`
- **Hardware:** Apple M3 Max, 128 GB unified memory (`gforth-fast`, `FORTHBRAIN_LIBDIR="$PWD/build"`, `XDG_CACHE_HOME="$PWD/build/gforth-cache-009"`)
- **Validated Brains:**
  - `Qwen3.5-0.8B-UD-Q8_K_XL.gguf` (`8` workers, `cap=256`)
  - `SmolLM2-135M-Instruct-Q4_0.gguf` (`1` worker native, `cap=256`)
  - `Qwen3.8-27B-UD-Q8_K_XL.gguf` (`10` workers, `cap=256`)

---

## Executive Summary

Safe exact-prefix incremental conversation state reuse is implemented in FORTHBrain's shared engine layer (`src/architectures.fs`, `architectures/*/arch.fs`, `src/qwen35-model.fs`, `src/generate-cached.fs`, `forthbrain.fs`) and wired into the interactive CLI (`tools/cli/cli.fs`). On conversational turns where the previously committed token sequence `arch-context-history[0..L-1]` is an exact prefix of the newly serialized prompt tokens `init-ids[0..np-1]` and all neural execution validity checks pass, `fb-generate-tokens-incremental` skips `arch-reset` and processes only the suffix `init-ids[L..np-1]` with zero redundant forward passes.

Across the deterministic five-turn conversation (`W5`, `max-new=12`, greedy):
- **`Qwen3.8-27B` (`10` workers):** Cumulative prefill time dropped from **`130.851 s` (`514` tokens)** to **`41.318 s` (`162` new tokens; `352` reused, `68.5%`)** — a **`3.167x` cumulative prefill speedup** saving **`89.53 s`**, with Turn-5 TTFT improving from **`43.440 s` to `7.948 s` (`5.466x`)**, `+16 KiB` Peak RSS difference (`29,768,187,904` vs `29,768,204,288` bytes), exact `"COBALT"` recall, and **identical Turn-5 hidden-state and logits SHA-256 hashes**.
- **`Qwen3.5-0.8B` (`8` workers, `qwen38-27b` serializer):** Cumulative prefill dropped from **`4.786 s` to `1.513 s` (`3.164x`, `367/529` reused)** and Turn-5 TTFT improved **`5.393x`** (`1.609 s -> 0.298 s`), with identical Turn-5 hidden/logits SHA-256 hashes. Under its native `qwen35-0.8b` template (which strips `<think>\n\n</think>\n\n` from prior turns), Turn 2–5 automatically detected `prefix-mismatch` (`reused=0`), fell back to full replay, and recalled `"COBALT"`.
- **`SmolLM2-135M` (`1` worker native, `smollm2` serializer):** Cumulative prefill dropped from **`1.741 s` to `0.533 s` (`3.263x`, `353/505` reused)** and Turn-5 TTFT improved **`5.273x`** (`0.595 s -> 0.113 s`), with identical Turn-5 hidden/logits SHA-256 hashes.

---

## 1. Five-Turn Benchmark Summary (Measured)

Full per-turn and repetition data are in [`conversation-benchmark.json`](conversation-benchmark.json).

| Model & Config | Mode | Prompt Tokens | Reused | New Prefill | Cumulative Prefill | Cumulative TTFT | Turn-5 TTFT | Peak RSS | Turn-5 Hidden & Logits SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.8-27B` (`10w`) | Forced replay | `514` | `0` | `514` | `130.851 s` | `130.855 s` | `43.440 s` | `29,768,187,904 B` | `f26a972b...` / `f171013e...` |
| `Qwen3.8-27B` (`10w`) | Incremental | `514` | `352` | `162` | **`41.318 s`** (**`3.167x`**) | **`41.323 s`** (**`3.167x`**) | **`7.948 s`** (**`5.466x`**) | `29,768,204,288 B` | **Identical** (`0`-byte diff) |
| `Qwen3.5-0.8B` (`8w`) | Forced replay | `529` | `0` | `529` | `4.786 s` | `4.791 s` | `1.609 s` | `1,250,213,888 B` | `977cc7fd...` / `7cbbeb97...` |
| `Qwen3.5-0.8B` (`8w`) | Incremental | `529` | `367` | `162` | **`1.513 s`** (**`3.164x`**) | **`1.517 s`** (**`3.164x`**) | **`0.298 s`** (**`5.393x`**) | `1,250,230,272 B` | **Identical** (`0`-byte diff) |
| `SmolLM2-135M` (`1w`) | Forced replay | `505` | `0` | `505` | `1.741 s` | `1.742 s` | `0.595 s` | `130,203,648 B` | `e542c263...` / `70224ff3...` |
| `SmolLM2-135M` (`1w`) | Incremental | `505` | `353` | `152` | **`0.533 s`** (**`3.263x`**) | **`0.534 s`** (**`3.263x`**) | **`0.113 s`** (**`5.273x`**) | `130,203,648 B` | **Identical** (`0`-byte diff) |

### Per-Turn Breakdown — `Qwen3.8-27B` (`10` workers, `qwen38-27b` `thinking=off`)

| Turn | Prompt Tokens | Reused (`inc`) | New (`inc`) | Forced Prefill | Inc Prefill | Forced TTFT | Inc TTFT | Decode Rate (`forced` / `inc`) | Greedy Reply |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `34` | `0` | `34` | `8.641 s` | `8.665 s` | `8.642 s` | `8.666 s` | `3.61 / 3.61 tok/s` | `OK` |
| 2 | `72` | `35` | `37` | `18.242 s` | **`9.402 s`** | `18.243 s` | **`9.403 s`** | `3.63 / 3.64 tok/s` | `16` |
| 3 | `101` | `74` | `27` | `25.652 s` | **`6.891 s`** | `25.653 s` | **`6.892 s`** | `3.61 / 3.64 tok/s` | `General Matrix Vector` |
| 4 | `137` | `104` | `33` | `34.876 s` | **`8.413 s`** | `34.877 s` | **`8.414 s`** | `3.53 / 3.61 tok/s` | `16` |
| 5 | `170` | `139` | `31` | `43.440 s` | **`7.947 s`** | `43.440 s` | **`7.948 s`** | `3.53 / 3.62 tok/s` | `COBALT` |

---

## 2. Correctness, Invalidation, and Template Prefix Behavior

All 11 Section 9 scenarios were validated with **0 differing bytes** against forced full replay in [`tests/incremental-qwen08b-009i4c.fs`](../../tests/incremental-qwen08b-009i4c.fs) and [`tests/incremental-smollm2-009i4c.fs`](../../tests/incremental-smollm2-009i4c.fs) (summary in [`correctness-results.json`](correctness-results.json)):
- **Zero redundant forward passes:** Layer hook counters (`q35m-layer-hook` and `on-layer-done`) verified exact forward pass counts `(new_prompt + max(0, ng - 1)) * n_layer` on incremental turns.
- **State byte-identity:** Hidden states, full vocabulary logits, attention K/V entries (`0..used-1`), KV positions, Gated DeltaNet matrices, causal convolution histories, `fb-context-used`, `fb-context-history`, and greedy tokens all matched forced full replay with `0` differing bytes.
- **Pending & EOG tokens:** `arch-context-history[0..L-1]` excludes both `cgen-pending-tok` and un-stepped EOG tokens, so suffix prefill starting at `init-ids[L]` commits pending/EOG tokens exactly once. Zero-suffix (`L == np`) calls reuse `cgen-logits-buf` only when `cgen-logits-valid?` confirms matching length, `brain-gen-id`, and `op-lm-head`.
- **Template prefix stability:** `qwen38-27b` (`preserve_thinking=1`, `thinking=off`) and `smollm2` maintain exact token prefixes across turns. `qwen35-0.8b` (`chat/qwen35-0.8b.fs:54-58`) omits `<think>\n\n</think>\n\n` on historical turns once `lastu` advances, so exact-prefix checking detects `prefix-mismatch` and safely replays without modifying templates or adding recurrent snapshots.
- **Hardened invalidation:** `q35m-sig` now includes `pool-q8-kernel`, `pool-f16-kernel`, and `pool-bf16-kernel`; `cgen` tracks `on-layer-done`, `op-lm-head`, `arch-context-pos0`, and invalidates via `arch-invalidate` on any prefill/decode exception. Documented non-detectable REPL/raw-memory mutations require explicit `fb-reset` / `arch-invalidate` (see [`invalidation-matrix.md`](invalidation-matrix.md)).

---

## 3. CLI Integration & Regression Verification

- `tools/cli/cli.fs` now calls `fb-generate-tokens-incremental`, displays `reused`, `new_prompt`, `replay=incremental|full(reason)`, and `prefill_rate` based on `new_prompt`, reports `state_reuse` in `/context`, and provides `/reuse [on|off]` plus `FORTHBRAIN_STATE_REUSE=0|off|1|on`.
- `PROGRESS-PREFILL` callbacks report `0..new_prompt` so progress bars reflect actual new neural computation.
- **Broad regression run (`python3 -m unittest discover -s tests -v`):** **`251/251` passed (`0` failed, `0` errors, `0` skipped) in `1566.283 s`** ([`regression-results.json`](regression-results.json)).
- **Archive integrity:** All `1,011` historical files under `experiments/` at starting commit `ca0b0d0` and both untracked recovery drafts (`tests/qwen27b-exec-009i2b.fs`, `tests/qwen27b-generate-009i2b.fs`) matched their starting SHA-256 hashes byte-for-byte ([`archive-integrity.json`](archive-integrity.json)).

---

## 4. Reproduction Commands

```sh
# Focused correctness, CLI, and PTY tests
TERM=xterm-256color FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
  python3 -m unittest -v tests.test_incremental_conversation_009i4c

# Controlled 5-turn benchmarks (SmolLM2-135M, Qwen3.5-0.8B, Qwen3.8-27B)
python3 experiments/009i4c-incremental-conversation/tools/run_benchmarks.py smollm2 qwen08b qwen27b

# Broad regression suite
TERM=xterm-256color FORTHBRAIN_LIBDIR="$PWD/build" XDG_CACHE_HOME="$PWD/build/gforth-cache-009" \
  python3 -m unittest discover -s tests -v
```

---

## 5. Deliverables Index

- [`state-lifecycle.md`](state-lifecycle.md) · [`reuse-contract.md`](reuse-contract.md) · [`invalidation-matrix.md`](invalidation-matrix.md)
- [`correctness-results.json`](correctness-results.json) · [`conversation-benchmark.json`](conversation-benchmark.json)
- [`regression-results.json`](regression-results.json) · [`archive-integrity.json`](archive-integrity.json)
- [`tools/bench-conversation-009i4c.fs`](tools/bench-conversation-009i4c.fs) · [`tools/run_benchmarks.py`](tools/run_benchmarks.py) · [`tools/generate_deliverables.py`](tools/generate_deliverables.py)
