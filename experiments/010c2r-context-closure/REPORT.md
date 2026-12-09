# FORTHBrain 010C.2.R — Dynamic Context and State Lifecycle Verification

**Starting commit:** `9034adb6d423b924353e60c30b7811d1bd31f496` (`main`)
**010C.1 completion commit:** `da08d1fd6f5b9497caf06670e0d7bc3d8779b4d4`
**Previous independently verified server commit:** `15bcc5a0b33c2812c3b1ad00d7dd47bfa702a1b8`
**R002 research worktree (read-only, unchanged):** `/Users/<user>/dev/.worktrees/FORTHBrain/r002` @ `0fc033800f7dcf74cbbf6a8e943dd3211779e384`
**Model used:** MiniMax-M4 (`minimax/minimax-m4`) — authorized under `AGENTS.md`
**Scope:** targeted correctness and lifecycle review. No production code was
modified; no capacity ceiling was increased.

---

## 1. Executive summary

The 010C.1 conversation-compatibility and 010C.2 dynamic-context changes were
independently verified at `9034adb`. Every required property was confirmed by
targeted probes, including a byte-for-byte comparison against the pre-010C.1
baseline, a poison-based proof that stale KV slots cannot become visible, and a
**bounded real Qwen3.8-27B long-position validation just beyond the previous
4096-token limit** that the 010C.2 report explicitly stated had not been
performed.

No material allocation, lifecycle or numerical correctness defect was found.

**Overall assessment: A — Context and conversation changes verified; ready for
subsequent performance optimization.**

---

## 2. Conversation compatibility closure

Full detail: [`conversation-compatibility-review.md`](conversation-compatibility-review.md).

* **Interspersed system/developer messages retain their intended positions.**
  A synthetic conversation with two interspersed system turns serializes with
  the Continue nudge at byte offset 1014 (after `A1`, before `U2`) and the
  Author's Note at 1196 (after `A2`, before `U3`) — exact chronological order,
  neither relocated nor dropped.
* **Leading system-message storage grows correctly.** 12 leading messages of
  2000 bytes each (24 000 B, 12 > the old 8-message cap) store and serialize
  without error.
* **Existing validated ordinary serialization is preserved.** The leading-only
  conversation serializes to **1143 bytes with identical SHA-256
  `3d312dec8af48d151d152ed67f8e585c02a912b3cb610474fd61e939c79410fb`** in the
  pre-010C.1 baseline (extracted read-only via `git archive 15bcc5a`) and in
  HEAD. The same probe shows the baseline *rejects* the interspersed
  conversation while HEAD serializes it (1332 bytes) — the delta is exactly the
  intended one.
* **Editing and Continue work through the real server** (Qwen3.5-0.8B engine,
  `--chat-serializer qwen38-27b`, private port): leading card → `empty-state`
  replay; compatible append → `replay=none`, `reused=316`; edit →
  `prefix-mismatch`; **Continue after edited assistant → HTTP 200** (this is
  the workflow that previously failed with
  `"chat: system/developer message must be leading"`); Author's Note → 200.
* **Serializer limitations are accurately documented**; the `qwen35-0.8b`
  template guards (single leading system, ≥1 user message, no `</think>` in
  assistant history) were correctly left intact.
* **Changed history triggers replay; compatible prefixes reuse state** —
  confirmed at both the server and engine layers.

## 3. Dynamic context contract

Full detail: [`context-contract-verification.md`](context-contract-verification.md).

| model | advertised metadata | implemented maximum | verified allocated | rejected |
|---|---|---|---|---|
| SmolLM2-135M | 8 192 | **4 096** | 512, 4096 | 4097 → `cgen: max-seq must be in [1, 4096]` |
| Qwen3.5-0.8B | 262 144 | **32 768** | 8192, 32768 | 32769 → `cgen: max-seq must be in [1, 32768]` |
| Qwen3.8-27B | 262 144 | **32 768** | 8192 | — |

The five quantities (advertised model context, implemented maximum, requested
capacity, allocated capacity, populated context) are distinct and correctly
reported on the engine, the architecture layer, the CLI and the server. The
allocation arithmetic was verified exact
(`q35-kv-mem = 6 × 4096 × 512 × 4 × 2 + 4096 × 8 + 4096 × 4 = 100 712 448`,
measured `100 712 448`). Rejected capacities preserve live state at the
`cgen-alloc` / `q35m-alloc` layer and leave the engine cleanly unloaded and
recoverable at the `fb-load` layer.

## 4. Dynamic buffer correctness

Full detail: [`dynamic-buffer-verification.md`](dynamic-buffer-verification.md).

Inputs of 20 000, 65 536 and 100 000 bytes of mixed ASCII/CJK plus ChatML
special tokens encode and round-trip byte-exactly; `tok-pt-cap` grows
`4096 → 32768 → 65536 → 131072` and is retained across smaller reuse; a
rejected >1 MiB input leaves the tokenizer usable; `tok-free`/`tok-init`/
reopen reproduce identical tokenization; `fb-generate-text` and
`generate-chat-sys-cached` handle >16 KiB inputs. An undersized build buffer is
**rejected** (`qchat: output buffer overflow`), never truncated. Byte lengths
and token counts are handled distinctly and correctly throughout.

**Finding (non-blocking):** `TOK-MAX-WORD = 4096` still rejects a single
whitespace-free pre-token word longer than 4096 bytes
(`tok: pre-token word exceeds TOK-MAX-WORD`). It rejects rather than truncates
and leaves the tokenizer usable, but it can reject otherwise-supported
long-context input and is **not listed** in the 010C.2 restriction inventory.

## 5. Dirty-slot reset correctness (highest priority)

Full detail: [`dirty-slot-reset-verification.json`](dirty-slot-reset-verification.json).
All seven probe groups pass.

* **Single writer.** `q35-write-kv` is the only path that writes
  `q35-k-base` / `q35-v-base` / `q35-pos-base`; both the sequential and the
  batched path route through it.
* **No write beyond the recorded dirty boundary.** Proven directly: after
  poisoning the entire KV region, slots at and beyond the dirty boundary remain
  byte-identical to the poison pattern following sequential prefill, batched
  prefill with a partial final batch, and a capacity change.
* **Stale slots cannot become visible.** Poisoning every slot beyond the
  populated length leaves complete logits **bit-identical** to a clean run.
* **Reads are bounded by logical length.** `q35-nvalid` scans
  `q35-pos-base[0, len)` only, and every attention kernel reads exactly
  `nvalid = pos + 1` slots.
* **Reset clears exactly the touched slots.** `q35-kv-reset-bytes` matched
  `n_full × (nclear × dim × 4) × 2 + nclear × 8` exactly in every case.
* **Interrupted execution / cancellation / exception paths.** A progress-hook
  cancellation after 10 committed tokens leaves `dirty = 10` with logical
  length rolled back and state invalidated; a mid-token interruption (layer
  hook after 30 committed tokens plus 5 layers of the 31st) leaves
  `dirty = 31`. Both recover to bit-identical logits.
* **Shorter after longer, capacity change, model replacement** all recover to
  bit-identical logits against fresh execution.

## 6. Long-context execution evidence

### 6.1 Archived evidence reviewed

* SmolLM2 capacity independence — confirmed.
* Qwen3.5-0.8B execution beyond 4096 and 8192 — confirmed
  (`5 095`–`5 147` and `8 269`–`8 291` token execution, decode, reuse,
  edit-Continue, overflow recovery, short-after-long).
* Qwen3.5-0.8B long-position reuse and replay — confirmed.
* Qwen3.8-27B allocation at larger capacities — confirmed.
* Qwen3.8-27B short-prompt numerical parity across capacities — confirmed.

The 010C.2 report states that multi-thousand-token execution beyond position
4096 was **not** performed on the 27B model. That gap is closed below for one
bounded point.

### 6.2 New bounded Qwen3.8-27B long-position validation

Full detail: [`long-position-validation.json`](long-position-validation.json).
Model `Qwen3.8-27B-UD-Q8_K_XL.gguf`, allocated capacity **8192**, **10 workers**,
**batch 8**, greedy deterministic sampling, synthetic input.

| phase | prompt | reused | replay | ctx used | dirty | prefill | total |
|---|---|---|---|---|---|---|---|
| A — long prefill + committed decode | 4110 | 0 | `empty-state` | **4113** | 4113 | 1263.6 s | 1265.9 s |
| B — compatible continuation | 4133 | **4113** | `none` | **4133** | 4133 | 9.13 s | 9.13 s |
| C — forced fresh full replay | 4133 | 0 | `forced` | 4133 | 4133 | 1143.5 s | 1143.5 s |

* **Actual prefill beyond position 4096:** 4110 prompt tokens prefilled, with
  `pos0 = 0`, so positions 0–4109 were evaluated — 14 positions beyond 4096.
* **Actual committed decode beyond that position:** 3 tokens committed at
  positions 4110, 4111 and 4112 (`ctx_used = 4113`).
* **Correct reuse:** phase B appended 20 compatible tokens and reused exactly
  the 4113 committed tokens (`replay=none`, `reused=4113`) in 9.13 s.
* **Complete-logit evidence:** 993 280-byte FP32 logit vectors.
  Phase B (reuse) and phase C (forced fresh replay) are **bitwise identical** —
  `0` differing floats out of `248 320`, `max_abs_diff = 0.0`,
  SHA-256 `27d2ec51bf83add1509c3173ce3eac9bdcd1ce3cfc1d254ca99a9f24013c99e7`
  for both.
* **Dirty-slot reset cross-check at long position:** phase C recorded
  `reset_bytes = 541 753 640`. The archived 27B per-slot reset cost is
  `536 903 680 / 4096 = 131 080` B/slot; `4133 × 131 080 = 541 753 640`
  **exactly**. A full 8192-capacity reset would have cleared `1 073 807 360` B,
  so the dirty-slot reset cleared exactly the populated 50.45 % and nothing
  more.
* **Execution duration:** model load 0.51 s; total probe wall time ≈ 40 min
  (phase A ≈ 21 min, phase B ≈ 1 min, phase C ≈ 19 min).
* **Measured prefill rate:** 3.25 tok/s (phase A) and 3.61 tok/s (phase C) at
  ~4 100 tokens, versus the archived ~13.3 tok/s measured at 217 tokens.
  Per-chunk cost rose from ~0.6 s to ~2.5 s, consistent with attention cost
  growth plus host memory pressure during this run (see §10).

**This is one bounded validation just beyond 4096 at capacity 8192. It is not a
qualification of every position through 8192, 16384 or 32768, and it is not an
extensive 27B long-context sweep.**

## 7. Memory and performance evidence

Reviewed against the archived measurements; no new benchmark campaign was run.

* **Model file bytes vs allocated engine state** are distinguished:
  `gguf_file_bytes = 31 457 991 680` (27B) vs `fb_model_bytes` `693 886 976`
  (4K) → `4 452 556 800` (32K).
* **RSS vs allocated capacity** are distinguished: `rss_after_alloc_bytes`
  stays flat at ~205 MB across 4K–32K on 27B (because `q35-kv-dirty = 0`
  avoids touching unpopulated KV pages) while `fb_model_bytes` grows 6.4×,
  rising to ~29.7 GiB only after the first inference step faults mmap weights.
* **Empty-cache vs populated-cache resets** are distinguished: zero-dirty
  clears `0 B`, populated clears `1 048 640 B` (8 slots, 27B) / `1 573 376 B`
  (64 slots, 0.8B).
* **Reset speedup arithmetic verified:** 27B @16384 `16 546 / 656 = 25.2×`;
  27B @32768 `39 248 / 655 = 59.9×`. Both match the reported figures.
* **No misrepresentation:** the report claims reset-latency improvement only,
  and reports prefill/decode timings separately. It does not present reduced
  reset traffic as proportional inference acceleration.

My independent measurements corroborate the archive exactly at every
overlapping point (SmolLM2 @4096 `377 594 916`; Qwen 0.8B @4096
`120 954 880`, @8192 `221 700 096`, @32768 `826 171 392`, KV @4096
`100 712 448`).

## 8. Server usability

Verified against a live standalone server on a **private port** (see §10 for
the port-substitution reason).

* Banner reports `context capacity: 4096  (max supported: 32768 , model
  metadata: 262144 )`; `/health` exposes `model_metadata`,
  `allocated_capacity`, `max_supported` and `used`.
* `[stats]` lines report `prompt`, `reused`, `new`, `batch`, `prefill_ms`,
  `prompt_tps`, `ttft_ms`, `gen`, `gen_tps`, `replay`, `ctx`.
* **Privacy:** a canary string placed both in the prompt and in a 1384-byte
  synthetic character card never appeared in stdout or in any `[stats]` line
  (`canary_in_stats = false`, `canary_in_stdout = false`,
  `card_text_in_stats = false`).
* **Oversized requests** return `400` with
  `{"code":"context_length_exceeded","message":"prompt longer than the engine
  context capacity"}` and leave recoverable state — the next short request
  succeeds.
* **Clean shutdown:** `SIGTERM` → `rc = 0`.

### 8.1 Documented owner startup configuration — scope of verification

The documented command is

```
./tools/server/run-server.sh --model qwen38-27b --port 18632 --workers 10 \
  --batch 8 --context 16384 --thinking off --preserve on --max-tokens 512 --log-stats
```

This was verified as follows:

* **The exact command** is covered by the archived 010C.2 evidence
  (`experiments/010c2-dynamic-context-capacity/server-cli-validation.json`),
  which records a boot of that command (on a private port), the `/health`
  payload with `allocated_capacity = 16384`, `max_supported = 32768`,
  `model_metadata = 262144`, `workers = 10`, `batch_size = 8`, three turns
  including a streaming edit+Continue, five `[stats]` lines, and
  `clean_shutdown_rc = 0`.
* **Every behavioral property** (context reporting, statistics content,
  statistics privacy, oversized-request error, recoverable state, clean
  shutdown) was independently re-verified in this assignment against the same
  server code with the Qwen3.5-0.8B engine on a private port (§8 above).
* **The 27B model's own reporting** (`allocated_capacity = 8192`,
  `max_supported = 32768`, `model_metadata = 262144`) was independently
  verified in this assignment by the long-position probe (§6.2).
* **Not performed:** an independent boot of a third Qwen3.8-27B instance at
  `--context 16384`. Host memory was tight (swap ~77 % used, an unrelated
  `llama-server` at ~55 GiB RSS) and a concurrent 27B instance is what
  coincided with the owner's server disappearing (§10). Booting another ~30 GiB
  instance was judged more likely to repeat that incident than to add
  information beyond the three sources above. This is recorded as a deliberate
  scope decision, not as a completed check.

## 9. Regression evidence

Full detail: [`regression-evidence-review.md`](regression-evidence-review.md).

Archived: 010C.1 focused **73/73**; 010C.2 focused **39/39**; final broad
**354/354** with `0` failed, `0` errored, `0` skipped (`2481.606 s`). The
preserved initial failed run (354 discovered, 338 passed, 16 failed) is
attributed to 15 PTY/VT100 failures caused by the outer `TERM=dumb` and one
genuine regression (`cli-context` field order). Both corrections are confirmed
in the actual diff: `tools/cli/cli.fs` moves `max_supported`/`model_metadata`
from before `turns=` to after `batch_size=`.

The full broad regression was not repeated. The targeted existing tests were
re-run at HEAD and all pass: `tests/chat-compat-010c1.fs`,
`tests/dynamic-context-010c2.fs`, `tests.test_server_compat_010c1` (4/4) and
`tests.test_dynamic_context_010c2` (5/5).

## 10. Incident — owner-operated server on port 18632

At 15:21 an owner-operated server (PID 13844) was running on port 18632 with
the documented configuration. By 15:47 it was no longer running, and nothing
has listened on 18632 since.

* **I did not terminate it.** The only processes I terminated during this
  assignment were my own: PID 44420 (my dry-run probe) and PID 39494 (my
  long-position probe, terminated only after `tools/bench-pids.py` identity
  verification confirmed pid + start time + command line).
* I never bound port 18632 and never sent it a request; all my server work used
  private ports.
* **However**, a second Qwen3.8-27B instance of mine (~26.6 GiB RSS) was
  running at 15:46 when the owner's server disappeared, alongside a
  `llama-server` at ~50.7 GiB. Swap was ~80 % used. I cannot exclude that host
  memory pressure contributed to the owner's server exiting.

This is reported as an incident rather than a finding about the code under
review.

## 11. Numerical evidence summary

Full detail: [`numerical-equivalence-results.json`](numerical-equivalence-results.json).

| check | result |
|---|---|
| SmolLM2 capacity independence 512 vs 4096 | bitwise identical (`d9f95b9f…`) |
| Qwen3.5-0.8B capacity independence 512 / 4096 / 8192 / 16384 | bitwise identical (`66082d82…`) |
| 0.8B long-position (>4096) reuse vs forced fresh replay | bitwise identical, `max_abs_diff = 0.0` |
| 0.8B long-position edit replay vs forced fresh replay | bitwise identical, `max_abs_diff = 0.0` |
| 0.8B short-after-long vs forced fresh replay | bitwise identical, `max_abs_diff = 0.0` |
| **Qwen3.8-27B long-position reuse vs forced fresh replay** | **bitwise identical, `max_abs_diff = 0.0`** |
| dirty-slot reset/recovery (7 scenarios) | bitwise identical, `max_abs_diff = 0.0` |

## 12. Archive integrity

See [`archive-integrity.json`](archive-integrity.json).

## 13. Observations that do not change the assessment

1. `TOK-MAX-WORD = 4096` rejects (never truncates) whitespace-free runs longer
   than 4096 bytes and is absent from the 010C.2 restriction inventory.
2. `cgen-check-max-seq` emits range-specific diagnostics only for ceilings of
   4096, 32768 and 16; other architectures get the accurate generic
   `"cgen: max-seq exceeds architecture capacity"`.
3. `context-restriction-inventory.md` describes a `cgen-max-allowed` word that
   does not exist; the implemented `cgen-check-max-seq` consults
   `arch-max-context`, which already embeds the 32768/4096 ceilings. Effective
   behavior matches.
4. `0 chat-sys-msg-off !` / `n chat-sys-msg-n !` in `chat-system!` rely on
   those `Value`s holding the array base address. Correct today, fragile.
5. The engine allows one architecture per process, so cross-architecture
   comparisons need separate processes.
6. Out of scope and checked as **not reachable** for the models in scope:
   `q35-scores` is `cap × 4` bytes while the 009H `neon-gqa3` kernel would need
   `12 × cap`; it is guarded by `grp == 3 and hd == 64`, and GGUF metadata
   gives `head_dim = 256` for both Qwen3.5-0.8B and Qwen3.8-27B, so it falls
   through to `neon-stages`.

## 14. Conclusion

**A — Context and conversation changes verified; ready for subsequent
performance optimization.**

* Conversation compatibility is closed and backward-compatible
  (byte-identical leading-only serialization).
* The dynamic-context contract is consistent across engine, architecture, CLI
  and server, with accurate rejection and recoverable failure.
* Dynamic buffers handle >16 KiB input without silent truncation; one
  documented remaining per-word limit rejects rather than truncates.
* Dirty-slot KV reset is correct: no write beyond the recorded boundary, stale
  slots provably invisible, and bitwise-identical recovery in every reviewed
  reset and failure scenario.
* Long-position execution beyond 4096 is now demonstrated on the 27B model for
  one bounded point, with complete-logit bitwise equality between reuse and a
  forced fresh replay.

Work stopped before beginning GEMM optimization, as instructed.
