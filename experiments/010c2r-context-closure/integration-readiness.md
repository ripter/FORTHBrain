# 010C.2.R — Integration Readiness

Readiness assessment for ordinary larger-context SillyTavern use and for
subsequent R002.C Step 3 GEMM optimization, based on the independent
verification at commit `9034adb6d423b924353e60c30b7811d1bd31f496`.

## 1. What was verified

| area | verdict | evidence |
|---|---|---|
| 010C.1 conversation compatibility | **verified** | `conversation-compatibility-review.md` |
| dynamic context contract | **verified** | `context-contract-verification.md` |
| dynamic buffers (>16 KiB) | **verified**, one documented remaining limit | `dynamic-buffer-verification.md` |
| dirty-slot KV reset lifecycle | **verified** | `dirty-slot-reset-verification.json` |
| long-position execution | see `long-position-validation.json` | `long-position-validation.json` |
| numerical equivalence | see `numerical-equivalence-results.json` | `numerical-equivalence-results.json` |
| regression evidence | **verified** | `regression-evidence-review.md` |
| archive integrity | see `archive-integrity.json` | `archive-integrity.json` |

## 2. Readiness for ordinary larger-context SillyTavern use

**Ready.**

* Interspersed system/developer messages (SillyTavern Continue nudge, Author's
  Note, depth prompts, group nudges) are preserved in exact chronological
  position and are no longer rejected.
* Leading-only ordinary conversation serialization is **byte-identical** to the
  pre-010C.1 baseline, so existing validated behavior is unchanged.
* Large character cards (>16 KiB, multiple leading blocks, >8 leading
  messages) serialize without truncation and without fixed-capacity errors.
* Editing an earlier message triggers a correct `prefix-mismatch` replay;
  compatible appends reuse state (`reused_tokens > 0`).
* Oversized requests return `400 context_length_exceeded` with a useful message
  and leave recoverable state; the next valid request succeeds.
* Context reporting distinguishes `model_metadata`, `max_supported`,
  `allocated_capacity` and `used` on `/health`, the server banner and
  `cli-context`.
* `[stats]` lines expose only counts, timings, batch size and replay metadata;
  a canary string placed in the prompt and in a synthetic character card never
  appeared in stdout or in any `[stats]` line.
* Clean shutdown verified (`rc = 0`, `"server shutdown complete"`).

## 3. Readiness for R002.C Step 3 GEMM optimization

**Ready, with the boundary below.**

The 010C.2 work removed the context-capacity and buffer blockers that would
otherwise have invalidated GEMM-tiling performance work at long contexts:

* The KV reset no longer zeroes the full capacity, so per-request reset cost is
  independent of the allocated capacity and no longer dominates replay.
* Allocation arithmetic is checked, so a tiling change cannot silently
  overflow a size computation.
* Long-position execution beyond 4096 is now demonstrated on both the 0.8B and
  (in this assignment) the 27B model, so post-tiling measurements at long
  positions have a verified pre-tiling reference.

### Qualification boundary

This assignment performed **one bounded real Qwen3.8-27B long-position
validation just beyond the previous 4096-token limit** at allocated capacity
8192. It is **not** a qualification of every position through 8192, 16384 or
32768, and it is **not** an extensive 27B long-context sweep. The 010C.2
archive explicitly states that multi-thousand-token execution beyond position
4096 was not performed on the 27B model; that specific gap is now closed for a
single bounded point, not for the whole range.

## 4. Items that do not block the next step

1. **`TOK-MAX-WORD = 4096`** (`src/tokenizer.fs`) still rejects a single
   whitespace-free pre-token word longer than 4096 bytes
   (`tok: pre-token word exceeds TOK-MAX-WORD`). It rejects rather than
   truncates, leaves the tokenizer usable, and is safe — but it can reject
   otherwise-supported long-context input (long URLs, base64 blobs, minified
   JSON). It is not listed in the 010C.2 restriction inventory.
2. **`cgen-check-max-seq` diagnostic selection** is range-specific only for
   ceilings of 4096, 32768 and 16; other architectures fall through to
   `"cgen: max-seq exceeds architecture capacity"`. The rejection is still
   accurate.
3. **`context-restriction-inventory.md`** describes a `cgen-max-allowed` word
   that does not exist; the implemented `cgen-check-max-seq` consults
   `arch-max-context` (which already embeds the 32768/4096 ceilings), so the
   effective behavior matches. Documentation-only divergence.
4. **`0 chat-sys-msg-off !` / `n chat-sys-msg-n !` in `chat-system!`** rely on
   those `Value`s holding the array base address. Correct today, but fragile.
5. **One architecture per process** (`src/model-load.fs`) means cross-architecture
   comparisons must use separate processes. Pre-existing.
6. **Out of scope, checked and not reachable:** `q35-scores` is allocated as
   `cap × 4` bytes, while `causal-gqa-attn-cached-neon-gqa3`
   (`src/attn-cached-native.fs`, 009H) indexes three score sub-buffers at `0`,
   `nvalid × 4` and `nvalid × 8`, which would need `12 × cap` bytes. That kernel
   is guarded by `grp == 3 and hd == 64`. GGUF metadata read directly during
   this review gives `Qwen3.5-0.8B` `head_count=8, head_count_kv=2,
   key_length=256` (`grp=4`) and `Qwen3.8-27B` `head_count=24,
   head_count_kv=4, key_length=256` (`grp=6`). Neither satisfies `hd == 64`, so
   the kernel falls through to `neon-stages`, which uses `nvalid × 4` bytes and
   fits. The concern is therefore **not reachable for the models in scope**.
   It remains a latent 009H issue for any future model with `head_dim == 64`
   and `n_head / n_head_kv == 3`; it is outside this assignment's scope and is
   recorded only so it is not lost.

## 5. Constraints respected

* No production code was modified.
* No context ceiling was increased.
* No GEMM tiling, numerical kernel, model architecture, GPU acceleration, tool
  calling or Brainware was introduced.
* No Git history was rewritten; no remote push was performed.
* No Claude or Anthropic model or subagent was used.
* No owner character cards or conversations were inspected; all inputs are
  synthetic.

## 6. Overall assessment

See `REPORT.md` for the graded assessment.
