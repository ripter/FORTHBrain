# 009I.3 — Experimental interactive Qwen3.8-27B chat

The existing FORTHBrain CLI can load the actual Qwen3.8-27B Brain and hold a
multi-turn conversation. In the [terminal session](interactive-transcript.txt)
the Brain answered “OK” to “Remember the codeword COBALT. Reply only OK.” It
then answered “COBALT” to “What was the codeword? Reply with just the word.”
Both replies streamed and ended on `<|im_end|>` without displaying or
committing the end token.

**[Launch commands](cli-usage.md)** ·
**[Numerical profiles](numerical-profile-usage.md)** ·
**[Remaining limits](remaining-limitations.md)**

## Integration

- `/load-experimental-27b PATH` uses the engine's per-load opt-in. It
  validates the exact 27B tensor and metadata profile and then uses the
  existing Qwen text-trunk prefill and step contracts. Ordinary `/load`
  continues to reject this Brain.
- The CLI uses the existing tokenizer, GGUF-selected chat serializer,
  sampler, UTF-8 streaming and EOG handling. Each turn uses the serialized
  chat transcript as its prompt.
- `/profile precision` exposes ordinary numerical behavior and can use the
  existing native or portable backend. `/profile reference` uses the R001
  portable reference-compatible bindings. Both reset numerical state;
  chat history remains available. `/profile` and `/ops` report the profile,
  backend, worker count and active bindings.
- The real session exercised model information, system prompt, context
  query and next-load configuration, sampling settings, thinking-mode
  controls, `/new`, entering and leaving the Forth REPL, unload, ordinary
  rejection after unload, and experimental reload.

## Model and performance

Brain: `/Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf`,
31,457,991,680 bytes; 64 text-trunk layers, width 5120, vocabulary 248,320.
Apple M3 Max, 128 GiB RAM, Gforth 1.0.2 ARM64. The run used `precision` on
the native Apple ARM64/NEON backend (one worker, no worker pool), 128
context slots, thinking off, greedy sampling and a 12-token response cap.

| Turn | Prompt tokens | Prefill | Decode forward calls | Decode throughput |
| --- | ---: | ---: | ---: | ---: |
| Remember the codeword | 34 | 28.69 s | 1 | 1.00 tokens/s |
| Recall the codeword | 62 | 46.16 s | 3 | 1.15 tokens/s |

The CLI process took **81.03 s** including load, chat, probes, and reload.
Maximum RSS was **29,745,741,824 B (27.70 GiB)** for the mmap-backed process;
macOS reported a peak memory footprint of **236,077,704 B**. The OS file
cache was warm. Decode throughput counts the incremental forwards after
the first sample from prefill, including the forward that predicts EOG;
the short replies do not characterize sustained throughput. See
[measurements and raw counters](performance-results.json) and
[active operation bindings](active-operations.json).

## State verification

From the live REPL, the existing `q35-ffn-act-hook` observed all 64 FFN
outputs for a one-token prefill, and all logits in that probe were finite.
Installing the observer invalidated state. After a prefill under the
observer, restoring the saved original binding invalidated state again.
`fb-rebuild` replayed the one committed token, restored validity, and
did not invoke the removed observer. A subsequent reference-profile
switch left zero committed tokens and no pending decode token. See
[state lifecycle results](state-lifecycle-results.json).

## Provenance

- Starting commit: `fe80c66a2f93a6fe5bc81b19096376312763363b`
- Tested implementation commit: `b50f1b1eeeacd80f9221fcd6f142d3f7a0a3760b`
- Development model: `openai/gpt-6.2-sol` (GPT-6.2 Sol)
- Development and verification elapsed time: **36 min 48 s**, including
  the 25 min 11 s broad regression.
- The focused regression passed **24/24**. The broad regression passed
  **220/220**, with zero failures, errors or skips (218 previously
  passing tests plus two for 009I.3).
- The Brain's SHA-256 matches 009I.2B.4. All 832 historical archive files
  match their starting SHA-256 checksums, and both recovery drafts remain
  untracked and byte-identical. Details are in
  [regression-results.json](regression-results.json).
