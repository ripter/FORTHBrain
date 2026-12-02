# Experiment 009G.3 — Qwen3.5-0.8B Generation and CLI Integration

**Starting commit:** `a6cf578d9bee7a4b5d8b8b47c054c46a0d80ac89`
**Final experiment commit:** `834188f38524a386dbd5f5d30f5fe002b6b2e9f3`
(this report hash update is the following docs-only commit).
**Scope:** connect the validated 009G.2 complete text trunk and 009G.1 chat
serializer to the public engine and existing CLI; validate bounded generation
against pinned llama.cpp; keep SmolLM2 working. No 27B execution, no new kernels,
no MTP, vision, tools, API server, training, or Brainware.

**Result: complete.** `gforth cli.fs` can start without a Brain, load the
Qwen3.5-0.8B reference Brain, conduct a multi-turn chat with streamed output, change
sampling and thinking settings, enter live Forth and back, and unload cleanly.
The same entry point still runs SmolLM2. A six-token independent greedy completion
matches pinned llama.cpp token-for-token. The previously established five-position
complete-model bounds are met; a longer 19-position study exposes existing Q8_0
activation-quantization sensitivity, reported explicitly without changing any
tolerance.

## Reference Brain and pinned graph

```text
executed:  /Users/<user>/dev/localGGUF/Qwen3.5-0.8B-UD-Q8_K_XL.gguf
           1,186,443,520 bytes
           sha256 167183aecc0735359970e977c21a88c7d69112be06aa5d2df27c0d2a23662805
pinned:    llama.cpp fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3
inspected: Qwen3.8-27B-UD-Q8_K_XL.gguf (read-only; rejected, not executed)
```

No model was downloaded. Weights remain outside Git.

## Implementation

- `architectures/catalog.txt` registers `qwen35-0.8b` only. Selection remains
  metadata-driven from `general.architecture=qwen35` and
  `tokenizer.ggml.pre=qwen35`.
- `architectures/qwen35/arch.fs` adds a configuration guard (24 layers, width
  1024, FFN 3584, 8/2 heads, full-attention interval 4) before `q35m-init`, then
  binds the full `arch-*` lifecycle to the verified 009G.2 model.
- `src/architectures.fs` now clears `arch-selected?` when package validation fails
  and reports a clear one-architecture-per-process diagnostic instead of silently
  retaining the old package.
- `src/qwen35-block.fs` conditionally requires `brain.fs`. The registered package
  is loaded by an absolute path; the unconditional require loaded a second copy and
  reset the open Brain. SmolLM2 package loading is unaffected.
- `src/tokenizer.fs` includes GGUF token type 4 (user-defined) in parse-special
  matching, matching pinned llama.cpp, and adds the model-specific Qwen EOG set:
  `tokenizer.ggml.eos_token_id` (248046 `<|im_end|>`) plus `<|endoftext|>` (248044).
- `tools/cli/` adds named Brain aliases (`smollm2`, `qwen35-0.8b`), `/brains`, and
  capability-gated `/thinking on|off`. No Qwen formatting or neural computation was
  added to the CLI.
- `reference/llama-generate-qwen35.c` is a verification-only pinned llama.cpp
  tokenize/greedy/teacher-forced tool. It is never linked into FORTHBrain.
- `examples/embed-qwen-009g3.fs` is a noninteractive, CLI-free application example.

## Generation contract validation

The contract is recorded in `generation-contract.md`. Verified items:

- raw text tokenization (`Hello` → 9419) and exact chat-prompt tokenization
  (71 bytes → 13 IDs, identical to llama.cpp);
- prompt prefill, complete logits, greedy sampling, seeded probabilistic sampling
  (same seed reproduces the same three-token sequence);
- incremental token processing, pending-token accounting, continuation after a
  length-limited response, response limit 0, and context-exhaustion rejection
  without corrupting prior valid state;
- incremental UTF-8 streaming: the streamed bytes equal a complete decode of the
  emitted IDs (`2c 0a 0a` for the two-token `Hello` continuation);
- model-specific EOG: 248046 and 248044 are EOG, 248045 is not;
- reset/replay, rebuild from committed history, and continuation after rebuild
  reproduce the same tokens;
- changing the existing `q35m-layer-hook` invalidates continuation; restoring it,
  resetting, and replaying restores the baseline;
- prefill and sequential step are **bit-identical** for the full 19-token chat
  prompt, and for the longer hybrid-state run;
- hybrid state is rejected when invalid; no partially committed state is reused.

`hybrid-state-results.json` records the reset/replay, rebuild, continuation, and
pending-token checks. `BASELINE_IDS=11 271 40`; the rebuilt and continued sequence
is identical.

## Independent generation validation

Formal bounded set: the 13-token chat prompt

```text
248045 846 198 12675 248046 198 248045 74455 198 248068 271 248069 271
```

plus the six greedy tokens chosen by pinned llama.cpp (19 teacher-forced
positions), and an independent six-token public-engine greedy run.

| Quantity | Result |
|---|---|
| Tokenization | exact (13/13) |
| Greedy sequence | exact 6/6: `9419,0,2500,628,353,1438` = "Hello! How can I help" |
| Common prefix | 6/6 |
| Positionwise greedy agreement | 6/6 |
| Complete-sequence agreement | yes for this bounded run |
| Top-1 teacher-forced | 19/19 |
| Top-5 set teacher-forced | 18/19 (one swap at position 12) |
| Relative logit error | ≤ 2.94e-2 at every position (bound 3e-2) |
| First five positions | meet all 009G.2 bounds: max abs 0.257, max rel 1.41e-2, cosine 0.999946, top-1/top-5 exact |
| 19-position max abs (bound 0.5) | **not met** at positions 6, 9, 10; maximum 0.820 |
| 19-position cosine (bound 0.9995) | **not met** at positions 6, 8, 10; minimum 0.99808 |
| Final generated position logits | max abs 0.301, max rel 1.23e-2, cosine 0.999927, top-1/top-5 exact |

No tolerance was relaxed and the extended breaches are not hidden. Investigation
(`sensitivity-results.json`):

- pinned llama.cpp batch and per-token step are **bit-identical at every layer**
  for all 19 positions;
- FORTHBrain prefill and sequential step are **bit-identical** for all 19 tokens;
- a 1e-6 relative perturbation of the first token's layer-0 hidden state is
  amplified most at the same token index (10) where the late-layer Forth-vs-llama
  difference spikes: layer-23 max abs 0.1037, final logits max abs 0.253 (1.03e-2
  relative) with the same top-1.

This is chaotic amplification of Q8_0 activation-quantization differences at a
sensitive late-layer attention position, not a position, layout, or hybrid-state
defect. Generation remains stable and correct at the top-token level.

## CLI

Actual transcripts are archived under `evidence/` and reproduced by
`tools/run_cli_transcripts.sh`.

Qwen (`gforth cli.fs`, about ten minutes):

```text
fb> /load qwen35-0.8b          model loaded, 24 layers, portable
fb> /max-tokens 4
fb> /temperature 0
fb> Hi                        Hello! How can
fb> /context                  context_used=16 capacity=2048 turns=2
fb> What can you do?          I can help you
fb> /context                  context_used=35 capacity=2048 turns=4
fb> /thinking on              thinking: on
fb> /thinking off             thinking: off
fb> /forth                    observation hook: 24 layer calls, top1 11
                              restore + reset + replay: top1 11, valid state
fb> /context                  used=0 after chat-resume reset
fb> /unload                   unloaded
```

The SmolLM2 transcript exercises two turns through the same entry point, then shows
a rejected in-process switch to Qwen (`arch: one architecture per process; restart
to load a different Brain`) and a successful same-architecture reload. Separate
processes run Qwen and SmolLM2 successfully.

Defaults: temperature 0.8, top-k 40, top-p 0.95, seed 12345, max tokens 32,
context capacity 2048, Qwen thinking off. `/max-tokens 4-8` is documented for
practical portable Qwen conversations. `reasoning_effort` and
`preserve_thinking` are not exposed because this serializer does not support them.

## Live Forth and intervention

`repl-transcript.txt` and `intervention-results.json` show:

- the complete Qwen Brain is accessible inside `/forth` (`fb-info`, `q35m-len`);
- an observation-only hook is called 24 times for one token and leaves logits
  bit-identical (top-1 11);
- changing the hook invalidates state until reset;
- localizing a 0.5 scale to layer 6 changes the top-1 (11 → 3709) and logits
  substantially (max abs change 16.6, cosine 0.712);
- restoring the original hook, resetting, and replaying reproduces the baseline
  bit-for-bit (top-1 11, valid state).

No model-generated Forth is executed, and no new intervention framework was added.

## Application independence

`examples/embed-qwen-009g3.fs` loads Qwen through `forthbrain.fs` alone, generates
a bounded two-token response through the streaming callback, releases resources,
and reports `CLI_WORD_ABSENT=1` and `CHAT_WORD_ABSENT=1`. The existing
`examples/embed-engine.fs` still works for SmolLM2.

## Architecture and selective loading

Observed through `tests/selective-load-009g3.fs`:

- SmolLM2 process: `q35m-step`, `qwen35-arch-loaded`, and the Qwen pre-tokenizer
  are absent; Llama model/package words are present.
- Qwen process: `q35m-step`, `qwen35-arch-loaded`, and the Qwen pre-tokenizer are
  present; `model-alloc` and `smollm2-arch-loaded` are absent.
- The Qwen chat serializer is not loaded merely by opening the Brain.

Qwen3.8-27B is rejected before allocation with the configuration diagnostic. Only
the validated 0.8B text trunk is registered; no general Qwen35 compatibility is
claimed.

## Performance

Formal chat-prompt run (`performance-results.json`; portable, gforth-fast, one
thread, cap 64):

| Item | Measured |
|---|---|
| Model open | 52 ms |
| Chat prompt build + tokenize | 27 µs |
| Prefill (13 tokens) | 38.52 s (2.96 s/token) |
| Time to first token | 38.52 s |
| Incremental decode steps | 5.93 / 5.95 / 6.01 s |
| Decode forward total (3 steps) | 17.89 s |
| End-to-end response (4 tokens) | 56.42 s |
| Sampling / streaming UTF-8 | ~4.6 ms / ~14 µs |
| Context state (cap 64) | 21,775,616 bytes |
| Model scratch | 8,192 bytes |
| Logits buffer | 993,280 bytes |
| Maximum RSS | 1.24 GB (1.18 GB mmap weights) |

A repeat measured 32.1 s prefill and 4.88 s per decode token; host load/cache
state gives roughly ±20%. These numbers are consistent with 009G.2's portable
2.73 s trunk + 3.31 s vocabulary projection + 5.89 s complete token. Prompt
reconstruction/tokenization is negligible; decoding dominates. `gforth` (not
`gforth-fast`) took 621 s for the archived two-turn CLI transcript.

## Regressions

- Focused 009G.3 suite: **10/10 passed** in 154 s
  (`tests.test_qwen_generation_009g3`).
- Broad discovery: **145/145 passed** in 874 s
  (`python3 -m unittest discover -s tests -p 'test_*.py'`). The starting 135-test
  baseline is preserved; the 10 new tests cover generation, hybrid lifecycle,
  selective loading, CLI startup, and 27B rejection.
- Two historical test expectations were updated for intentional behavior changes:
  catalog count 2→3 in 009C, and the 009B CLI help string `/load [PATH]` →
  `/load [NAME|PATH]`. No assertion or tolerance was weakened.
- SmolLM2 generation/CLI, Qwen full-attention/recurrent/complete-model, chat
  serializers, hybrid lifecycle, backend/architecture selective loading, activation
  interventions, and historical release-blocker tests all passed.
- All prior experiment archives are byte-identical; this experiment adds a new
  `experiments/009g3-qwen-generation-cli/` tree only.

## Known limitations

- Long-context (19-position) absolute/cosine logit agreement against llama.cpp is
  not met at late positions; relative agreement and top-1 remain exact. This is
  documented and characterized as Q8_0 activation-quantization sensitivity.
- Portable Qwen generation is slow (seconds per token); the CLI clearly warns and
  documents small response limits.
- One architecture per process. SmolLM2 ↔ Qwen switching requires separate
  processes; the CLI preserves the restriction with a clear diagnostic.
- Qwen3.8-27B is not executed and is rejected before allocation.
- No native Qwen backend, new kernel, batched prefill, or prefix cache was added.
- CLI context capacity is 2048 tokens; the engine supports up to 4096.
- Stochastic generations are compared only within FORTHBrain's seeded RNG, not
  against llama.cpp's different RNG implementation.

## Model used and duration

DeepSeek V4.1 Flash 1017 (OpenRouter). No Claude or Anthropic model was used.
Implementation and validation took approximately 3 hours on 2026-12-02.

## Reproduction

```sh
# Focused Qwen generation and CLI contract tests.
python3 -m unittest -v tests.test_qwen_generation_009g3

# Broad regression discovery (145 tests).
python3 -m unittest discover -s tests -p 'test_*.py' -v

# Regenerate the archived structured evidence.
python3 experiments/009g3-qwen-generation-cli/tools/run_evidence.py
python3 experiments/009g3-qwen-generation-cli/tools/qwen-sensitivity.py

# Recreate the actual CLI transcripts (Qwen takes ~10 minutes with gforth).
sh experiments/009g3-qwen-generation-cli/tools/run_cli_transcripts.sh
```

No model was downloaded; nothing was pushed or published.
