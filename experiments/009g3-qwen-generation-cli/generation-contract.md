# Generation Contract — Qwen3.5-0.8B (Experiment 009G.3)

This contract connects the 009G.2 complete text-trunk execution to the existing
architecture-neutral generation loop (`src/generate-cached.fs`), public engine
(`forthbrain.fs`), sampler (`src/sampler.fs`), tokenizer (`src/tokenizer.fs`) and
chat-session serializer (`src/chat-session.fs`, `chat/qwen35-0.8b.fs`).

## Registered configuration

```text
architecture            qwen35
package id              qwen35-0.8b
text trunk layers       24 (full-attention layers 3,7,11,15,19,23)
embedding width         1024
feed-forward width      3584
attention heads         8 / 2 KV
head/key length         256
full attention interval 4
SSM state / groups      128 / 16, time-step rank 16, conv kernel 4
vocabulary              248320
metadata context        262144
tokenizer               gpt2 + tokenizer.ggml.pre=qwen35
chat template           7816 bytes, FNV-1a32 0x84b954b8
```

`architectures/qwen35/arch.fs` rejects any other qwen35 metadata before allocation
with a single clear diagnostic. Qwen3.8-27B is not supported.

## Lifecycle through `arch-*`

| Operation | Qwen implementation | Notes |
|---|---|---|
| `arch-validate` | config guard + `q35m-init` | tensor/metadata validation |
| `arch-alloc` | `q35m-alloc` | one hybrid state object |
| `arch-free` | `q35m-free` | releases KV, recurrent/conv state, scratch, history |
| `arch-prefill` | `q35m-prefill` | sequential over the prompt; logits only at the last token |
| `arch-step` | `q35m-step` | commits one token to KV + recurrent state |
| `arch-rebuild` | `q35m-rebuild` | replays committed history from a reset state |
| `arch-reset` | `q35m-reset` | clears KV/recurrent/conv state and snapshot |
| `arch-cache-valid?` | `q35m-valid?` | includes operation and hook signatures |
| `arch-context-used` | `q35m-len` | committed tokens, excluding the pending token |
| `arch-context-capacity` | `q35m-cap` | caller's `max-seq` |
| `arch-context-bytes` | `q35m-state-bytes` | KV + conv + recurrent + history |

The engine's existing pending-token rule is unchanged:

- after prefill of `n` tokens, logits predict emitted token 0;
- emitting token `i` does not commit it; the next decode step commits it;
- the final emitted token remains pending so `fb-continue` neither duplicates nor
  skips a token;
- committed length after `max_new > 1` is `n + max_new - 1`.

Capacity checks use `prompt + max(0, max_new - 1) <= arch-context-capacity`. The
absolute position bound remains `qwen35.context_length`.

Hybrid state is not KV-only. `q35m-valid?` covers full-attention KV validity, the
gated delta-net recurrent matrices, convolution histories, the committed-token
history, the Brain generation, all deferred numerical operations, and the three
existing Qwen hooks. Changing a hook or operation invalidates continuation until
reset or rebuild.

## Tokenization

- `tokenizer.ggml.pre=qwen35` selects `src/tokenizer-qwen35.fs` on demand.
- Parse-special matching includes GGUF token types 3 (control) **and** 4
  (user-defined), matching pinned llama.cpp's special-token cache. This makes
  ` thinking` and `</think>` single tokens (248068/248069) in the chat prompt.
- Control tokens are suppressed by the decoder unless render-special is requested;
  user-defined tokens are ordinary text, as in llama.cpp.
- EOG set for this Brain: `tokenizer.ggml.eos_token_id` (248046
  `<|im_end|>`) plus `<|endoftext|>` (248044). `<|im_start|>` (248045) is not EOG.
- No BOS is added (`tokenizer.ggml.add_bos_token` absent/zero), matching llama.cpp.

The 71-byte chat prompt for user text `Hi` tokenizes to 13 IDs that are identical
to pinned llama.cpp:

```text
248045 846 198 12675 248046 198 248045 74455 198 248068 271 248069 271
```

## Chat serialization

The Qwen3.5-0.8B serializer is selected from exact GGUF template bytes, not from
the architecture name. It supports one optional leading system message, user and
assistant turns, and the generation prompt. Thinking mode is a generic capability
(`CHAT-CAP-THINKING`); the serializer default is off. `reasoning_effort` and
`preserve_thinking` are not supported by this template and are not exposed by the
CLI. The 009G.1 Jinja2 byte-for-byte comparisons remain the independent serializer
reference.

## Sampling and limits

The CLI defaults are:

```text
temperature 0.8, top-k 40, top-p 0.95, seed 12345, max_tokens 32
context capacity 2048
thinking off (Qwen3.5-0.8B)
```

`/max-tokens 4-8` is recommended for the portable Qwen Brain. Temperature 0
selects greedy decoding. Seeded probabilistic sampling uses the existing
xoshiro256** sampler; identical seeds reproduce identical sequences within
FORTHBrain. Stochastic sequences are not compared with llama.cpp's RNG.

## Acceptance criteria and results

Criteria were declared before the formal run:

- per-position teacher-forced logits: max abs `<=0.5`, max rel `<=3e-2`,
  cosine `>=0.9995`, top-1 exact, top-5 set exact (the 009G.2 complete-model
  bounds, unchanged);
- greedy generation: complete-sequence agreement for the bounded run.

Formal set: the 13-token chat prompt plus the six greedy tokens selected by pinned
llama.cpp (19 teacher-forced positions), and an independent six-token public-engine
greedy run.

| Result | Outcome |
|---|---|
| Chat tokenization | exact |
| Greedy sequence | exact, 6/6 (`Hello! How can I help`) |
| First five teacher-forced positions | meet all 009G.2 bounds |
| 19-position relative logit bound | met at every position (max 2.94e-2) |
| 19-position top-1 | exact at every position (19/19) |
| 19-position top-5 set | 18/19 (one swap at position 12) |
| 19-position max abs `<=0.5` | **not met** at positions 6, 9, 10 (max 0.820) |
| 19-position cosine `>=0.9995` | **not met** at positions 6, 8, 10 (min 0.99808) |

No tolerance was changed. The absolute/cosine breaches are reported as a known
long-context numerical limitation. Investigation (`sensitivity-results.json`):

- pinned llama.cpp batch and step are bit-identical at every layer for all 19
  positions;
- FORTHBrain prefill and sequential step are bit-identical for all 19 tokens;
- a `1e-6` relative perturbation of the first token's layer-0 hidden state is
  amplified most at the same token index (10) where the Forth-vs-llama late-layer
  difference spikes (layer-23 max abs 0.1037 for the perturbation; 0.2047 vs
  llama). The final logits remain at 1% relative under that perturbation with the
  same top-1.

This identifies the divergence as chaotic amplification of Q8_0
activation-quantization differences, not a hybrid-state, position, or layout
defect. Generation remains stable: top-1 agreement and the bounded greedy sequence
are exact.

## Reproduction

```sh
python3 -m unittest -v tests.test_qwen_generation_009g3
python3 experiments/009g3-qwen-generation-cli/tools/run_evidence.py
python3 experiments/009g3-qwen-generation-cli/tools/qwen-sensitivity.py
```
