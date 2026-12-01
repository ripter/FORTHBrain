# Investigation Log — Experiment 009B

## Baseline

- Clean tree at `5b654ccd10fc18b429fbd37123c1024794e4c9e1`.
- Reviewed generate/generate-cached/tokenizer/sampler/kv-cache/act-probe/backends
  and existing REPL examples.
- Confirmed reuse path: `fb-open` -> `cgen-alloc` -> `fb-tokenize` ->
  `fb-generate-tokens`; no second inference engine or tokenizer.

## Design decisions

- Root `forthbrain.fs` is the public engine; no CLI/terminal words.
- CLI under `tools/cli/`; custom chat history in `tools/cli/smollm2-chat.fs` using
  the existing verified SmolLM2 chat formatting primitives.
- Conversation correctness strategy: re-tokenize/rebuild the complete conversation
  for every turn. This is deliberately simpler than speculative prefix reuse.
- Forth interaction: single-line `evaluate` loop with `chat-resume`, preserving
  Brain and conversation; documented as not a full nested top-level.
- CLI commands include `/say` for leading-slash chat text, plus `/portable` and
  `/native` for explicit execution selection.

## Implementation issues resolved

- `fb-open` initially lost the `max-seq` argument through locals before
  `cgen-alloc`; fixed by pushing it explicitly. This was caught by KV capacity
  showing 3 instead of 2048.
- CLI dispatch initially mixed locals with early `exit` and read command length as
  an address; replaced with global state, safe command-ID dispatch, and
  `cli-cmd-a @ c@`.
- Top-level test `if` usage was replaced with helper words; all test loops were
  placed in definitions.
- The optional chat formatter initially contained placeholder strings; removed.
- Unsupported architecture test patches a copy of the reference GGUF's
  `general.architecture` from `llama` to `qwen2` (same length) and verifies the
  loader rejects it.

## Verification strategy

- Focused tests check engine loading with no CLI, embedding without CLI, portable
  engine in an isolated native-free tree, multi-turn history/prefix, CLI commands
  and lifecycle, startup without Brain, EOF, Forth REPL enter/return, invalid
  commands, unsupported architecture, and archive preservation.
- Existing 23-test numerical/backend/autotune/cache/activation regression suite was
  combined, for 32/32 total.
- Performance: engine timings isolate load/tokenize/prefill/decode; CLI wall times
  include process startup/model load and are reported separately.

## Preserved evidence

- Experiment 009's negative autotuning result is unchanged and was not rerun.
- All previous experiment archives remain untouched.
