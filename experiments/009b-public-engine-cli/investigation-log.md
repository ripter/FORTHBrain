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

## Chat-template correction

- The CLI's multi-turn formatter emitted a malformed assistant prefix
  (`<:|im_start|>assistant`) instead of the verified `<|im_start|>assistant`.
  The tokenizer therefore treated the prefix as ordinary text, which made the
  135M instruct model continue the prompt rather than answer as the assistant.
- Corrected the prefix and added `tests/chat-format-009b.fs`, which compares the
  CLI's multi-turn formatter byte-for-byte with the verified
  `chat-format-smollm2` formatter on the same system/user turn.
- After the fix, prompts and multi-turn history use the same special-token layout
  as the verified Experiment 007B formatter. The model remains a 135M parameter
  instruct model, so answers are still limited by model quality.

## Forth REPL interaction correction

- The Forth loop treated an empty line as “leave Forth”, which made Enter after a
  stack expression look like an unexpected mode exit. Empty lines are now no-ops.
- `chat-resume` clears the data and floating-point stacks before returning, so
  temporary Forth values cannot corrupt the next chat turn.
- Successful line evaluation prints `ok`; `chat-resume` and `bye` still exit the
  loop/process explicitly.

## Chat output newline

- Assistant streaming began immediately after the terminal echoed the user line,
  producing input and response on the same visual line. Generation now starts
  after an explicit carriage return, and the focused tests check that the chat
  response begins on its own line.

## Sampling-setting visibility

- The CLI had write-only sampling commands and no obvious live-Forth accessor,
  making the 32-token default hard to discover from `/help` or the REPL.
- Every sampling command now treats an omitted argument as “show current
  settings”. `/max-tokens` alone therefore prints the current limit.
- Added live-Forth `sampling`, `max-tokens`, `temperature`, `top-k`, and `top-p`
  read accessors; the REPL header points at `sampling`.
- Added matching setters (`max-tokens!`, `sampling-temperature!`,
  `sampling-top-k!`, `sampling-top-p!`, `sampling-seed!`) that mutate the same
  CLI variables and reapply the sampler, so slash-command and Forth configuration
  share one source of truth. The `sampling-` prefix is canonical for sampler
  parameters; short aliases remain where Gforth has no conflicting word.

## Shutdown aliases and process cleanup

- Added `/bye` as an alias for `/quit`; both unload the Brain and exit. Forth `bye`
  remains the native Gforth exit and was verified to terminate the CLI process
  without leaving a child/running gforth process.

## Preserved evidence

- Experiment 009's negative autotuning result is unchanged and was not rerun.
- All previous experiment archives remain untouched.
