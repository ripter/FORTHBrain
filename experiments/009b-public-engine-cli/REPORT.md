# Experiment 009B — Public Engine Interface and Standalone Interactive CLI

**Starting commit:** `5b654ccd10fc18b429fbd37123c1024794e4c9e1`  
**Scope:** Public engine entry point, standalone SmolLM2 CLI, multi-turn cached
conversation, live Forth interaction, noninteractive embedding, focused tests.
No Qwen support, API server, GUI, or inference optimization.

**Result: complete.** The public engine loads independently of the CLI; the CLI
starts without a Brain, loads the reference SmolLM2 GGUF, conducts multi-turn
conversation with correct token history, exposes sampling/context/operations
commands, enters and returns from a live Forth evaluator, and shuts down cleanly.
A separate embedding example consumes the engine and streamed tokens without
loading CLI code. Portable engine execution works in an isolated tree with no
Apple numerical libraries.

## Public engine interface

Root `forthbrain.fs` is the application-independent entry point. It loads the
neural core and optional instrumentation, but no terminal/keyboard/HTTP/CLI code.

Key words: `fb-open`, `fb-close`, `fb-loaded?`, `fb-reset`, `fb-use-portable`,
`fb-use-native`, `fb-use-auto`, `fb-tokenize`, `fb-decode`, `fb-token-piece`,
`fb-generate-tokens`, `fb-continue`, `fb-generate-text`, `fb-set-emit`,
`fb-set-token-hook`, `fb-set-stream`, `fb-sampler-*`, `fb-seed`,
`fb-context-used`, `fb-context-capacity`, `fb-cache-valid?`, `fb-rebuild`,
`fb-info`, and model identity accessors.

Full contract: [`public-engine-contract.md`](public-engine-contract.md).

## CLI application

Entry point: `gforth cli.fs`. Implementation lives in `tools/cli/`, with the
SmolLM2 history/formatter separate in `tools/cli/smollm2-chat.fs`.

Implemented commands: `/help`, `/load`, `/unload`, `/info`, `/new`, `/system`,
`/temperature`, `/top-k`, `/top-p`, `/seed`, `/max-tokens`, `/context`, `/ops`,
`/portable`, `/native`, `/forth`, `/say`, `/quit`. `/say` is the documented escape
for chat text beginning with `/`.

`/load` and `/info` show a color-coded execution line on terminals (green
native/NEON, yellow portable/CPU); piped output stays plain. The CLI starts without a model. `/load` defaults to
`build/models/SmolLM2-135M-Instruct-Q4_0.gguf`. Unsupported/invalid models produce
a load-failed diagnostic; a patched architecture (`qwen2`) copy was rejected with
`BADARCH_REJECTED=1`, `LOADED_AFTER_BAD=0`.

## Multi-turn conversation correctness

The CLI represents history as ordered user/assistant turns plus a system prompt.
Every turn formats the **complete** SmolLM2 chat text and re-tokenizes it as one
sequence; `fb-generate-tokens` resets/prefills the KV cache from exactly that token
sequence. This avoids assuming independently tokenized chunks concatenate
equivalently. The focused test verifies the committed cache history matches the
last prompt prefix (`PREFIX_MATCH=1`) and preserves four turns after two messages.

Context exhaustion is checked before generation; on failure the tentative user
turn is rolled back and a diagnostic is printed. `/new` clears history/cache;
`/system` changes the system prompt and resets cache; `/unload` restores
interventions and releases engine state; reload works.

Conversation contract: [`conversation-state-contract.md`](conversation-state-contract.md).

## Live Forth REPL

`/forth` enters a single-line evaluator loop over the live Forth environment.
Brain and conversation state are retained. Existing numerical selectors and
activation words are available; an empty line stays in Forth, and `chat-resume`
returns to chat after clearing temporary data/FP stack values. Returning to chat
resets cache state and the next turn rebuilds from canonical history. The
evaluator is not a full nested Gforth top-level (multi-line definitions must be a
single line; `bye` exits the process); this limitation is documented. It is trusted
local programming access, never execution of model output.

Transcript: [`repl-transcript.txt`](repl-transcript.txt).

## Embedding and dependency separation

`examples/embed-engine.fs` loads only `forthbrain.fs`, supplies a fixed input,
streams tokens through its own callback, releases resources, and verifies
`CLI_WORD_ABSENT=1`. `tests/engine-load-only.fs` loads the engine with no Brain and
no CLI (`ENGINE_LOAD_OK`, `FB_LOADED=0`, `CLI_ABSENT=1`).

No core file requires `cli.fs`, `tools/cli/`, or `forthbrain.fs`. Autotuning is not
loaded by the engine or CLI. Native numerical backends remain optional; portable
engine execution completed in an isolated tree with no `*.dylib`/`libforth*`.

Dependency map: [`application-dependency-map.md`](application-dependency-map.md).

## Tests

- Focused 009B tests: **16/16 passed**.
- Combined focused + existing regressions: **39/39 passed**, no tolerances relaxed.
  Covers engine loading without CLI, portable engine without native libraries,
  embedding, multi-turn history/prefix, CLI commands/lifecycle, startup without
  Brain, EOF, invalid command, unsupported architecture, Forth REPL enter/return,
  CLI automatic native-library selection, portable slow-path warning, and
  byte-for-byte re-tokenized chat-template agreement, sampling-setting
  visibility and mutation from both CLI and Forth, /quit and /bye shutdown,
  plus all prior numerical/backend/autotune/cache/activation regressions.
- All **363** previous archive files unchanged at the starting commit
  (manifest `177a1f45f4911abc7a67773c2583c28bc789ddaf7f03021c00a1552bbfb2b44d`).

## Performance (representative)

Engine (native, reference Brain): model load **6.3 ms**, tokenize **11 µs**,
4-token generation **33.1 ms**, prefill **21.6 ms**, decode-forward **10.8 ms**,
TTFT **21.8 ms**.

CLI process wall medians (includes Gforth startup/model load): startup+EOF
**43.6 ms**, load+quit **71.3 ms**, one chat turn **336.8 ms**, two turns
**745.2 ms**. These are application/process-level measurements, not isolated
inference optimization claims.

Experiment 009's negative autotuning result remains unchanged (20.5% slower than
static native defaults).

## Remaining limitations

- Single Brain, single controller, one generation state.
- The Forth REPL is a single-line evaluator loop, not the full nested Gforth REPL.
- CLI history is bounded (16 turns, 4096 bytes/turn) and in-memory only.
- The model architecture boundary is still represented by the existing SmolLM2/
  Llama core; Qwen and additional architectures are not implemented.
- No API server, GUI, remote execution, Brainware persistence, or model downloading.
- Portable execution remains slower than native.

**Model used:** `openrouter/deepseek/deepseek-v4.1-flash-1017`. No Anthropic models.
No push or publication.
