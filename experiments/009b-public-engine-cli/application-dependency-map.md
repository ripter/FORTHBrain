# Application Dependency Map (Experiment 009B)

```
cli.fs
  -> tools/cli/ensure-gforth-libcc.sh  (best-effort Gforth cache preflight)
  -> tools/cli/cli.fs
       -> forthbrain.fs
            -> src/generate-cached.fs -> src/model-forward.fs + kv-cache
            -> src/act-probe.fs       (optional instrumentation words)
            -> src/backends.fs        (compatible backend loading)
       -> tools/cli/smollm2-chat.fs   (application chat history/formatting)
examples/embed-engine.fs
  -> forthbrain.fs                    (no CLI)
tests/engine-load-only.fs
  -> forthbrain.fs                    (no Brain, no CLI)
```

## Separation results

- No file under `src/` requires `cli.fs`, `tools/cli/`, or `forthbrain.fs`.
- `forthbrain.fs` contains no terminal, keyboard, HTTP, or CLI state.
- `cli-main`, `chat-*`, command words, and application buffers are absent in a
  session that loads only `forthbrain.fs` or the embedding example.
- The embedding example consumes streamed tokens through its own callback and
  loads no CLI code.
- Autotuning (`src/autotune.fs`) is not loaded by the engine or CLI.
- Model-specific SmolLM2 chat history is in `tools/cli/`, outside the generic
  numerical core.
- Native numerical backend loading remains optional; portable engine execution
  works in an isolated tree with no `build/*.dylib`/`libforth*` artifacts.

## Ownership

CLI owns conversation history, system prompt, sampling settings, terminal I/O,
command parsing, and Forth REPL session state. Engine owns Brain/model/KV/tokenizer/
sampler/generation state. The model architecture (currently SmolLM2/Llama) remains
inside the neural core; no CLI command contains model math. Future architecture
packages should follow the same pattern rather than adding branches to CLI code.
