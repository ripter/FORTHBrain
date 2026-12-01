# CLI Command Reference (Experiment 009B)

Start:

```sh
export FORTHBRAIN_LIBDIR="$PWD/build"   # optional: auto-detected when present
export XDG_CACHE_HOME="$PWD/build/gforth-cache"
gforth cli.fs
```

The CLI starts without a Brain. `/load` loads the reference SmolLM2 GGUF. When
`build/` native libraries are present they are selected automatically; otherwise
the CLI falls back to portable execution and prints a slow-path warning.

When stdout is a terminal, `/load` and `/info` color-code execution: green for
native/NEON, yellow for portable/CPU, and red for a failed load. Piped output stays
plain text so saved transcripts and tests remain stable.

| Command | Behavior |
|---|---|
| `/help` | Show commands. |
| `/load [PATH]` | Load default `build/models/SmolLM2-135M-Instruct-Q4_0.gguf` or PATH. Invalid/unsupported models produce a load-failed diagnostic. |
| `/unload` | Restore interventions, free engine state, close Brain, clear conversation. |
| `/info` | Model/config/system/turn/sampling information. |
| `/new` | Clear history and reset cache. |
| `/system TEXT` | Set system prompt; resets cache. |
| `/temperature N` | Sampling temperature; `0` selects greedy. Omit N to show current settings. |
| `/top-k N` | Probabilistic top-k. Omit N to show current settings. |
| `/top-p N` | Probabilistic top-p. Omit N to show current settings. |
| `/seed N` | RNG seed. Omit N to show current settings. |
| `/max-tokens N` | Response limit; must be > 0. Omit N to show current settings. |
| `/context` | Committed KV use/capacity, turns, limit, cache validity. |
| `/ops` | Active exchangeable numerical operation bindings. |
| `/portable` | Select portable execution. |
| `/native` | Select compatible native execution (if available). |
| `/forth` | Enter the live Forth evaluator with Brain/conversation retained. |
| `/say TEXT` | Send text beginning with `/`; ordinary slash commands are not chat. |
| `/quit` | Clean shutdown. |

## Forth REPL

At `forth>` the CLI evaluates each entered line in the current Forth environment,
so existing selectors and activation words are available. Type:

```
chat-resume
```

to return to chat. An empty line is a no-op and stays in the Forth REPL.
`chat-resume` returns to chat and clears the Forth data/FP stacks so temporary
values cannot leak into application state. Successful evaluations print `ok`.
The live environment also exposes `sampling` (prints all current settings),
read accessors `max-tokens`, `temperature`, `top-k`, `top-p`, `sampling-seed`,
and matching setters such as `128 max-tokens!`, `0.2e temperature!`,
`8 top-k!`, `0.9e top-p!`, and `99 sampling-seed!`. These operate on the same
CLI settings used by the slash commands.
This is a single-line evaluator loop, not a full nested Gforth top-level;
multi-line word definitions must be entered on one line or the limitation
documented. `bye` exits the whole process. This is trusted local programming
access, not execution of generated model output.

## Deviations/adjustments

- `/say TEXT` is added to provide an explicit slash escape, since ordinary `/...`
  text is reserved for commands.
- `/portable` and `/native` are added for explicit execution selection.
- `/quit` exits the process; EOF also exits cleanly.

No API server, GUI, remote execution, or Brainware persistence is implemented.
