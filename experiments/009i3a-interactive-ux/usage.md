# 009I.3A usage

Run from the repository root with Gforth 1.0.2:

```sh
cd /Users/<user>/dev/FORTHBrain
test -f build/libforth_q4q8.dylib || sh backends/apple-arm64/build.sh
env -u FORTHBRAIN_PORTABLE_CORE FORTHBRAIN_LIBDIR="$PWD/build" \
    XDG_CACHE_HOME="$PWD/build/gforth-cache-009" gforth cli.fs
```

Ordinary chat text and all previous slash commands work as before. The 27B
guard is unchanged: `/load-experimental-27b PATH` is still required for that
Brain, and `/load` still rejects it.

## Slash discovery and completion

| Input | Effect |
| --- | --- |
| `/` | Show available commands with short descriptions. |
| `/lo` | Filter the menu to matching command prefixes. |
| Up / Down | Move the menu selection while the menu is visible. |
| Tab | Complete the selected command or argument. |
| Escape | Dismiss the menu without changing the typed line. |
| Enter | Submit the typed line; the highlighted candidate is not executed. |
| Ctrl-P / Ctrl-N | Previous/next history even while the menu is visible. |
| Up / Down at an empty prompt | Previous/next history (Gforth behavior). |
| Ctrl-U | Clear the current line. |

The menu is a prefix menu, not a fuzzy menu. It shows eight rows at a time and
reports how many more candidates are available; Up/Down scroll the window.

Argument completion:

```text
/profile <Tab>       precision, reference
/thinking <Tab>      on, off
/stats <Tab>         on, off
/load <Tab>          named Brains and filesystem paths
/load build/models/Smol<Tab>
/load-experimental-27b <Tab>   filesystem paths
```

Completion never appends a newline and never executes the command. Directories
are completed with a trailing `/`; regular files and choice arguments get a
trailing space.

## Performance statistics

```text
/stats            show current setting
/stats on         enable progress and the post-generation statistics line
/stats off        disable both
```

`FORTHBRAIN_STATS=0` or `FORTHBRAIN_STATS=off` disables statistics at startup.
`FORTHBRAIN_STATS=1` or `on` enables them, including in a redirected session
where interactive progress rendering remains disabled.

Statistics are on by default only when both stdin and stdout are terminals and
`TERM` is not `dumb`. Redirected input, pipes and test scripts keep plain
output.

A statistics line looks like:

```text
stats: prompt_tokens=31  tokenize=0.00014 s prefill=0.19 s prefill_rate=160. /s ttft=0.19 s
       generated=3  decode=0.015 s decode_rate=130. /s engine_total=0.21 s
```

See [timing-definitions.md](timing-definitions.md) for the exact windows.
