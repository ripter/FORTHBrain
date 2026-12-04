# Launch experimental Qwen3.8-27B chat

On the tested Apple Silicon host, use Gforth 1.0.2 and the existing native
FORTHBrain backend. Run from the repository root:

```sh
cd /Users/<user>/dev/FORTHBrain
test -f build/libforth_q4q8.dylib || sh backends/apple-arm64/build.sh
env -u FORTHBRAIN_PORTABLE_CORE FORTHBRAIN_LIBDIR="$PWD/build" \
    XDG_CACHE_HOME="$PWD/build/gforth-cache-009" gforth cli.fs
```

At the `fb>` prompt, enter these lines one at a time:

```text
/context 128
/native
/load-experimental-27b /Users/<user>/dev/localGGUF/Qwen3.8-27B-UD-Q8_K_XL.gguf
/thinking off
/max-tokens 24
Hi
```

The loaded Brain should report `experimental=Qwen3.8-27B`, 64 trunk layers,
and `profile: precision  backend: NATIVE / NEON  workers: 1`. The opt-in
applies to that load only. Ordinary `/load` rejects this GGUF even after you
unload an experimental session.

| Command | Use |
| --- | --- |
| `/info` | Inspect the Brain, active chat serializer, settings and turn count. |
| `/system Keep answers brief.` | Set a system message. `/system` shows it. |
| `/thinking` | Show the mode. `/thinking on` enables the 27B serializer's default; `/thinking off` is useful for short responses. |
| `/temperature 0` | Use greedy sampling. With a positive temperature, `/top-k`, `/top-p` and `/seed` configure the existing probabilistic sampler. |
| `/max-tokens 24` | Cap each response. A model end token can stop it sooner and is not printed. |
| `/context` | Show used tokens, capacity, and validity. `/context N` sets the next load's capacity (1–4096); reload to apply. |
| `/new` | Clear the conversation and execution state, retaining the system message and settings. |
| `/forth` | Enter the live Forth REPL. `chat-resume` returns to the retained conversation and resets the numerical cache. |
| `/ops`, `/profile` | Inspect active numerical bindings or the selected profile, backend and worker count. |
| `/unload`, `/quit` | Release the Brain, or release it and exit. |

Assistant output streams as tokens are decoded. Each turn pre-fills the
serialized conversation, so the delay before the first token grows with its
length. Use `/new` or reload with a larger `/context N` as needed.
