# 009I.3A.1 — CLI Visual Theme & Capability Specification

All terminal styling lives exclusively in `tools/cli/cli-theme.fs` and is consumed only by `tools/cli/cli-lineedit.fs` and `tools/cli/cli.fs`. `forthbrain.fs` and `src/*` contain zero terminal or ANSI color logic.

## 1. Capability Detection

| Predicate | Condition | Controls |
| --- | --- | --- |
| `cli-term-dumb?` | `TERM` equals `"dumb"` | Disables interactive editor, cursor CSI, progress bars, and colors |
| `cli-no-color?` | `NO_COLOR` is present and non-empty (`no-color.org`) | Disables all SGR attribute/color sequences while keeping in-place cursor UX |
| `cli-tty-ansi?` | `stdin isatty` AND `stdout isatty` AND NOT `cli-term-dumb?` | Enables coordinate-tracked editor, popup menu, and single-line progress |
| `cli-color?` | `stdout isatty` AND NOT `cli-term-dumb?` AND NOT `cli-no-color?` | Enables semantic SGR theme styling |
| `cli-256color?` | `COLORTERM` in `{truecolor, 24bit}` or `TERM` matches `256color`, `kitty`, `ghostty`, `wezterm`, `alacritty`, `foot`, `rio` | Selects 256-color palette vs standard 16-color ANSI fallback |

All numeric CSI parameters use `cli-dec.`, which temporarily binds `decimal` so changing `BASE` (e.g., `hex`) inside `/forth` cannot corrupt cursor escape sequences.

## 2. Semantic Palette

| Role | Word | 256-Color SGR | 16-Color Fallback | Surfaces |
| --- | --- | --- | --- | --- |
| Brand | `cli-style-brand` | `1;38;5;49` (bold mint) | `1;36` (bold cyan) | `FORTHBrain` startup identity |
| Prompt | `cli-style-prompt` | `1;38;5;43` (bold cyan-mint) | `1;36` (bold cyan) | `fb> ` and `forth> ` prompts |
| Command | `cli-style-cmd` | `38;5;44` (cyan) | `36` (cyan) | Slash commands in menu, `/help`, `/brains`, progress phase label |
| Heading | `cli-style-heading` | `1;38;5;44` (bold cyan) | `1;36` (bold cyan) | `/help` group titles, `/brains` header, `/forth` header |
| Selection | `cli-style-select` | `1;97;48;5;25` (bold white on cobalt blue) | `1;97;44` (bold white on blue) | Active highlighted row in slash/argument completion menu |
| Response | *(default)* | Normal terminal foreground | Normal foreground | Streamed assistant tokens (`cli-emit`) |
| Muted | `cli-style-muted` | `38;5;245` (neutral gray) | `2` (dim) | Tagline, descriptions, hints, `stats:`, `fb-info`, sampling summary |
| Success | `cli-style-ok` | `1;38;5;41` (green) | `1;32` (bold green) | `model loaded`, `NATIVE / NEON`, `[present]`, filled `#` progress cells |
| Warning | `cli-style-warn` | `1;38;5;214` (amber) | `1;33` (bold yellow) | `PORTABLE / CPU`, `no Brain loaded`, experimental 27B & portable notices |
| Error | `cli-style-err` | `1;38;5;203` (red) | `1;31` (bold red) | `error:`, `load failed:`, `generation failed:`, `unknown command:`, `forth:` |

Every styled span terminates immediately with `cli-style-reset` (`\e[0m`), and `cli-restore-terminal` resets attributes on normal shutdown, EOF, and uncaught error paths.

## 3. Startup Identity & Contextual Warnings

Startup banner:

```text
FORTHBrain
The programmable neural computer.

No Brain loaded. Type /help for commands, or /load NAME to begin.
```

The unconditional Qwen portable warning has been removed from `cli-banner` and relocated to `cli-perf-warning`, which emits contextual guidance only when applicable:

- **SmolLM2 / non-Qwen on portable backend**: notes that portable execution is active and suggests `/native` when available.
- **Qwen family on portable backend** (`/load` under portable mode, `/portable`, or `/profile reference`): warns that Qwen portable generation costs seconds per token and recommends `/max-tokens 4-8` or `/native`.
- **Experimental Qwen3.8-27B on native backend**: notes experimental 27B status and suggests `/thinking off` and small `/max-tokens` for faster interactive turns.
