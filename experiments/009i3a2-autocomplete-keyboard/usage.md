# 009I.3A.2 — Autocomplete and history keys

The autocomplete menu is a prefix menu for slash commands and registered
arguments. It renders in place beneath `fb> ` and does not print menu lines into
scrollback.

| Input | Effect |
| --- | --- |
| `/` | Show available commands with descriptions. |
| `/lo` | Filter to matching command prefixes. |
| Up / Down | Move the menu selection while the menu is visible. |
| Up / Down | Recall previous/next history while the menu is hidden. |
| Ctrl-P / Ctrl-N | Previous/next history, even while the menu is visible. |
| Tab | Accept the highlighted command/argument, or open the menu. |
| Enter | Accept the highlighted suggestion; submit if it is already exact. |
| Enter | Submit normally when the menu is hidden. |
| Escape | Dismiss the menu without changing the line. |
| Ctrl-U | Clear the current line and menu. |

## Enter and Tab

Accepting a partial command updates the line and cursor without executing the
command. If the command has argument completions, the argument menu refreshes
immediately:

```text
fb> /sta
> /stats                    show or set performance statistics
[Enter]
fb> /stats
> on                        enable
  off                       disable
[Tab]
fb> /stats on
[Enter]
stats: on
```

A fully typed command is already the highlighted suggestion. Enter submits it
directly instead of re-accepting the same menu:

```text
fb> /stats
> /stats                    show or set performance statistics
[Enter]
stats: off
```

## History

History recall uses the same completion refresh as typing. Recalled slash
commands reopen command completion; recalled ordinary chat text does not.

```text
[Up]        fb> /lo
            > /load ...
[Up]        fb> hello there
            (no menu)
[Ctrl-P]    fb> /stats on
            (no menu)
```

Up / Down switch to menu navigation as soon as the menu is visible. Use
Ctrl-P / Ctrl-N when the menu is visible and history navigation is wanted.
