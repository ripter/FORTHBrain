# 009I.3A.2 — Remaining Limitations

1. **Exact input submits without reopening arguments**: if the input already
   exactly matches the highlighted command, Enter submits it. To enter optional
   arguments for that command, type a space or press Tab before Enter.
2. **Argument refresh for commands with registered completions**: commands
   without an argument-completion handler close the menu after command
   acceptance. Numeric arguments continue to use their existing parsers.
3. **Path completion scope**: `/load` argument refresh lists named reference
   Brains plus filesystem entries in the current directory. It does not quote
   paths containing spaces, matching the existing `/load` parser limitation.
4. **History whitespace**: submitted history entries are stored with trailing
   whitespace trimmed. Leading and internal whitespace is preserved.
5. **Terminal support**: the menu is active only for an ANSI TTY. `TERM=dumb`,
   redirected input, and noninteractive `accept` paths are unchanged.
6. **No engine changes**: no neural kernels, architectures, backends, sampling,
   model loading, or numerical behavior was modified in this experiment.
