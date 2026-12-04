# Remaining limitations

- The discovery menu is prefix-only. It does not implement fuzzy matching,
  descriptions in a separate pane, or mouse selection.
- Eight rows are shown at a time; Up/Down scroll the candidate window. This
  keeps the menu bounded on small terminals.
- Path completion does not quote or escape spaces. The existing `/load`
  parser also splits arguments on the first space, so Brain paths containing
  spaces remain unsupported.
- Numeric arguments (`/temperature`, `/top-k`, `/top-p`, `/seed`,
  `/max-tokens`, `/context`) have no value completion; they continue to use the
  existing integer/float parsers.
- Escape dismissal depends on Gforth's `ekey` seeing Escape as a standalone
  key event. If Escape is immediately followed by another byte, the terminal
  may deliver it as an Alt/escape sequence.
- The menu and progress renderer use ANSI cursor save/restore. They are disabled
  when stdin or stdout is not a TTY; redirected output stays plain.
- Progress during Brain loading is limited to work the engine can observe:
  GGUF metadata/tensor parsing and four high-level open stages. Memory mapping
  itself is a single fast operation and has no useful intermediate count.
- Tokenization progress counts input bytes, not output tokens. Output token
  count is known only after tokenization completes.
- Statistics measure the engine's generation call. They do not include chat
  serialization, terminal rendering, or the time spent printing the statistics
  line. `decode_rate` counts incremental forwards after the first token and is
  not a sustained-throughput benchmark.
- The 27B Brain remains experimental and slow. This experiment adds feedback
  only; it does not change kernels, threading, sampling, numerical profiles or
  performance.
- Command history is Gforth's existing history file. The CLI does not maintain
  a second history store.
