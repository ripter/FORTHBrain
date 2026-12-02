# Evidence index

- `regression-tests.log` — selected existing regression suite plus the complete
  009G.2 acceptance suite.
- `full-discover.log` — broad `unittest discover` after the historical test-setup
  fix.

Structured results are the JSON files one directory up. Raw pinned captures and
per-run binary outputs are temporary and are not committed; the test regenerates
them from the existing local GGUF.
