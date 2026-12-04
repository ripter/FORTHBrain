# R001.M — Next experiment

## 009I.3 — Interactive experimental 27B chat

R001.M stops before interactive 27B chat. The next engineering assignment is
`009I.3`: add interactive experimental Qwen3.8-27B chat through the already
validated internal 27B execution path.

### Starting point

- Use the integrated engine at the R001.M merge.
- Keep the ordinary public 27B guard and its admission criteria unchanged.
- Use the explicit internal target validation and engine path that R001/R001.M
  exercised; do not widen the public entry point silently.
- Keep the default precision-preserving profile and the opt-in
  `q35m-use-reference-compatible` profile selectable and state-safe.

### Scope

- Interactive chat orchestration, session lifecycle, tokenization/detokenization,
  sampling controls, context limits and clear failure reporting.
- Reuse existing generation and state-transaction machinery where possible.
- Keep backend and architecture selection modular.
- Add focused CLI/session tests and preserve all historical archives.

### Evidence constraints

- Position-zero 27B byte identity does not imply multi-token identity.
- Multi-token quality and reference compatibility must be reported with the
  tested model, execution configuration, prompt suite and metrics.
- F03 remains unresolved in pure Forth; do not present the host-libm diagnostic
  as an implementation.
- Do not add native reference-compatible kernels or another numerical research
  programme as part of 009I.3.

### Out of scope for R001.M

R001.M does not implement any interactive 27B CLI support, does not change the
public 27B guard, does not resolve F03, and does not perform new numerical
optimisation.
