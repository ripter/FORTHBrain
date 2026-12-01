# FORTHBrain

The programmable neural computer is a research direction: a Forth-centered neural computing environment with inspectable, replaceable computation. Possible later work includes GGUF model support, activation manipulation, replaceable inference algorithms, and portable extensions called Brainware. None of these are implemented here. Experiment 001 asks only whether a Forth-authored FP32-input dot product can approach native CPU implementations.


## Architectural principles (Experiment 009A)

- **Selective hardware loading.** A host loads only the runtime adapter and
  numerical backend packages compatible with its measured architecture, OS,
  runtime, cell width, and declared capabilities. Incompatible packages must not
  be compiled, initialized, or dynamically linked.
- **Independent implementation maintenance.** Contributors can supply numerical
  implementations as small backend packages against stable operation contracts,
  without editing the neural execution core or hardcoding candidates into the
  autotuner.
- **Declarative discovery before executable trust.** Package metadata is data.
  Executable backend source is loaded explicitly only after compatibility passes.
- **Optional optimization.** The neural core, backend catalog, and a preselected
  execution configuration must work without the autotuner or benchmark harness.
- **Profiles are data.** Optimization profiles use stable implementation IDs and
  compatibility metadata, never execution-token addresses or native pointers.
- **Portability is demonstrated, not assumed.** Forth code is not automatically
  portable across Gforth, POSIX, Apple ARM64, Raspberry Pi Linux, or zeptoforth.
  Each dependency and target claim must be measured and documented.
