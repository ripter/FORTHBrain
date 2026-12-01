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

## Architectural requirements (post-Experiment 009A.1)

These are requirements for future development, not authorization to undertake
additional refactoring in the current experiment.

- **An embeddable engine, not an application.** FORTHBrain is an embeddable,
  programmable neural computing engine. It is not fundamentally a CLI
  application, HTTP server, chatbot, or language-model-specific inference engine.
- **Applications consume the public engine interface.** Application code must not
  be a dependency of the core; the core must not depend on application code.
- **Applications are independently loadable.** CLI, API server, GUI, robotics, and
  other application integrations must be independently loadable. Loading one
  application must not require loading another.
- **Model architectures are independently loadable.** Model architectures must be
  independently maintainable and selectively loadable, just like numerical
  hardware backends.
- **Load only what is needed.** A target should load only the runtime facilities,
  numerical implementations, model architectures, and application components it
  actually needs.
- **Separable capabilities.** Text generation, tokenization, chat formatting,
  autotuning, intervention instrumentation, and persistence should be separable
  capabilities wherever practical. Small embedded neural networks should not
  require desktop language-model infrastructure.
- **Small, consistent, interactive interfaces.** Keep interfaces small and
  consistent with Forth's interactive programming model. Avoid speculative
  abstraction frameworks.
- **Near-term milestone.** The immediate usability milestone following Experiment
  009A.1 is a standalone interactive CLI application consuming a documented public
  engine interface, initially using the existing SmolLM2 reference Brain.
- **Following milestone.** Experiment 009C established the selective architecture
  package boundary and the SmolLM2 reference package. Qwen3.8-27B (`qwen35`)
  discovery and a text-generation roadmap are documented, but no Qwen execution
  is claimed until independently demonstrated.
