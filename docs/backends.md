# Adding a FORTHBrain Numerical Backend

This is the contributor path for supplying an existing-contract numerical
implementation without editing the neural execution core or `src/autotune.fs`.

## 1. Choose an operation

Use an existing operation ID/contract:

- `gemv.q4_0.q8_0`
- `gemv.q8_0.q8_0`
- `gemv.q4_1.q8_1`
- `attn.cached.f32`
- `quant.q8_0.f32`
- `quant.q8_1.f32`

Do not change the stack contract. See
`experiments/009a-backend-modularity/backend-contract.md`.

## 2. Create a package directory

```
backends/<your-package>/
  backend.meta
  backend.fs
  README.md
  LICENSE
  tests/            # optional
```

`backend.meta` is non-executable metadata:

```
package_id=my-arm64-q4
package_version=1
arch=arm64
os=Linux
runtime=gforth
cell_bits=64
abi=forth
capabilities=neon
requires=src/quantize.fs
marker=dot-q4-q8
source=backend.fs
license=MIT
provides=gemv.q4_0.q8_0
```

- `requires` lists executable dependency sources loaded by the backend loader
  before your source.
- `marker` is a word that, if already present, means dependencies are already
  loaded and should not be re-initialized.
- Compatibility is checked from metadata **before** `backend.fs` is executed.

## 3. Register candidates in `backend.fs`

```forth
: my-gemv-q4 ( W x y M K -- )
  ... existing operation contract ...
  ;

' my-gemv-q4 s" my-arm64-q4.rowloop" s" gemv.q4_0.q8_0" s" arm64" 5 backend-register
```

Registration does not activate the candidate. Optional setters can refine
version, formats, alignment, scratch, and validation metadata after registration.

## 4. Add it to the catalog

Append the package directory to `backends/catalog.txt` (data file, not core code).

## 5. Discover, load, validate

```forth
require src/backends.fs
backend-catalog-load
backend-catalog-show
s" my-arm64-q4" backend-load .
backend-show
```

Then use the autotuner (optional):

```forth
require src/autotune.fs
at-register-defaults
at-tune
```

The autotuner validates every candidate against the portable reference before
timing. Invalid candidates are benchmarked only as evidence and never selected.

## 6. Test

Add focused tests under your package and run at least:

```sh
python3 -m unittest -v tests.test_backend_modularity
python3 -m unittest -v tests.test_autotune
```

Also run the existing numerical/regression suites relevant to your operation.

## Rules

- Do not edit the neural execution core for a normal backend contribution.
- Do not hardcode your candidate into the autotuner.
- Do not execute package source during discovery/compatibility checking.
- Do not auto-activate an operation on load.
- Keep `backend.meta` declarative; executable source requires trust.
- Do not claim hardware support that has not been executed and validated.
- Keep instruction-set code reusable; put board-specific configuration in a
  board/runtime package.


## Runtime/core dependency note (Experiment 009A.1)

The neural execution core now defaults to portable contracts and implementations.
It does **not** require Apple numerical libraries. On the tested Apple host, a
native backend is selected by the default-backend policy when
`FORTHBRAIN_LIBDIR` is set; `FORTHBRAIN_PORTABLE_CORE=1` forces the portable core.
A backend package must not make native code mandatory for the core or for other
backends. See `experiments/009a1-backend-independent-core/REPORT.md`.

## Architectural boundaries for contributors (requirements)

These are future-development requirements, not authorization to refactor the
current experiment.

- FORTHBrain is an **embeddable, programmable neural computing engine**, not
  fundamentally a CLI, HTTP server, chatbot, or language-model-specific engine.
- Applications consume a documented **public engine interface**. The core must not
  depend on application code, and application code must not be required to use the
  core.
- CLI, API server, GUI, robotics, and other application integrations must be
  **independently loadable**. Loading one application must not require loading
  another.
- Model architectures must be **independently maintainable and selectively
  loadable**, using the same separation principle as numerical hardware backends.
- A target should load only the runtime facilities, numerical implementations,
  model architectures, and application components it needs.
- Text generation, tokenization, chat formatting, autotuning, intervention
  instrumentation, and persistence should be **separable capabilities** wherever
  practical. Small embedded neural networks should not require desktop
  language-model infrastructure.
- Keep interfaces small and consistent with Forth's interactive programming model.
  Avoid speculative abstraction frameworks.

### Near-term milestones

1. A standalone interactive CLI application consuming a documented public engine
   interface, initially using the existing SmolLM2 reference Brain.
2. Modular model architecture support and expanded compatibility toward
   Qwen3.8-27B text generation.

Neither milestone is implemented by this documentation change. No Qwen3.8-27B
compatibility is claimed until independently demonstrated.
