# Portability Roadmap (Experiment 009A)

No additional hardware target is claimed as supported. This is a dependency-based
plan, not demonstrated compatibility.

## Raspberry Pi 5 with Gforth on Linux (realistic next target)

### Reusable with high confidence

- Portable numerical core: `dot-product.fs`, `q4_0-q8_0.fs`, `quantize.fs`,
  `nn-ops.fs`.
- GGUF parsing (`gguf.fs`) and most pure-Forth tokenizer/sampler logic.
- ARM64 NEON/SDOT instruction sequences themselves, in principle, because the
  Pi 5 is ARM64 and supports NEON. The **ABI, assembler syntax/linker, symbol
  naming, dylib vs .so packaging, and libcc binding declarations must be redone**.
- Backend metadata/catalog and the candidate registry (`src/backends.fs`).

### Must be replaced or adapted

- Apple Clang/`-dynamiclib`/`.dylib`/macOS linker settings in `bench/build*.sh`.
- Apple-specific `libcc` binding libraries and library search paths.
- `unix/mmap.fs` assumptions and macOS file APIs; Linux mmap/file adapters are
  needed (POSIX mmap is similar but not identical).
- POSIX pthread worker pool: likely reusable in concept, but Gforth/Linux thread
  behavior, atomics, and scheduling must be re-tested.
- Timing and cache-residency measurements; Pi 5 core count, cache sizes, and
  memory bandwidth differ, so 009 profiles must not be reused.
- Hardware identity string and profile compatibility checks.

### Suggested package split

- `backends/linux-arm64-neon/` — Linux ELF/`.so` ABI bindings and registration.
- `backends/posix-gforth/` — mmap/file/timer/thread runtime adapter if it differs
  from the existing Unix words.
- Board profile data for Pi 5 core/memory limits (not executable core edits).

### What must be demonstrated before any claim

Build on a real Pi 5, run portable oracle tests, run native-vs-portable numerical
tests, verify mmap/GGUF loading, verify cache invalidation, and re-run timing.
Until then: **not supported**.

## Possible future zeptoforth port

A zeptoforth target would be a different runtime, not a recompile of Gforth code.

| Concern | Issue |
|---|---|
| Cell width | Likely 32-bit cells; existing code assumes 64-bit cells and 64-bit pointer arithmetic in assembly and some integer logic. |
| Floating point | Gforth FP stack / binary64 assumptions do not carry over; zeptoforth FP support and precision vary by target. Tensor storage is binary32, but reductions may need software float or fixed-point alternatives. |
| Memory | Desktop-scale GGUF mapping and Float32 KV caches are impossible on small MCUs. |
| Filesystem/storage | No desktop mmap/filesystem assumption; model data may need external flash, SD, or streamed blocks. |
| Allocation | Large `allocate`/`free` patterns and scratch buffers must be replaced with static/arena allocation. |
| Native generation | Forth-authored machine code or a different assembler path; libcc and Apple dylibs are unavailable. |
| Threading | pthread worker pool is not portable; single-core/cooperative scheduling or target-specific workers required. |
| Model loading | GGUF parsing may be reusable for small models, but large tokenizer tables and vocabulary projections are not. |
| Reduced core | A small non-language-model network (MLP/CNN-like) is the realistic first target; full SmolLM2 inference is not. |

### Minimal target shape

A constrained target should be able to use:

- a reduced neural execution core;
- one compatible runtime adapter;
- a selected subset of operations from one backend package;
- a preselected execution configuration/profile;
- no autotuner, benchmark harness, desktop KV cache, or tokenizer.

Experiment 009A demonstrates the software separation needed for this: backend
catalog and registry work without `src/autotune.fs`, and portable operations can
run with no native libraries. It does **not** implement an embedded port.
