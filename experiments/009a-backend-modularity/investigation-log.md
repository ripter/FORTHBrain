# Investigation Log — Experiment 009A

## Baseline

- Clean tree at `532f28b9ae9ac2c517a11fcd1712d3e9c58a25ee`.
- Inspected `src/autotune.fs`, selectors, DEFER boundaries, native bindings,
  mmap/file/timer/thread usage, and the 009 candidate inventory.
- Preserved the 009 negative result unchanged; no optimization campaign was run.

## Dependency findings

- Portable arithmetic (`dot-product.fs`, `q4_0-q8_0.fs`, `quantize.fs`,
  `nn-ops.fs`) is largely independent of native libraries.
- `model-forward.fs` unconditionally requires `model-native.fs`, and `kv-cache.fs`
  requires `model-forward.fs`; therefore complete model execution remains tied to
  Gforth/libcc/Apple ARM64 today. This is documented rather than hidden.
- `brain.fs` requires mmap; parallel GEMV requires pthreads; native bindings require
  libcc; Apple build scripts assume Clang/dylib/objdump.
- 64-bit cells and binary64 Gforth FP accumulation are runtime assumptions, not
  properties of "Forth" in general.

## Design decisions

- Added `src/backends.fs` with metadata discovery, compatibility checking,
  explicit loading, and a bounded candidate registry. It does not require the
  neural core, autotuner, or native libraries.
- Package metadata is non-executable `key=value`; executable `backend.fs` is only
  loaded after compatibility passes.
- Dependencies are loaded from metadata (`requires`) before package source; a
  `marker` word skips re-initializing already-loaded dependencies.
- Built-in Apple package registers the existing implementations; portable package
  registers portable candidates; neither is selected automatically.
- Autotuner candidate enumeration now imports registered candidates by operation
  ID. Worker counts remain execution policy, not a backend.
- Profiles now use stable candidate IDs; legacy 009 word-name profiles are
  accepted through a word-name alias in each candidate record.
- Added independent example package and an incompatible x86 package whose entry
  point is never executed (marker file remains absent).
- Added no-autotuner execution path using only the catalog/registry and static
  selectors.

## Problems encountered and resolved

- Early metadata/parser code had stack-order and local-frame bugs under Gforth;
  fixed with explicit global state and bounded loops.
- Dynamic `included` does not carry nested `require` paths reliably; package
  dependencies are now loaded explicitly by the loader using absolute paths.
- Package metadata pointers were initially reused from a shared buffer; package
  IDs are now copied into a registry-owned store so later metadata loads cannot
  corrupt earlier candidate records.
- Candidate lookup originally hardcoded word names; replaced with stable-ID and
  legacy word-name lookup.
- Autotuner registration originally re-loaded dependencies and reset model state;
  the `marker` mechanism avoids re-initialization when the Apple stack is already
  present.

## Verification summary

- 5/5 focused backend tests.
- 18/18 focused + existing regression tests.
- Incompatible package rejected without load/initialization.
- Portable-only backend runs with no `FORTHBRAIN_LIBDIR`/native libraries.
- Independent example backend is discovered, validated, benchmarked, and not
  selected.
- Inference runs without `src/autotune.fs`.
- 311 previous archive files unchanged.
