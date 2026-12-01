# Experiment 009A — Modular Hardware Backends and Runtime Portability

**Starting commit:** `532f28b9ae9ac2c517a11fcd1712d3e9c58a25ee`  
**Scope:** Establish a minimal modular backend architecture, selective loading,
candidate contracts, independent example backends, and an optional-autotuner path.
No new optimized kernels, no GPU, no Raspberry Pi/zeptoforth port, no remote
installation.

**Architecture result: successful.** The existing numerical implementations are
now discoverable and registrable through declarative packages, incompatible
packages are rejected without execution, an independently supplied backend is
discovered/validated/benchmarked by the existing autotuner, and inference works
without `src/autotune.fs`.

**Optimization result unchanged:** Experiment 009's autotuned configuration remains
**20.5% slower** than the static native default (94,436 µs vs 78,394 µs total on
the 009 independent workload). 009A did not re-run or rewrite that result and did
not attempt a broad optimization campaign.

## What was added

| Component | Purpose |
|---|---|
| `src/backends.fs` | Lightweight catalog, compatibility gate, explicit loader, bounded candidate-contract registry. No model/native/autotune dependency. |
| `backends/catalog.txt` | Non-executable package index (data, not core code). |
| `backends/apple-arm64/` | Registers the existing Apple ARM64/NEON/Gforth implementations. |
| `backends/portable/` | Registers portable Q4_0/Q8_0/Q4_1 and quantizer candidates without native libraries. |
| `examples/backends/example-q4-rowloop/` | Independently supplied valid candidate outside built-in directories. |
| `examples/backends/incompatible-x86/` | Incompatible package with an observable entry-point marker; never executed on this host. |
| `tests/test_backend_modularity.py` | Focused discovery/compatibility/loading/optionality tests. |
| `docs/backends.md` | Contributor instructions for adding an implementation without editing the core. |

The existing neural core and numerical sources were not moved or rewritten. The
new layer wraps existing words and existing DEFER boundaries.

## Dependency audit summary

- **Platform-independent numerical code:** portable dot/Q4/Q8/Q4_1 math,
  quantization, RMSNorm/RoPE/softmax/SwiGLU, GGUF parsing, much tokenizer logic.
- **Gforth-specific:** locals syntax, `Value`/`Defer`, file I/O, `utime`, `libcc`,
  `unix/mmap.fs`, `unix/pthread.fs`, `set-dir`/`get-dir`, shell identity capture.
- **Apple/ARM64-specific:** NEON/SDOT assembly, Darwin `.dylib`/Clang/objdump build
  conventions, libcc ABI bindings, 64-bit cells/pointers.
- **Model/shape-specific:** SmolLM2 dimensions and GGUF Llama assumptions remain in
  model execution and autotuner workloads, not in the backend contract.

Full map: [`dependency-map.md`](dependency-map.md).

## Selective backend loading

The loader separates five activities:

1. **Metadata discovery** — read `backends/catalog.txt` and `backend.meta`; no
   package source executes.
2. **Compatibility** — compare declared architecture, OS, runtime, cell width, and
   dependencies with the measured target.
3. **Explicit source loading** — only a compatible package's `backend.fs` is
   included, and only when requested or chosen as the compatible built-in.
4. **Registration** — package source registers candidates; it does not activate
   them.
5. **Validation/selection/activation** — autotuner or caller validates, measures,
   and explicitly applies through existing DEFER boundaries.

Observed outcomes:

- Catalog has 4 packages; Apple ARM64 and portable are compatible here;
  incompatible-x86 is **not** compatible.
- Loading incompatible-x86 returns false, registers 0 candidates, and does **not**
  create `build/backend-incompatible-executed.flag` or print its entry-point marker.
- Portable-only load registers 5 candidates and executes Q4_0/Q8_0/Q4_1/quantizer
  paths with `FORTHBRAIN_LIBDIR` unset (no native libraries).
- Apple package registers 16 candidates; autotuner default inventory returns to
  21 candidates including 5 worker-policy entries.
- After loading the independent example, the autotuner sees 22 candidates.

## Independently supplied backend

`examples/backends/example-q4-rowloop/` provides one valid Q4_0 × Q8_0 GEMV
candidate through the documented registration interface. It is outside the
built-in directories and does not edit core source.

Measured in the focused test:

- discovered: yes (`example.q4.rowloop`);
- validated: yes;
- benchmarked: 2,593 µs (combined representative Q4 workload);
- selected: no (the existing fused4 candidate measured 23 µs);
- package load marker observed; candidate rejected by measured selection despite
  being valid.

This demonstrates that the autotuner no longer needs hardcoded knowledge of every
implementation; it imports registered candidates by operation ID.

## Autotuner integration and profile stability

- `at-register-defaults` now imports candidates from the backend registry by
  operation ID (`gemv.q4_0.q8_0`, etc.).
- Worker counts remain a bounded execution policy, not a hardware numerical
  backend.
- Profiles now store **stable candidate IDs** (for example `apple.q4.fused4`),
  contract version, hardware/Brain identity, and never execution tokens/pointers.
- Legacy Experiment 009 word-name profiles still load and map to stable IDs
  (`gemv-q4-q8-forth-fused4` → `apple.q4.fused4`).
- Unknown/unavailable candidate IDs are rejected; profiles cannot activate an
  implementation that is not loaded/validated.
- Applying a profile still preserves user-defined transformer/intervention
  bindings and invalidates the KV cache until explicit reset.

## Optional autotuner

`tests/backend-no-autotune.fs` loads only `src/backends.fs`, explicitly loads the
Apple package, applies static selectors, and runs cached prefill/decode. It verifies
that `at-tune` is absent. No optimizer or benchmark harness is required.

This is the current-target demonstration of the constrained-target shape: minimal
core + one compatible runtime/backend + preselected configuration.

## Tests and performance

- Focused backend modularity: **5/5 passed**.
- Combined focused + existing regressions: **18/18 passed**, no tolerances relaxed
  (backend modularity, autotune, Q8_1 boundary, portable selector/cache, activation
  probe, KV cache, transformer block, Q4_1/Q8_1, native quantizers).
- All **330** previous archive files at the starting commit are unchanged
  (manifest SHA-256 `7622e7db208aa89998774807b30553d17a7d30a8a84cb2fc34835ef7f0f07dff`).
- Apple backend load adds **~20.8 ms** startup overhead (median 7 runs, including
  Gforth compilation of model/native bindings and registration) over loading the
  catalog alone.
- Static native inference without autotune: prefill **50,707 µs**, decode
  **26,602 µs**, total **77,309 µs**, versus 009's 51,528 / 26,866 / 78,394 µs —
  a ~1% difference consistent with run noise, not a meaningful regression.
- Portable-only operation requires no native library.

Full data: [`performance-results.json`](performance-results.json),
[`candidate-discovery-results.json`](candidate-discovery-results.json),
[`correctness-results.json`](correctness-results.json).

## Package conventions

A package contains non-executable `backend.meta`, executable `backend.fs`, and
optionally README/tests/LICENSE. Metadata declares id, version, arch/OS/runtime,
cell width, ABI/capabilities, dependency sources, marker word, license, source,
and provided operation IDs. A package may supply one operation or several; it does
not need an entire inference backend.

See [`package-format.md`](package-format.md), [`backend-contract.md`](backend-contract.md),
and [`docs/backends.md`](../../docs/backends.md).

## Portability roadmap (not support claims)

A realistic first port is Raspberry Pi 5 with Gforth/Linux: portable numerical
code and ARM64 instruction sequences are candidates for reuse, but Linux ELF/`.so`
bindings, libcc declarations, build/linker rules, mmap/file adapters, worker
scheduling, hardware identity, and profiles all need real work and re-validation.
A zeptoforth port would face 32-bit cells, different/no FP facilities, severe memory
limits, no desktop mmap/filesystem, allocation constraints, native-generation
differences, and threading differences; a reduced small-network core is the
realistic first target, not full SmolLM2 inference.

Details: [`portability-roadmap.md`](portability-roadmap.md). **No Raspberry Pi or
zeptoforth compatibility is claimed.**

## Limitations

- Complete model execution still depends on Gforth/libcc/POSIX/Apple ARM64 because
  `model-forward.fs` requires `model-native.fs` and `kv-cache.fs` requires the
  model. The backend layer does not yet make the full neural core runtime-neutral.
- The Apple package is a registration wrapper around existing code, not a new
  portable implementation.
- The catalog is a local data index; no remote install/download/marketplace.
- Autotuner selection remains isolated-kernel based; 009A intentionally did not
  change the optimization objective.
- Only Apple M3 Max + SmolLM2-135M was executed.

## Preserved negative result

The 009 selected profile was not improved, hidden, or rewritten. It remains
20.5% slower than the static native default on the 009 independent workload. 009A
adds the modular structure needed for a future composed-workload selector with
incumbent retention.

**Model used:** `openrouter/deepseek/deepseek-v4.1-flash-1017`. No Anthropic models.
No push or publication.
