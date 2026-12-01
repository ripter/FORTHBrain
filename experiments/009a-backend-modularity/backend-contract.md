# Minimal Backend Contract (Experiment 009A)

## Operation identifiers and versions

The contract is attached to existing deferred numerical boundaries. Version 1
operation IDs are:

| Operation ID | Boundary | Stack contract |
|---|---|---|
| `gemv.q4_0.q8_0` | `matvec-q4-q8` | `( W x y M K -- )` |
| `gemv.q8_0.q8_0` | `op-matvec-q8_0` | `( W x y M K -- )` |
| `gemv.q4_1.q8_1` | `op-matvec-q4_1` | `( W x y M K -- )` |
| `attn.cached.f32` | `op-attn-cached` | `( Q Kl Vl out pos nh nkv hd sbuf -- )` |
| `quant.q8_0.f32` | `op-quant-q8_0` | `( src-f32 dst-q8_0 n -- )` |
| `quant.q8_1.f32` | `op-quant-q8_1` | `( src-f32 dst-q8_1 n -- )` |

## Candidate descriptor

A registered candidate records:

- stable candidate identifier (for example `apple.q4.fused4`);
- operation identifier and contract version (currently 1);
- required architecture (`arm64`, `x86_64`, `any`, ...);
- runtime/ABI requirements (declared in package metadata: `gforth`, `libcc`,
  `neon`, `sdot`, `forth`, ...);
- supported tensor formats (default `operation-native-format`);
- supported dimensions (operation contract; GEMV requires `K % 32 == 0`);
- alignment (default 1 for byte-addressable block layouts);
- scratch requirements (default 0; caller-owned buffers);
- numerical behavior (operation contract; reduction order may differ);
- execution entry point (an execution token in the loaded source);
- applicable validation method (currently `portable-reference`);
- preference rank used only as a tie-break hint, not a correctness claim;
- package id.

The registry is bounded (64 candidates) and lives in `src/backends.fs`.

## Discovery, compatibility, loading, registration

1. **Discover metadata only.** `backend-catalog-load` reads
   `backends/catalog.txt` and each package's `backend.meta`. No executable
   package source is loaded.
2. **Check compatibility.** Architecture, OS, runtime, cell width, and declared
   dependencies are checked from metadata before any source is loaded.
3. **Load explicitly.** `backend-load <id>` loads only a compatible package.
   Incompatible packages return false without executing their entry point.
4. **Register.** The package source calls `backend-register` for each candidate.
   Registration never changes an active operation.
5. **Validate.** The autotuner or a caller runs the candidate against the
   established portable reference before timing/selection.
6. **Select and activate.** Activation remains an explicit `IS` on an existing
   DEFER boundary or the autotuner's apply path.

## Trust boundary

- Metadata (`backend.meta`, `backends/catalog.txt`) is declarative data and is not
  executed.
- `backend.fs` is executable Forth source and requires trust. It is only loaded
  after compatibility passes and only when explicitly requested or selected as
  the compatible built-in default.
- Optimization profiles are data, not source. They contain stable candidate IDs,
  versions, hardware/Brain identity, and never execution tokens or pointers.

## Applicability and numerical validation

GEMV candidates must use the operation's block layout and satisfy `K % 32 == 0`;
attention candidates must satisfy the Brain's head/KV-head/head-dim relationships.
Shared GQA-3 additionally requires `nh/nkv == 3` and `hd == 64`. Existing
autotuner tolerances are preserved:

- GEMV: `max_abs_error <= max(1e-4, max_abs(reference) * 1e-5)`.
- Cached attention: `max_abs_error <= max(1e-5, max_abs(reference) * 2e-5)`.

The deliberately incorrect test candidate remains isolated to tests, is
benchmarked, fails the gate, and cannot be selected.

## Applying a profile

A profile must resolve every candidate by stable ID/version against the current
registry. Unknown or unavailable candidates are rejected. Applying a profile
updates only the tuned DEFER boundaries; it does not overwrite user-defined
`op-transformer-block`, `op-transformer-block-cached`, or intervention hooks.
KV-cache invalidation and explicit rebuild requirements are unchanged.
