# Experiment 005 — Minimal Brain Interface (`src/brain.fs`)

`src/brain.fs` provides a small, explicit Forth interface over a single open, read-only memory-mapped GGUF Brain (no object system, no Brainware packaging, no model-architecture execution).

## 1. Ownership and Lifetime Policy

- **Single open Brain**: enforced explicitly by `brain-is-open`. Calling `brain-open` while a Brain is already open throws an exception; close the active Brain first with `brain-close`.
- **Quiescent-boundary enforcement**: both `brain-open` and `brain-close` check `?matvec-quiescent` (`pool-busy @ = 0`) and throw if a parallel worker operation is active.
- **Pointer lifetime**: pointers returned by `brain-kv-str`, `brain-kv-arr-str`, `brain-tensor-name`, and `brain-tensor-data` point directly into the read-only `mmap` region and become **immediately invalid** after `brain-close`. Callers and workers must not retain tensor pointers across `brain-close`.
- **Error cleanup**: if `gguf-parse-mapped` fails on a malformed file, `brain-open` unmaps the file, closes the descriptor, frees any partial descriptor tables, leaves `brain-open? = false`, and re-throws the exception.

## 2. Public Forth Words and Stack Effects

### Lifecycle & Diagnostics
- `brain-open ( c-addr u -- )`: open file read-only, `mmap` read-only (`PROT_READ`, `MAP_PRIVATE`), parse & validate GGUF v3 header, metadata, and tensor directory.
- `brain-close ( -- )`: verify quiescent boundary, `munmap`, close fd, free descriptor tables, mark closed.
- `brain-open? ( -- flag )`: true if a Brain is currently open.
- `brain-info ( -- )`: print file path, file size, version, alignment, `data_off`, `n_kv`, `n_tensors`, load timings (`open_us`, `meta_us`, `tdir_us`), `general.architecture`, and `general.name`.
- `brain-path ( -- c-addr u )`, `brain-file-size ( -- u )`, `brain-version ( -- u )`, `brain-alignment ( -- u )`, `brain-data-off ( -- u )`, `brain-n-kv ( -- u )`, `brain-n-tensors ( -- u )`.

### Metadata Inspection
- `brain-kv-find ( c-addr u -- idx | -1 )`: locate metadata key by exact name (`-1` if absent).
- `brain-kv-key ( idx -- c-addr u )`: return key string view.
- `brain-kv-type ( idx -- u )`: return `enum gguf_type` ID (`0..12`).
- Typed accessors (throw on type mismatch):
  - `brain-kv-u8 ( idx -- u )`, `brain-kv-i8 ( idx -- n )`, `brain-kv-u16 ( idx -- u )`, `brain-kv-i16 ( idx -- n )`
  - `brain-kv-u32 ( idx -- u )`, `brain-kv-i32 ( idx -- n )`, `brain-kv-u64 ( idx -- u )`, `brain-kv-i64 ( idx -- n )`
  - `brain-kv-bool ( idx -- flag )`, `brain-kv-str ( idx -- c-addr u )`
  - `brain-kv-f32 ( idx -- ) ( F: -- r )`, `brain-kv-f64 ( idx -- ) ( F: -- r )`
- Array accessors:
  - `brain-kv-arr-type ( idx -- u )`, `brain-kv-arr-len ( idx -- u )`
  - `brain-kv-arr-str ( idx elem-i -- c-addr u )` (zero-copy direct read from `mmap`)
- `brain-list-kv ( -- )`: enumerate all metadata keys, types, and representative scalar/array summaries.

### Tensor Directory & Bounded Data Views
- `brain-tensor-find ( c-addr u -- tid | -1 )`: locate tensor by exact name (`-1` if absent).
- `brain-tensor-name ( tid -- c-addr u )`, `brain-tensor-ndims ( tid -- u )`, `brain-tensor-ne ( tid dim -- n )`.
- `brain-tensor-type ( tid -- u )`, `brain-tensor-type-name ( tid -- c-addr u )`.
- `brain-tensor-offset ( tid -- u )` (relative to `data_off`), `brain-tensor-file-off ( tid -- u )` (absolute file offset).
- `brain-tensor-nelems ( tid -- u )`, `brain-tensor-nbytes ( tid -- u )`, `brain-tensor-exec? ( tid -- flag )`.
- `brain-tensor-data ( tid -- addr nbytes )`: bounded read-only mapped byte view `(base + data_off + rel_offset, nbytes)`.
- `brain-tensor-info ( tid -- )`, `brain-list-tensors ( -- )`.

### Real Tensor Execution
- `brain-matvec-q4-q8 ( tid x y -- )`: verifies `tid brain-tensor-exec?` (2D `Q4_0`, `K = ne[0] % 32 == 0`, `M = ne[1]`), extracts the mapped read-only weight address, and invokes the late-bound replaceable `matvec-q4-q8 ( W x y M K -- )` directly on the mapped bytes with zero weight copy. Rejects non-executable tensors (e.g., `Q4_1`, `Q6_K`, `Q8_0`, `F32`, or 1D/3D tensors) cleanly.
