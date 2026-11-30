# Experiment 005 — Read-Only Memory Mapping & Safety Semantics

## 1. Mechanism (Zero Custom C Code)

`src/brain.fs` uses Gforth 1.0.2's installed POSIX memory-mapping binding (`unix/mmap.fs` and `unix/libc.fs`):

```forth
0 fsize PROT_READ MAP_PRIVATE brain-fd @ fileno 0 mmap
```

- **Protection**: `PROT_READ` strictly read-only. Any accidental write to mapped tensor bytes triggers a hardware protection fault (`SIGBUS`/`SIGSEGV`) rather than silently corrupting the model file.
- **Sharing**: `MAP_PRIVATE` (copy-on-write private mapping; with `PROT_READ` it shares clean OS page-cache pages directly without modifying disk).
- **Page alignment**: macOS ARM64 uses `16 KiB` (`16,384`-byte) VM pages. `mmap` with file offset `0` returns a `16 KiB`-aligned base address; tensor offsets inside the file are aligned to `general.alignment` (`32` bytes default), which our Forth NEON `ldur` kernels handle with zero alignment penalty (measured: `16.39 µs` mapped vs `16.34 µs` 64B-aligned heap copy on `blk.0.ffn_gate.weight`).

## 2. File Descriptor & Mapping Lifetime

- `brain-open` opens `brain-fd` (`r/o`), queries `file-size`, calls `mmap`, and keeps both `brain-fd` and `brain-map-addr` valid until `brain-close` (or error cleanup in `brain-unmap-close`).
- `brain-close` verifies `?matvec-quiescent` (`pool-busy @ = 0`), executes `munmap(brain-map-addr, brain-map-size)`, closes `brain-fd`, frees the KV and tensor descriptor tables, and zeros all stored pointers.
- Parallel workers share read-only access to the mapped weight address during `pool-gemv`, completing their synchronization barrier and releasing `pool-busy` before `pool-gemv` returns and before `brain-close` is permitted.

## 3. Virtual Address Space vs. Resident Memory (Measured)

On Apple M3 Max (`128 GB` unified memory), mapping a multi-gigabyte model reserves virtual address space without reading weight pages into physical RAM until accessed:

| Model File | Mapped VA Size | Pure-Forth Heap Descriptors | Peak Process RSS (Open + Parse + Close) | Minor Faults | Major Faults |
|---|---:|---:|---:|---:|---:|
| `SmolLM2-135M-Instruct-Q4_0.gguf` | `87.6 MiB` | `28.2 KiB` | `12.4 MiB` | `1,168` | `9` |
| `Qwen3.8-27B-mmproj-BF16.gguf` | `888.0 MiB` | `34.0 KiB` | `10.8 MiB` | `1,071` | `9` |
| `local-sample-q6_k.gguf` | `27,193.2 MiB` | `73.1 KiB` | `20.4 MiB` | `1,684` | `9` |
| `local-sample-q8_0.gguf` | `27,701.5 MiB` | `86.1 KiB` | `20.4 MiB` | `1,685` | `9` |

- Opening and parsing a **27.7 GiB** model used only **`86.1 KiB`** of Forth heap descriptors and **`20.4 MiB`** total process RSS (header + metadata + Gforth runtime), faulting in zero weight pages!
- **First-access caveat**: In fresh processes on an OS-page-cache-warm file, the first `brain-matvec-q4-q8` call on `blk.0.ffn_gate.weight` (`497.7 KiB`) took `42 µs` (populating page-table entries via minor faults) vs `15–16.4 µs` on subsequent calls. Cold-disk timings were not forced (no disruptive cache flushing).

## 4. Documented Limitations & File-Truncation Hazard

- **External file modification/truncation**: Model files are assumed **immutable** while open. On POSIX/macOS, if an external process truncates a file while it is `mmap`'d, accessing pages beyond the new EOF raises `SIGBUS` — Gforth does not install a recoverable `SIGBUS` handler for arbitrary mapped reads.
- **Single-controller lifetime discipline**: Checking `pool-busy` enforces quiescent close within FORTHBrain's single-controller model, but does **not** constitute general reference-counted multi-owner lifetime management. Callers must never dereference previously returned `brain-tensor-data` addresses after `brain-close`.
