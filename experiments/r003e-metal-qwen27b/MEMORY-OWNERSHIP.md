# R003.E Milestone 2 — Unified Memory & GPU Weight Ownership Assessment

Source data: [`evidence/memory-ownership.json`](evidence/memory-ownership.json) and `evidence/mem-*.log` (collected by [`tools/measure_memory.py`](tools/measure_memory.py) using macOS `/usr/bin/time -l` and `MTLDevice.currentAllocatedSize`).

## Why `copy` Mode Does Not Scale Well to 27B

In R003.D.3 (`copy` mode), every accelerated Q8_0 tensor is copied once from the read-only GGUF `mmap` into a separate `MTLResourceStorageModeShared` buffer:
- On **0.8B** (`1.10 GiB` file), that adds `374,341,632` B (`357.0 MiB`) of copied weights (`+372.16 MiB` peak RSS vs `native`, `48.3 ms` copy time).
- On **27B** (`29.30 GiB` file), that would allocate a second **`24,624,660,480` B (`22.934 GiB`)** anonymous copy on top of the `29.30 GiB` mapped file (combined ~`52.9 GiB` before host swap pressure).

## Safe Zero-Copy `mmap` Wrapping (`nocopy`, Default in R003.E)

`fbm_buffer_wrap_nocopy` in [`metal/bridge.m`](metal/bridge.m) wraps the existing `PROT_READ | MAP_PRIVATE` GGUF mapping once via `[device newBufferWithBytesNoCopy:ptr length:aligned_len options:MTLResourceStorageModeShared|... deallocator:nil]`.

All safety requirements verified:
- **Page alignment & bounds:** enforces `ptr % getpagesize() == 0` (16 KiB on Apple Silicon), overflow-checked `aligned_len`, and `aligned_len <= device.maxBufferLength` (`86,586,540,032` B on M3 Max).
- **Offset alignment:** every Q8_0 projection in both 0.8B and 27B satisfies `file_off % 64 == 0`; `mt-resolve-weight` checks bounds and 4-byte alignment before returning `(mt-mapped-buf, offset)`.
- **Lifetime ordering:** `src/brain.fs` defines `Defer brain-before-unmap` invoked strictly before `munmap()` in `brain-unmap-close`. `mt-before-brain-unmap` drains any open/committed command group, releases `mt-mapped-buf`, and releases any copy-cache buffers before unmapping.
- **Validation:** tested with `MTL_DEBUG_LAYER=1` on both 0.8B and 27B (`evidence/lifecycle-27b-debug.log`): **zero Metal API validation warnings/errors**, `live_bufs=3` (input scratch + output scratch + 1 wrapped mmap buffer), `live_grps=0` after every op, `live_bufs=0` after close.
- **Fallback:** `FORTHBRAIN_METAL_WEIGHT_MODE=copy` preserves the R003.D.3 copy-cache path for comparison and diagnostics.

## Measured Memory Breakdown (Separate Metrics — Do Not Conflate)

| Run | File Size (B) | Mapped No-Copy (B) | Copied GPU Weights (B) | `MTLDevice.currentAllocatedSize` (B) | Whole-Process Peak RSS (MiB) | Peak Memory Footprint (MiB) | Load (ms) | Weight Copy (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `08b-native` (`ctx=2048, B=8`) | 1,186,443,520 | 0 | 0 | 0 | 1,187.34 | 54.80 | 88.1 | 0.0 |
| `08b-metal-copy` (`ctx=2048, B=16`) | 1,186,443,520 | 0 | 374,341,632 | 379,535,360 | 1,559.50 | 581.99 | 105.5 | 48.3 |
| `08b-metal-nocopy` (`ctx=2048, B=16`) | 1,186,443,520 | 1,186,447,360 | 0 | 1,191,641,088 | 831.38 | 985.19 | 104.2 | 0.0 |
| `27b-native` (`ctx=4096, B=8`) | 31,457,991,680 | 0 | 0 | 0 | 28,360.55 | 203.38 | 218.0 | 0.0 |
| `27b-metal-nocopy` (`ctx=4096, B=16`) | 31,457,991,680 | 31,458,000,896 | 0 | 31,463,194,624 | 4,887.47 | 5,043.73 | 252.3 | 0.0 |

### Critical Accounting Note on macOS Unified Memory RSS

> **Do NOT interpret `28,360.55 MiB` (CPU) vs `4,887.47 MiB` (Metal no-copy) as a 23 GiB reduction in physical RAM usage!**  
> On macOS, `/usr/bin/time -l` `maximum resident set size` (`ru_maxrss`) only counts CPU-faulted pages. In `27b-metal-nocopy`, the `24.62 GB` of Q8_0 weights are accessed solely through the Metal GPU page table (`MTLDevice.currentAllocatedSize = 31,463,194,624` B), so those file-backed pages are resident in unified memory / file cache without appearing in CPU `ru_maxrss`.  
> The **actual physical unified-memory savings** of `nocopy` is eliminating the **`+22.934 GiB` anonymous dirty weight copy** that `copy` mode would allocate (~`30.2 GiB` total active unified working set for `nocopy` vs ~`53.1 GiB` for `copy`).

### Neural State & Scratch (27B, `ctx=4096, B=16`)

| Component | Allocated Bytes | Scope |
|---|---:|---|
| Mutable neural state (`KV` + `DeltaNet` + `conv1d` + token history) | `693,846,016` B (`661.7 MiB`) | Populated: `16` tokens in probe |
| CPU base + block + recurrent scratch | `1,176,640` B (`1.12 MiB`) | Fixed per model |
| CPU batch workspace (`B=16`) | `4,955,136` B (`4.73 MiB`) | Lazily allocated when `B >= 2` |
| GPU input + output scratch (`512 KiB` + `4 MiB`) | `4,718,592` B (`4.50 MiB`) | Persistent shared buffers |

## Host Conditions

- Before probe: `vm.swapusage` `33,770.06M / 34,816.00M` used; `73%` system-wide memory free.
- After probe: no owner-operated services disturbed (`acestep`, `llama-server` port 8081 untouched). Full snapshots archived in `evidence/memory-ownership.json`.

## Recommended Future Memory Improvement

Wrap only the executable 64-layer trunk byte range (or Q8_0 region) rather than the entire `31.46 GB` file (which includes `569 MB` of unused `blk.64.*` MTP tensors and `1.35 GB` of CPU-only `token_embd.weight`), and consider `MTLResidencySet` / explicit residency hints when moving to sustained long-context serving under memory pressure.
