# Experiment 005 — Verified GGUF v3 Binary Format Specification

All format details below were verified directly against pinned `llama.cpp` / GGML commit `fe14cad51bbfb3f1cc8d9cfd9d70e98a123743d3` (`build/pinned-ggml-source/ggml/include/gguf.h`, `ggml/include/ggml.h`, `ggml/src/gguf.cpp`) and confirmed against 5 real GGUF files (`5.7 MiB` to `27.7 GiB`).

## 1. File Header (24 Bytes, Little-Endian)

| Offset | Size | Type | Meaning | Validation in `src/gguf.fs` |
|---:|---:|---|---|---|
| `0` | `4` | `char[4]` | Magic `"GGUF"` (`0x46554747` LE) | Exact byte equality; reject otherwise |
| `4` | `4` | `uint32_t` | Format version | Must equal `3`; explicitly rejects `0x03000000` (big-endian v3) and versions `!= 3` |
| `8` | `8` | `int64_t` | `n_tensors` | `0 <= n_tensors <= 1,048,576` |
| `16` | `8` | `int64_t` | `n_kv` | `0 <= n_kv <= 1,048,576` |

Pre-allocation sanity check: `n_kv * 12 + n_tensors * 24 <= file_size - 24` (overflow-checked) before any heap allocation.

## 2. String Representation

`struct gguf_str`: `uint64_t len` followed by `len` raw UTF-8 bytes with **no NUL terminator**.
- `src/gguf.fs` caps any single string at `16 MiB` (`GGUF-MAX-STR-LEN`) and checks `len <= remaining_bytes` using unsigned `u>` before advancing the cursor. Zero heap copy: strings stay directly inside the read-only `mmap`.

## 3. Metadata Key-Value Pairs (`n_kv` entries)

Each KV pair consists of:
1. `key`: `gguf_str` (non-empty; duplicate keys rejected, matching `gguf.cpp` lines 571–578).
2. `value_type`: `uint32_t` (`enum gguf_type`, `0..12`).
3. `value` payload:

| ID | `gguf_type` | Payload Encoding | Fixed Size |
|---:|---|---|---:|
| `0` | `UINT8` | `uint8_t` | `1 B` |
| `1` | `INT8` | `int8_t` | `1 B` |
| `2` | `UINT16` | `uint16_t` LE | `2 B` |
| `3` | `INT16` | `int16_t` LE | `2 B` |
| `4` | `UINT32` | `uint32_t` LE | `4 B` |
| `5` | `INT32` | `int32_t` LE | `4 B` |
| `6` | `FLOAT32` | IEEE binary32 LE | `4 B` |
| `7` | `BOOL` | `int8_t` (`0` = false, non-zero = true) | `1 B` |
| `8` | `STRING` | `gguf_str` | `8 + len` |
| `9` | `ARRAY` | `uint32_t elem_type` (`0..12`, `!= 9`), `uint64_t len`, then `len` elements | variable |
| `10` | `UINT64` | `uint64_t` LE | `8 B` |
| `11` | `INT64` | `int64_t` LE | `8 B` |
| `12` | `FLOAT64` | IEEE binary64 LE | `8 B` |

- Nested arrays (`elem_type == 9`) are rejected (matching `gguf.cpp` line 606).
- Large arrays (e.g., `tokenizer.ggml.tokens` with `49,152`–`248,320` strings) are scanned in place without copying or allocating per-element heap strings; `brain-kv-arr-str` reads elements directly out of the mapped file.

## 4. Alignment (`general.alignment`) and Tensor Data Section

- Default alignment: **`32` bytes** (`GGUF_DEFAULT_ALIGNMENT`).
- If metadata key `"general.alignment"` is present: must be `GGUF_TYPE_UINT32` and a non-zero power of 2 (`align > 0 && (align & (align - 1)) == 0`).
- **Critical GGUF v3 padding rule** (`gguf.h` line 96, `gguf.cpp` line 781):
  - When `n_tensors > 0`: `data_offset = align_up(end_of_tensor_dir, alignment)`.
  - When `n_tensors == 0` (e.g., vocab-only files such as `ggml-vocab-qwen2.gguf`): `data_offset = end_of_tensor_dir` (no trailing alignment padding required).

## 5. Tensor Directory Entries (`n_tensors` entries)

Each tensor entry consists of:
1. `name`: `gguf_str` (`1 <= len < 64`, `GGML_MAX_NAME = 64`; duplicates rejected).
2. `n_dims`: `uint32_t` (`1 <= n_dims <= 4`, `GGML_MAX_DIMS = 4`).
3. `ne[0 .. n_dims-1]`: `n_dims` signed `int64_t` dimensions (all `> 0`; unused trailing dims default to `1`; product overflow-checked against `INT64_MAX`).
4. `type`: `int32_t` (`enum ggml_type`, `0..43`; removed/unknown types with `blck_size == 0` rejected).
5. `rel_offset`: `uint64_t` byte offset relative to `data_offset` (validated: `rel_offset % alignment == 0`, `data_offset + rel_offset + nbytes <= file_size`, overflow-checked).

## 6. Version Differences Note

GGUF v1 (32-bit string/array lengths, legacy) and v2 (pre-v3 endianness/padding conventions) are explicitly rejected by `src/gguf.fs`; all 25 inspected real local `.gguf` files use little-endian GGUF version 3.
