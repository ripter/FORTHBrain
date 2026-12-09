# 010C.2.R — Context Capacity Contract Verification

Independent verification of the dynamic-context contract at commit
`9034adb6d423b924353e60c30b7811d1bd31f496`.

Reproduced by `evidence/context-contract-smol.fs` and
`evidence/context-contract-qwen.fs` (logs
`evidence/log-context-contract-smol.txt`, `evidence/log-context-contract-qwen.txt`).

> The engine enforces **one architecture per process**
> (`"arch: one architecture per process; restart to load a different Brain"`,
> `src/model-load.fs`), so the SmolLM2 and Qwen halves of this verification run
> as two separate processes.

## 1. The five distinct quantities

The contract distinguishes five different numbers. Verified values:

| model | advertised model context (GGUF metadata) | implemented maximum (`arch-max-context`) | requested capacity | allocated capacity (`fb-context-capacity`) | populated context (`fb-context-used`) |
|---|---|---|---|---|---|
| SmolLM2-135M | 8 192 | **4 096** | 512 | 512 | 0 |
| SmolLM2-135M | 8 192 | **4 096** | 4 096 | 4 096 | 0 |
| Qwen3.5-0.8B | 262 144 | **32 768** | 8 192 | 8 192 | 0 |
| Qwen3.5-0.8B | 262 144 | **32 768** | 32 768 | 32 768 | 0 |
| Qwen3.8-27B (long-position probe) | 262 144 | **32 768** | 8 192 | 8 192 | 4 113 |

The implemented maximum is strictly below the advertised metadata context for
both architectures, exactly as the contract requires. `arch-max-context` is
defined as `min(GGUF metadata context_length, architecture ceiling)`
(`architectures/qwen35/arch.fs`, `architectures/smollm2/arch.fs`).

## 2. Supported ceilings

| model | ceiling | constant | verified |
|---|---|---|---|
| SmolLM2-135M | **4096** | `SMOLLM2-MAX-CONTEXT` | allocated 512 and 4096; 4097 rejected |
| Qwen3.5-0.8B | **32768** | `Q35-MAX-CONTEXT` | allocated 8192 and 32768; 32769 rejected |
| Qwen3.8-27B | **32768** | `Q35-MAX-CONTEXT` | allocated 8192 (long-position probe) |
| test fixture | 16 | `fixture-arch-max-context` | by inspection |

No ceiling was increased during this review.

## 3. Rejection accuracy

| request | result | diagnostic |
|---|---|---|
| SmolLM2 @ 4097 | rejected | `cgen: max-seq must be in [1, 4096]` |
| Qwen3.5-0.8B @ 32769 | rejected | `cgen: max-seq must be in [1, 32768]` |
| cgen zero capacity | rejected | `cgen: max-seq must be positive` |
| `q35m-alloc` 300 000 (> metadata 262 144) | rejected | `q35m: max-seq exceeds model context_length` |
| server `--context` > 32768 | rejected | `server: context capacity must be in [1, 32768]` |
| CLI `/context` > 32768 | rejected | `/context capacity must be in [1, 32768]` |

All six diagnostics were observed verbatim in this review.

Note on message selection: `cgen-check-max-seq` picks a range-specific message
only when `arch-max-context` equals 4096, 32768 or 16; any other architecture
ceiling falls through to the generic
`"cgen: max-seq exceeds architecture capacity"`. The generic message is still
accurate, so this is a cosmetic limitation rather than an incorrect rejection.

## 4. Consistency across the four interfaces

| interface | enforced ceiling | verified |
|---|---|---|
| engine (`cgen-check-max-seq` via `fb-load`) | `arch-max-context` | yes — 4096 / 32768 / metadata bound |
| architecture-specific allocation (`q35m-alloc`) | `q35m-context-v` (metadata) | yes — 300 000 rejected |
| interactive CLI (`tools/cli/cli.fs`) | `CGEN-MAX-CONTEXT` pre-check, then `fb-load` | yes — `/context 32769` rejected; `cli-context` prints `capacity`, `max_supported`, `model_metadata` |
| standalone server (`tools/server/api.fs`) | `CGEN-MAX-CONTEXT` pre-check, then `fb-load` | yes — banner prints `context capacity: 4096  (max supported: 32768 , model metadata: 262144 )`; `/health` exposes `model_metadata`, `allocated_capacity`, `max_supported`, `used` |

Layering note: the server and CLI pre-validate against the global
`CGEN-MAX-CONTEXT = 32768` and then delegate to `fb-load`, which enforces the
per-architecture `arch-max-context`. A `--context 8192 --model smollm2` request
therefore passes the syntax check and is rejected by the architecture with
`cgen: max-seq must be in [1, 4096]`. The effective ceiling is correct at every
layer; only the layer that emits the diagnostic differs.

## 5. Allocation arithmetic and resource ownership

Verified exactness of the KV allocation formula
(`src/qwen35-block.fs: q35-alloc-inner`):

```
q35-kv-mem = n_full × cap × dim × 4 × 2      (K + V, all full-attention blocks)
           + cap × 8                          (q35-pos-base)
           + cap × 4                          (q35-scores)
```

At Qwen3.5-0.8B, `cap = 4096`, `n_full = 6`, `dim = 512`:

```
6 × 4096 × 512 × 4 × 2 + 4096 × 8 + 4096 × 4 = 100 712 448
```

measured `q35-kv-mem-bytes` = **100 712 448** — exact match.

Checked arithmetic (`q35-checked+` / `q35-checked*`) throws
`"q35: allocation size overflow"` on negative operands, on addition wraparound,
and on multiplication that would exceed `Q35-MAX-CELL`.

Engine working-set growth with capacity (Qwen3.5-0.8B, `fb-model-bytes`):

```
1024 → 45 395 968
4096 → 120 954 880
8192 → 221 700 096
```

## 6. Failed-allocation recovery

Two distinct layers, both verified:

* **`cgen-alloc` / `q35m-alloc` (live state preserved).** The capacity
  validation runs **before** any free, so a rejected capacity leaves the loaded
  model, the allocated capacity and the KV state untouched. Verified in
  **C3** (`32769` and `0` rejected with `fb-loaded?` true and
  `fb-context-capacity` still 512) and **C4** (`q35m-alloc 300000` rejected with
  capacity still 1024).
* **`fb-load` (engine left unloaded, recoverable).** `(fb-open)` closes any
  loaded Brain first, so a rejected `fb-load` leaves `fb-loaded? = false`.
  Verified in **C1**/**C2**; a subsequent valid load succeeds and reports the
  requested capacity. This is the documented 010C.2 behavior
  (`"failed qwen08 load leaves unloaded"`).

An allocation failure *inside* `q35m-alloc-inner` still frees the model
(`cap ['] q35m-alloc-inner catch ?dup if q35m-free nip throw then`), so the
engine requires an explicit re-allocation. That path is unchanged from before
010C.2 and was not exercised here (it requires an actual OOM).

## 7. Conclusion

The dynamic-context contract is consistent across the engine, architecture,
CLI and server interfaces. Advertised model context, implemented maximum,
requested capacity, allocated capacity and populated context are all distinct
and correctly reported. The supported ceilings (SmolLM2 4096, Qwen 32768) are
enforced with accurate diagnostics, unsupported capacities are rejected without
corrupting live state, and the allocation arithmetic is exact.
