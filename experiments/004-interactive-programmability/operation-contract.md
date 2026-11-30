# Experiment 004 — Replaceable Operation Contract (`matvec-q4-q8`)

## 1. Public Operation

Defined in [`src/interactive-gemv.fs`](../../src/interactive-gemv.fs) using Standard Forth 2012 deferred words (`DEFER`, `IS`, `ACTION-OF`):

```forth
Defer matvec-q4-q8   ( W x y M K -- )
```

- **`W`**: address of contiguous row-major `block_q4_0` weight matrix (`M × (K/32) × 18` bytes, read-only).
- **`x`**: address of contiguous shared `block_q8_0` activation vector (`(K/32) × 34` bytes, read-only).
- **`y`**: address of contiguous `M`-element IEEE binary32 (`float`) output vector (`4 * M` bytes, written; must not alias `W` or `x`).
- **`M`**: row count (`M >= 0`, arbitrary). `M == 0` performs no writes.
- **`K`**: logical elements per row (`K >= 0`, `K % 32 == 0`). `K == 0` writes `+0.0f` to `y[0..M-1]`.
- **Default binding**: `' gemv-q4-q8-forth-fused4`.

Because `matvec-q4-q8` is late-bound (`Defer`), any Forth word compiled against `matvec-q4-q8` automatically invokes whichever implementation is currently bound — including user-defined operations compiled *after* the caller — without recompiling the caller or restarting Gforth. By contrast, ordinary Forth colon redefinition (`: foo ... ;`) is early-bound and does not affect previously compiled callers.

## 2. Built-In Compatible Implementations

All existing Experiment 003 and 003A implementations satisfy `( W x y M K -- )` directly without modifying any numerical kernel:

| Execution Token (`xt`) | Behavior | Precision |
|---|---|---|
| `' gemv-q4-q8-scalar` | Portable scalar Forth (`src/gemv-q4_0-q8_0.fs`) | FP64 accum → FP32 store |
| `' gemv-q4-q8-opt` | Optimized ordinary Forth (`src/gemv-q4_0-q8_0.fs`) | FP64 accum → FP32 store |
| `' gemv-q4-q8-forth-orch` | Ordinary Forth loop calling Exp 002 native dot (`libcc`) | FP32 NEON+SDOT |
| `' gemv-q4-q8-forth-rowloop` | Forth-authored ARM64 single-row native loop | FP32 NEON+SDOT |
| `' gemv-q4-q8-forth-fused2` | Forth-authored ARM64 2-row fused native kernel | FP32 NEON+SDOT |
| `' gemv-q4-q8-forth-fused4` | Forth-authored ARM64 4-row fused native kernel (default) | FP32 NEON+SDOT |
| `' pool-gemv` | Exp 003A pure-Forth persistent worker pool (`src/parallel-gemv-q4_0-q8_0.fs`) | FP32 NEON+SDOT (or substituted Forth word) |

## 3. Selection, Inspection, Restoration, and Scoped Recovery API

| Word | Stack Effect | Semantics |
|---|---|---|
| `matvec-use` | `( xt -- )` | Verifies quiescent boundary (`pool-busy @ = 0`) and non-null `xt`, pushes current XT onto 16-deep undo stack `mv-stack`, binds `xt is matvec-q4-q8`. |
| `matvec-current` | `( -- xt )` | Returns currently bound execution token (`action-of matvec-q4-q8`). |
| `matvec-info` | `( -- )` | Prints current implementation name (via `>name name>string`, handling `:noname`), undo-stack depth, and parallel pool status (`pool-info`). |
| `matvec-restore` | `( -- )` | Verifies quiescent boundary, pops previous XT from `mv-stack` and restores `matvec-q4-q8` (falls back to default `fused4` if stack is empty). |
| `matvec-reset` | `( -- )` | Verifies quiescent boundary, clears `mv-stack`, restores default `' gemv-q4-q8-forth-fused4`. |
| `with-matvec` | `( W x y M K xt -- )` | Installs `xt` via `matvec-use`, runs `matvec-q4-q8` under `catch`, guarantees `matvec-restore` even on exception, then re-throws any exception. |
| `matvec-parallel-on` | `( nw -- )` | Verifies quiescent boundary, starts persistent `nw`-worker Forth pool (`spin = 5000`), binds `' pool-gemv` via `matvec-use`. |
| `matvec-parallel-kernel` | `( xt -- )` | Verifies quiescent boundary & non-null `xt`, updates parallel worker kernel via `pool-set-kernel` (which prewarms `libcc` on the main thread). |
| `matvec-parallel-off` | `( -- )` | Verifies quiescent boundary, destroys worker pool cleanly (`pool-destroy`), restores `matvec-q4-q8` if bound to `pool-gemv`. |

## 4. Safe Wrapper Composition Pattern (Avoiding Recursion Hazards)

A naive wrapper that invokes `matvec-q4-q8` directly after binding itself to `matvec-q4-q8` causes **infinite self-recursion** (return-stack overflow). Safe wrappers capture the underlying XT **before** installing themselves:

```forth
0 Value my-next
: my-wrapper ( W x y M K -- )
  \ pre-hook ...
  my-next execute   \ calls captured underlying XT, NEVER `matvec-q4-q8` directly
  \ post-hook ... ;

matvec-current to my-next
' my-wrapper matvec-use
```

This pattern requires zero plugin hooks, composes cleanly to arbitrary depth (`wrap-count -> wrap-stats -> wrap-check-finite -> wrap-inspect -> gemv-q4-q8-forth-fused4`), and unwinds cleanly via `matvec-restore` or `matvec-reset`.
