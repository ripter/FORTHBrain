# Experiment 008 — SwiGLU Activation Observation & Intervention Contract (`src/act-probe.fs`)

## 1. Activation Addressing & Layout

- **Site**: SwiGLU feed-forward intermediate activation vector (`tb-ffn-mid`, immediately after `op-silu-mul` and before `ffn_down` projection).
- **Dimensions (`SmolLM2-135M`)**: `30` transformer blocks (`blk in 0..29`) × `1,536` intermediate elements (`elem in 0..1535`) = **`46,080` addressable IEEE binary32 locations**.
- **Observation buffer (`act-obs-buf`)**: `[n_layer=30, d_ff=1536]` contiguous FP32 (`184,320` bytes), allocated once by `act-obs-alloc`, freed by `act-obs-free`, read via `act-obs@ ( blk elem -- ) ( F: -- r )`.
- **Default state**: disabled (`act-installed = 0`, `act-obs-on = 0`, `act-int-on = 0`), adding zero overhead to normal FORTHBrain execution.

## 2. Operations, Token-Position Policies & Interface

| Word / Constant | Stack Effect | Contract |
|---|---|---|
| `ACT-OP-MUL` (`0`), `ACT-OP-ADD` (`1`), `ACT-OP-SET` (`2`) | constants | Multiply element by `val`, add `val`, or replace with `val` (all finite FP64 → FP32). |
| `ACT-POS-ALL` (`0`), `ACT-POS-EXACT` (`1`), `ACT-POS-FROM` (`2`) | constants | Apply at every position, only at `pos == target_pos`, or at `pos >= target_pos`. |
| `act-install` / `act-restore` | `( -- )` | Installs/restores thin wrappers around `op-transformer-block-cached` and `op-silu-mul` (quiescent-guarded; invalidates KV cache). |
| `act-obs-alloc` / `act-obs-free` | `( -- )` | Allocates/frees `184,320`-byte observation buffer. |
| `act-obs-enable` / `act-obs-disable` | `( pos -- )` / `( -- )` | Captures all `30 × 1,536` SwiGLU activations at token position `pos` while preserving model logits bit-identically. |
| `act-int-add` / `act-int-set` | `( blk elem op pol pos -- ) ( F: val -- )` | Validates `blk in [0, 30)`, `elem in [0, 1536)`, valid `op`/`pol`, finite `val` (rejects `NaN`/`±Inf`), registers intervention (up to `ACT-MAX-INTS = 8`), and explicitly invalidates KV cache. |
| `act-int-val!` | `( idx -- ) ( F: val -- )` | Updates intervention scalar value in place (validates finiteness, explicitly calls `kv-invalidate`). |
| `act-int-clear` | `( -- )` | Clears all active interventions and calls `kv-invalidate`. |
| `act-info` | `( -- )` | Prints installed state, observation position, and active interventions. |

## 3. Cache-Aware Policy & Correctness Guarantees

- **Zero weight modification**: operates exclusively on transient `tb-ffn-mid` FP32 scratch; read-only `mmap`'d GGUF weights remain completely untouched.
- **Mutable-state cache invalidation**: because `act-int-val!` mutates a value without changing any execution token, every state-mutating intervention word (`act-int-add`, `act-int-set`, `act-int-val!`, `act-int-clear`, `act-install`, `act-restore`) explicitly calls `kv-invalidate`.
- **Verified bit-exact invariants (`intervention-correctness-results.json`)**:
  - Observation alone, identity `MUL 1.0`, and `act-restore` reproduce baseline logits **`max_abs = 0.0` (bit-for-bit)**.
  - `MUL 0.0`, `ADD +2.0`, `SET -1.5`, and `ACT-POS-ALL` match independent Python oracle **`max_abs = 0.0`** on all `46,080` activations and all `49,152` logits while leaving all other `1,535` elements in the target block and all earlier blocks completely untouched.
