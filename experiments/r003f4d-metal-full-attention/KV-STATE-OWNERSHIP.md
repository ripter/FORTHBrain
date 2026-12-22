# R003.F.4D — Persistent KV-Cache State Ownership

## 1. Layout and allocation

Graph=4 adds one `g4-ctx` per independent execution context in
`forth/metal-full-attention.fs`. A context owns **six Metal buffers** (no
hidden global attention/KV state):

| Buffer | Shape / bytes at capacity `cap` | Purpose |
|---|---:|---|
| KV-K, KV-V | each `n_full * cap * (n_kv*hd) * 4` | persistent K/V per full-attention layer and position (`slot`-major `[layer][slot][kv_dim]`) |
| probabilities | `32 * n_head * cap * 4` | F32 scores then normalized probabilities |
| exp | `32 * n_head * cap * 8` | exact binary64 exponent values |
| max | `32 * n_head * 4` | per-row max bits |
| RoPE table | `cap * (n_rot/2) * 16` | cached binary64 `(sin, cos)` pairs per position |

Metadata per context: `nfull`, `cap`, `nkv`, `hd`, `nh`, `nrot`, `interval`,
`kvdim`, `len` (populated positions), `dirty`, byte capacities and 64 owner
state slots. Per-layer byte offset is simply `slot * cap * kvdim * 4`; K and V
buffers are separate handles. There is no reduced precision or compressed KV.

Measured allocated/populated bytes at `cap=4096` (`evidence/memory-characterization.json`):

| Model | `kv_alloc_b` (K+V) | `kv_populated_b` at 20 positions | `kv_scratch_b` | `gx_rec_b` |
|---|---:|---:|---:|---:|
| 0.8B (6 full layers, kv_dim=512) | 100,663,296 (96 MiB) | 81,920 | 14,681,088 | 20,201,472 |
| 27B (16 full layers, kv_dim=1024) | 536,870,912 (512 MiB) | 163,840 | 39,848,960 | 156,893,184 |

At the qualification context cap=512, the per-layer slice is 1,048,576 B
(0.8B) and 2,097,152 B (27B), matching the whole-model `kv_layer_bytes`
reported in `evidence/whole-model/qualify-*.log`.

## 2. Ownership state machine

Each full-attention layer slot has state
`INVALID (0) | CPU (1) | GPU (2) | BOTH (3)`.

- **Allocation:** `g4-default-ensure` creates/resizes the default context when
  model dimensions or capacity are known; source of truth is the host KV
  (`q35-k-base`/`q35-v-base`). Fresh slots start `CPU`/empty; `mt4-kv-invalidate`
  marks `INVALID` and zeroes `len`.
- **GPU compute path:** first full-attention block of a forward opens a `gx`
  command group; if the layer slot is `CPU` and `len > 0`, the layer is uploaded
  to GPU (`g4-kv-upload-layer`) before encoding. Encoding writes KV via
  `r4d_attn_kv_write` at `slot0 = q35-kv-len-v`, and `mt4-commit-kv-meta`
  updates position metadata, `g4 len/dirty`, and marks the layer `GPU`.
- **Download/CPU fallback:** when a CPU path must consume KV (fallback block,
  graph switch, explicit `mt4-kv-sync-all`), `g4-drain-gx` commits/waits any
  outstanding group and `g4-kv-download-layer` copies GPU→host and marks
  `BOTH`; `mt4-kv-sync-all` then marks `CPU` per layer. `mt4-kv-prepare-cpu`
  performs the same boundary for a fallback block and accounts
  `attn_fallbacks`. No host code consumes stale host KV while GPU owns it.
- **Bounded reset:** `g4-kv-reset-buffers` clears only
  `min(cap, max(len, dirty))` positions per layer in both K/V buffers, resets
  `len=dirty=0`, sets owners `CPU`, and accounts cleared bytes. Positions beyond
  populated/dirty length are untouched; canary tests verify this. A full
  destruction releases all six buffers and frees context memory.
- **Invalidation:** `mt4-kv-invalidate` marks all layer slots `INVALID`, and
  `g4-kv-reset-buffers` on dimension mismatch destroys/recreates the context.
  Fault/exception catches in the graph=4 block hook call `gx-abort` and
  invalidate KV so half-written state is never reused.
- **Steady state:** fresh graph=4 generation uploads KV only on explicit
  CPU→GPU transitions; pure graph=4 generation has `kv_uploads=0`,
  `kv_downloads=0` after the initial empty state (metered in benchmark logs).

## 3. Isolation and lifecycle evidence

`forth/qualify-graph4-state-units.fs` (**58/58 PASS**,
`evidence/state/qualify-state-units.log`) constructs two independent `gx-ctx`
and two `g4-ctx` instances and verifies:

- exact K/V bit writes into synthetic slots including batch span B=3 and
  `slot0=5`, plus per-layer offset isolation (`layer1` write does not affect
  `layer0`);
- poison canaries (`0x7fc0beef`) in every unpopulated slot and layer remain
  unchanged across writes, reset of the other context and destruction of the
  other context;
- synthetic full attention pipeline (scores → max → exp → norm → vsum) runs
  finite non-zero outputs on both contexts with distinct outputs;
- independent reset of A clears exactly its `len=3` slots (K+V, both layers),
  leaves written slot 5 and layer-1 slot 4 intact, resets A owners to CPU and
  len to 0, while B's K/V and attention output remain byte-identical;
- destroying A releases exactly 6 g4 buffers and B's state/output survive;
- allocation fault injection is caught, leaks zero buffers, retry succeeds and
  destroy returns to baseline; unallocated slot reads are rejected;
- final `live_bufs=0 live_grps=0 depth=0 fdepth=0`.

Whole-model state equivalence (`evidence/whole-model/qualify-*.log`) compares
complete K/V across all full layers after graph=3 vs graph=4 runs:

- 0.8B p17/B=8 t4: `kv_len_ref=20 kv_len_tst=20 kv_layer_bytes=1048576
  kv_diffs=0 kv_pos_last=19`; long p120/B=32: `kv_len=121`, `kv_diffs=0`,
  `kv_pos_last=120`; conv `conv_diffs=0`, rec `rec_diffs=0`.
- 27B p17/B=8 t4: `kv_len=20`, `kv_layer_bytes=2097152`, `kv_diffs=0`,
  `kv_pos_last=19`; conv `5,898,240 B` `conv_diffs=0`, rec `150,994,944 B`
  `rec_diffs=0`.

## 4. Multi-context and transition rules

- Multiple `g4-ctx` contexts are independent: reset/destroy one does not touch
  another; `gx` arena slots and `g4` persistent buffers are per-context.
- graph=4 → graph=3/2/0/CPU cycles force replay and synchronize downloaded KV
  before CPU consumption; graph=3 → graph=4 replays fresh state in
  `qualify-graph4-model.fs` (both transitions `diffs=0`).
- Backend native CPU ↔ Metal roundtrip is qualified in the same whole-model
  script (`backend_roundtrip_g4`: 0 logit/token diffs).
- `fb-close` with an open command group drains/aborts cleanly:
  `UNLOAD_OPEN_GROUP live_bufs=0 live_grps=0 depth=0 fdepth=0` on both models.

## 5. Fault and lifecycle tests

`forth/qualify-graph4-faults.fs` (raw logs
`evidence/graph4-interactions/faults-{08b,27b}.log`) covers both models:

- KV download fault (`mt4-fault-kv-download`) caught, zero live groups,
  quiescent, recovery logits `diffs=0`;
- KV upload fault (`mt4-fault-kv-upload`) caught on both models (0.8B via model
  incremental path; 27B via direct owned-layer upload helper, because 27B model
  incremental path with CPU-owned KV safely falls back to CPU while an earlier
  linear GPU group is open), recovery `diffs=0`, and unfaulted upload retry
  `caught=0 upload_attempts=1`;
- mid-attention fault caught (`live_grps=0 quiescent=1`), recovery `diffs=0`;
- decode cancellation (`ngen=2`) and prefill progress-callback cancellation
  (`caught=-1`) both leave zero live groups and recover with `diffs=0`;
- KV allocation fault on a fresh reload caught, recovery `diffs=0`;
- clean unload with open group leaves zero buffers/groups/stack imbalance.
