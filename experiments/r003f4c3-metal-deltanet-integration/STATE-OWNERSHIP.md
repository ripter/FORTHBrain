# R003.F.4C.3 — Persistent Recurrent State Ownership

## 1. Layout and ownership

Per `gx-ctx` (one context per model/conversation), allocated lazily by
`gx-rec-ensure` once dims are known:

- Conv1D history: `[nlink, conv_dim, nh]` F32, `nh = kernel-1`
  - 27B: `48 × 10 240 × 3 × 4 = 5 898 240` bytes
  - 0.8B: `18 × 6 144 × 3 × 4 = 1 327 104` bytes
- DeltaNet state: `[nlink, n_v, s_k, s_k]` F32
  - 27B: `48 × 48 × 128 × 128 × 4 = 150 994 944` bytes
  - 0.8B: `18 × 16 × 128 × 128 × 4 = 18 874 368` bytes
- Measured GPU allocation (`rec_arena_bytes` after single-token 27B run):
  **156 893 184 bytes** (exact sum, 4 KiB-aligned per buffer min), per context;
  independent of sequence length.
- Layer offsets:
  - history: `slot(blk) * conv_dim * nh * 4`
  - state: `slot(blk) * n_v * s_k * s_k * 4`
  - `slot(blk) = blk - (blk+1)/full_attention_interval` (same mapping as host
    `q35r-conv-ptr` / `q35r-state-ptr`), verified at production 27B width.
- All buffers are fields of the per-context `gx-ctx`; no hidden mutable global
  recurrent state exists. Contexts are allocated independently and destroyed
  with their buffers (`live_bufs=0`, `live_grps=0`).

## 2. Ownership state machine

`GX-REC-INVALID (0) | CPU (1) | GPU (2) | BOTH-CLEAN (3)`

- `gx-rec-ensure`: allocates both buffers when absent/dim mismatch (IDLE only),
  sets owner INVALID.
- `mt-rec-ensure-state`: if dims match and owner GPU or BOTH-CLEAN, does
  nothing; otherwise (fresh/INVALID/CPU) uploads the authoritative host buffers
  `q35r-conv-base`/`q35r-rec-base` to GPU and sets BOTH-CLEAN.
- Recorder encode (`gx-rec-ssm-conv1d`+`commit_hist`, `gx-rec-ssm-delta`) sets
  owner GPU at encode time and marks hazard bits 25/26; the group encoder
  inserts buffer-scope barriers only for real intra-command-buffer hazards.
- `op-rec-state-sync` (called before CPU recurrent execution or fallback):
  downloads full surfaces GPU→host only when owner==GPU (syncing first if
  needed), then marks owner CPU; the following CPU path may modify host state,
  so the next GPU use uploads it.
- `op-rec-state-reset` (on `q35r-reset`): zeros host state in portable code,
  then zeros GPU buffers and sets BOTH-CLEAN.
- `op-rec-state-invalidate` (on exception/cancellation/model free): owner
  INVALID; `gx-abort` additionally invalidates if the aborted open group had
  recurrent writes pending, preventing half-written state reuse.
- `gx-ctx-destroy`: abort/drain → release persistent buffers → release slots →
  free observation buffer → release queue → free context.

## 3. Transitions and compatibility

- graph=2 → graph=3: graph=2 CPU recurrent path leaves host state authoritative
  (`op-rec-state-sync` installed in all Metal graph modes marks CPU); graph=3
  first `mt-rec-ensure-state` uploads host state once (measured
  `rec_state_uploads=1` per fresh context).
- graph=3 → graph=2/native CPU: `op-rec-state-sync` runs before CPU Conv1D/
  DeltaNet (new unconditional call in `src/qwen35-recurrent.fs` plus existing
  call sites); GPU state is downloaded before CPU consumption; stale host state
  is never used while GPU is authoritative.
- Metal ↔ native backend switch: backend overlay/hook install/remove keeps
  `op-rec-state-*` hooks; state buffer export occurs through `op-rec-state-sync`
  before CPU execution. Model free/unload calls invalidate then releases context
  resources.
- Numerical contract / binding changes: operation changes invalidate the
  portable model signature (`q35m-sig` includes `op-layer-linear-core` and
  rec-state defers; `q35r-sig` includes recurrent ops, hooks, and backend
  exec-id including graph mode, pipelines and arithmetic capability flag).
  Incompatible changes force reset/rebuild rather than state reuse.
- Overflow/cancellation/aborted token: `q35m-invalidate` rolls back committed
  lengths, aborts the group, calls `op-rec-state-invalidate`, and marks model
  state invalid; a subsequent reset zeroes both host and GPU state before a
  fresh replay.

## 4. Multi-context isolation

`gx-ctx-create` allocates a dedicated queue, arena table, and persistent
recurrent buffers per context. Two contexts can be interleaved with distinct
state/dims without cross-talk; resets and destroys are independent. Validation
evidence is recorded in the M3 qualification results.
