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

- Fresh graph=2 / non-graph runs allocate and transfer **no** GPU recurrent
  state: `mt-rec-ensure-state` is called from `mt-layer-pre` only when
  graph=3 is selected and the block is core-eligible (measured
  `rec_arena_bytes=0`, `rec_state_uploads=0` in graph=2 benchmark logs;
  graph=3 measured `rec_state_uploads=1`, `rec_state_downloads=0` per fresh
  context, upload bytes = 156,893,184 on 27B / 20,201,472 on 0.8B).
- graph=2 → graph=3: graph=2 CPU recurrent path leaves host state authoritative
  (`op-rec-state-sync` in all Metal graph modes marks CPU when buffers exist);
  graph=3 first `mt-rec-ensure-state` uploads host state once (measured
  `rec_state_uploads=1` per fresh context). If a context that previously ran
  graph=3 later runs graph=2, `op-rec-state-sync` downloads GPU state before
  CPU Conv1D/DeltaNet consumes it.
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
state/dims without cross-talk; resets and destroys are independent.

## 5. Measured validation

- `forth/qualify-state-units.fs` (`evidence/state-units.log`, summarized in
  `evidence/programmability-summary.json`): **20/20 PASS**, including
  per-context layer-1/layer-0 output and state isolation, owner transitions
  (GPU → BOTH-CLEAN after download), independent reset survival/zeroing,
  `n_lin = 0` rejection, allocation-fault cleanup/retry, live-buffer/group
  return to baseline (`live_bufs=0 live_grps=0 depth=0 fdepth=0`).
- `forth/qualify-graph3-model.fs` (`evidence/numerical-graph3-{08b,27b}.log`):
  full persistent state comparison after a 17-token prefill (B=8, 4 decode
  tokens) between graph=2 and graph=3:
  - 0.8B: 1,327,104 conv-history bytes + 18,874,368 DeltaNet-state bytes,
    `conv_diffs=0 rec_diffs=0`;
  - 27B: 5,898,240 conv-history bytes + 150,994,944 DeltaNet-state bytes,
    `conv_diffs=0 rec_diffs=0`.
  The 27B measured GPU `rec_arena_bytes` is 156,893,184 bytes per context
  (independent of sequence length), matching the exact sum in §1.
- Incremental re-use after graph=3 generation reused 20 tokens with 0 logit
  differences; edited history forced full replay (`full_replay=-1`) and
  matched a fresh graph=0 run; graph=3→graph=2 and graph=2→graph=3
  incremental transitions both forced full replay (`-1`) and matched fresh
  runs; overflow recovery was caught (`caught=1`) and the following run
  matched graph=0.
- Fault injection (`forth/qualify-graph3-faults.fs`,
  `forth/qualify-graph3-fault-phases.fs`): injected upload/download/mid-layer/
  allocation/bridge-phase failures were caught (`-1`), left zero live groups
  and `quiescent=-1`; reset after mid-layer/allocation/cancellation faults
  produced 0 differences against graph=0; unloading with an open group left
  `live_bufs=0 live_grps=0 depth=0 fdepth=0`. See
  [`PROGRAMMABILITY-VALIDATION.md`](PROGRAMMABILITY-VALIDATION.md).
